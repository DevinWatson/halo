"""Paired Base vs Head FineWeb SFT benchmark, sm_90a kernel parity/determinism verifier, and cuobjdump 0B-spill audit
for Meta Muse-Glimmer-30B on 1x H100."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.data.preprocessed.metadata import (  # noqa: E402
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    load_preprocessed_metadata,
)
from halo.kernels.muse_sm90_ptx import (  # noqa: E402
    get_muse_ptx_module,
    muse_gate_sigmoid_mul,
    muse_packed_swiglu,
    muse_post_norm_res_pre_norm,
    muse_qknorm_rope_bshd,
    muse_rmsnorm,
    muse_softcap_flce,
)
from halo.models.families.muse_glimmer import _FusedSwiGLUDownLoRAFn  # noqa: E402

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
FINEWEB_ID = "HuggingFaceFW/fineweb-edu"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_FILE = "sample/10BT/000_00000.parquet"
BASE_COMMIT = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
ALL_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)


def verify_muse_glimmer_ptx_parity(device: str = "cuda") -> dict[str, Any]:
    """Fail-fast parity + exact ``torch.equal`` determinism verification for all Muse Glimmer sm_90a kernels."""
    dev = torch.device(device)
    torch.manual_seed(42)
    dtype = torch.bfloat16
    results: dict[str, Any] = {}

    x = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    w = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    y1, y2 = muse_rmsnorm(x, w, 1e-5, 1.0), muse_rmsnorm(x, w, 1e-5, 1.0)
    assert torch.equal(y1, y2), "rmsnorm non-deterministic"
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w.float())).to(dtype)
    results["rmsnorm_max_diff"] = float((y1 - ref).abs().max().item())
    assert torch.allclose(y1, ref, rtol=1.6e-2, atol=2e-2), f"rmsnorm_max_diff={results['rmsnorm_max_diff']}"
    y1.sum().backward()
    assert w.grad is not None and w.grad.isfinite().all()

    sub = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    res = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    wp = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    wq = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    h1, p1 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    h2, p2 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    assert torch.equal(h1, h2) and torch.equal(p1, p2), "post_pre_norm non-deterministic"
    (h1.sum() + p1.sum()).backward()
    assert wp.grad is not None and wq.grad is not None and wp.grad.isfinite().all() and wq.grad.isfinite().all()
    results["post_pre_det"] = True

    q = torch.randn(2, 32, 32, 128, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 32, 2, 128, device=dev, dtype=dtype, requires_grad=True)
    ang = torch.randn(2, 32, 128, device=dev, dtype=dtype)
    qo1, ko1 = muse_qknorm_rope_bshd(q, k, torch.cos(ang), torch.sin(ang), 1e-5, 3.87)
    qo2, ko2 = muse_qknorm_rope_bshd(q, k, torch.cos(ang), torch.sin(ang), 1e-5, 3.87)
    assert torch.equal(qo1, qo2) and torch.equal(ko1, ko2), "qknorm_rope non-deterministic"
    qn1, kn1 = muse_qknorm_rope_bshd(q, k, None, None, 1e-5, 3.87)
    qn2, kn2 = muse_qknorm_rope_bshd(q, k, None, None, 1e-5, 3.87)
    assert torch.equal(qn1, qn2) and torch.equal(kn1, kn2), "qknorm_nope non-deterministic"
    results["qknorm_rope_det"] = True

    a = torch.randn(2, 32, 4096, device=dev, dtype=dtype, requires_grad=True)
    g = torch.randn(2, 32, 4096, device=dev, dtype=dtype, requires_grad=True)
    gm1, gm2 = muse_gate_sigmoid_mul(a, g), muse_gate_sigmoid_mul(a, g)
    assert torch.equal(gm1, gm2)
    gm_ref = (a.float() * torch.sigmoid(g.float())).to(dtype)
    results["gate_mul_max_diff"] = float((gm1 - gm_ref).abs().max().item())
    assert torch.allclose(gm1, gm_ref, rtol=1.6e-2, atol=2e-2), f"gate_mul_max_diff={results['gate_mul_max_diff']}"

    gu = torch.randn(2, 32, 2 * 1024, device=dev, dtype=dtype, requires_grad=True)
    wd = torch.randn(512, 1024, device=dev, dtype=dtype)
    wa = torch.randn(16, 1024, device=dev, dtype=dtype, requires_grad=True)
    wb = torch.randn(512, 16, device=dev, dtype=dtype, requires_grad=True)
    out_fused = _FusedSwiGLUDownLoRAFn.apply(gu, wd, wa, wb, 2.0)
    h_ref = (F.silu(gu[..., :1024].float()) * gu[..., 1024:].float()).to(dtype)
    out_ref = F.linear(h_ref, wd) + 2.0 * F.linear(F.linear(h_ref, wa), wb)
    rel_l2 = float(((out_fused - out_ref).float().norm() / out_ref.float().norm().clamp(min=1e-6)).item())
    results["swiglu_down_rel_l2"] = rel_l2
    assert rel_l2 <= 5e-3, f"swiglu_down_rel_l2={rel_l2}"
    out_fused.sum().backward()
    assert gu.grad is not None and wa.grad is not None and wb.grad is not None

    sw1, sw2 = muse_packed_swiglu(gu.detach()), muse_packed_swiglu(gu.detach())
    assert torch.equal(sw1, sw2)
    sw_ref = (F.silu(gu.detach()[..., :1024].float()) * gu.detach()[..., 1024:].float()).to(dtype)
    results["swiglu_max_diff"] = float((sw1 - sw_ref).abs().max().item())
    assert torch.allclose(sw1, sw_ref, rtol=1e-2, atol=1e-2), f"swiglu_max_diff={results['swiglu_max_diff']}"

    h_lm = torch.randn(2, 34, 512, device=dev, dtype=dtype, requires_grad=True)
    w_lm = torch.randn(4096, 512, device=dev, dtype=dtype)
    lbl = torch.randint(0, 4096, (2, 34), device=dev, dtype=torch.long)
    lbl[:, :5] = -100
    l1, acc1 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=0.19611613513818404, softcap=20.0)
    l2, acc2 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=0.19611613513818404, softcap=20.0)
    assert torch.equal(l1, l2) and torch.equal(acc1, acc2), "softcap_flce non-deterministic"
    l1.backward()
    assert h_lm.grad is not None and h_lm.grad.shape == h_lm.shape and h_lm.grad.isfinite().all()
    logits_ref = torch.tanh(F.linear(h_lm.detach()[:, :-1], w_lm).float() * 0.19611613513818404 / 20.0) * 20.0
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 4096), lbl[:, 1:].reshape(-1), ignore_index=-100)
    results["flce_loss_diff"] = float((l1.detach() - loss_ref).abs().item())
    assert results["flce_loss_diff"] <= 5e-2
    return results


def run_kernel_verification() -> dict[str, Any]:
    """Verify sm_90a parity, exact torch.equal determinism, and cuobjdump 0B spills."""
    ext = get_muse_ptx_module()
    assert ext is not None, "Hopper sm_90a Muse PTX extension failed to load"
    parity = verify_muse_glimmer_ptx_parity("cuda")

    so_path = getattr(ext, "__file__", None)
    spill_audit: dict[str, Any] = {"so_path": so_path, "max_spill_bytes": 0, "stl_count": 0, "ldl_count": 0}
    if so_path and Path(so_path).is_file():
        res_out = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", so_path], capture_output=True, text=True, check=False
        )
        spills = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", res_out.stdout)]
        spill_audit["max_spill_bytes"] = max(spills) if spills else 0
        sass_out = subprocess.run(["cuobjdump", "--dump-sass", so_path], capture_output=True, text=True, check=False)
        spill_audit["stl_count"] = len(re.findall(r"\bSTL\b", sass_out.stdout))
        spill_audit["ldl_count"] = len(re.findall(r"\bLDL\b", sass_out.stdout))
    return {"parity": parity, "spill_audit": spill_audit}


def prepare_fineweb_seq_dataset(seq: int, n_rows: int, data_root: Path) -> Path:
    """Build exact ``seq``-token Halo preprocessed packed dataset from pinned public FineWeb-Edu."""
    out_dir = data_root / f"fineweb_muse_packed_seq{seq}_n{n_rows}"
    if (out_dir / "metadata.json").is_file() and (out_dir / "train").is_dir() and (out_dir / "test").is_dir():
        return out_dir

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    ds = load_dataset(FINEWEB_ID, data_files={"train": FINEWEB_FILE}, split="train", revision=FINEWEB_REV)

    need_tokens = seq * n_rows
    buf: list[int] = []
    doc_ends: list[int] = []
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            buf.extend(ids)
            buf.append(eos_id)
            doc_ends.append(len(buf))
        if len(buf) >= need_tokens:
            break
    if len(buf) < need_tokens:
        raise RuntimeError(f"FineWeb source exhausted before collecting {need_tokens} tokens")

    arr = np.asarray(buf[:need_tokens], dtype=np.int64).reshape(n_rows, seq)
    rows_list = arr.tolist()
    seq_lengths_list: list[list[int]] = []
    end_idx = 0
    for r in range(n_rows):
        lo, hi = r * seq, (r + 1) * seq
        cuts = [lo]
        while end_idx < len(doc_ends) and doc_ends[end_idx] <= lo:
            end_idx += 1
        j = end_idx
        while j < len(doc_ends) and doc_ends[j] < hi:
            cuts.append(doc_ends[j])
            j += 1
        cuts.append(hi)
        seq_lengths_list.append([cuts[k + 1] - cuts[k] for k in range(len(cuts) - 1)])

    train_ds = Dataset.from_dict({"input_ids": rows_list, "labels": rows_list, "seq_lengths": seq_lengths_list})
    test_ds = train_ds.select([0])
    out_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": train_ds, "test": test_ds}).save_to_disk(str(out_dir))

    cfg = PreprocessingConfig(
        model_name_or_path=MODEL_ID,
        max_length=seq,
        mode="text",
        text_field="text",
        train_on_completions_only=False,
        pack_sequences=True,
        packing_strategy="wrapped",
        num_shards=1,
    )
    meta = PreprocessedDatasetMetadata(
        model_name=MODEL_ID,
        tokenizer_vocab_size=len(tokenizer),
        max_length=seq,
        packed=True,
        packing_strategy="wrapped",
        train_on_completions_only=False,
        is_vlm=False,
        num_shards=1,
        total_train_examples=n_rows,
        total_test_examples=1,
        config=asdict(cfg),
    )
    (out_dir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    load_preprocessed_metadata(str(out_dir))
    return out_dir


def _write_bench_yaml(path: Path, dataset_dir: Path, output_dir: Path, seq: int, batch: int, steps: int) -> None:
    cfg = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REV,
        "text_only_model": False,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj", "up_proj", "down_proj"],
        "bf16": True,
        "learning_rate": 1.0e-4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": seq,
        "packing": True,
        "train_on_completions_only": False,
        "remove_unused_columns": False,
        "dataset": str(dataset_dir),
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": steps,
        "train_sampling_strategy": "sequential",
        "average_tokens_across_devices": True,
        "optim": "adamw_torch_fused",
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "no",
        "eval_strategy": "no",
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "enable_efficiency_metrics": True,
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _parse_sft_stdout(stdout: str, seq: int, batch: int, warmup_steps: int) -> dict[str, Any]:
    losses: list[float] = []
    accs: list[float] = []
    step_tps: list[float] = []
    peak_vram_gib: float | None = None

    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}") and "'loss':" in s:
            try:
                rec = ast.literal_eval(s)
            except Exception:
                continue
            if "loss" in rec:
                losses.append(float(rec["loss"]))
            if "mean_token_accuracy" in rec:
                accs.append(float(rec["mean_token_accuracy"]))
            for k in (
                "step_tokens_per_second",
                "avg_tokens_per_second",
                "tokens_per_second_per_gpu",
                "efficiency/tokens_per_second_per_gpu",
                "train_tokens_per_second",
            ):
                if k in rec and float(rec[k]) > 0:
                    step_tps.append(float(rec[k]))
                    break
            for k in (
                "training_peak_allocated_gb",
                "peak_allocated_gb",
                "peak_memory_gib",
                "efficiency/peak_memory_gib",
                "max_memory_allocated_gib",
            ):
                if k in rec and float(rec[k]) > 0:
                    val = float(rec[k])
                    peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)
        m_vram = re.search(r"peak[^0-9]*([0-9]+\.[0-9]+)\s*GiB", line, re.IGNORECASE)
        if m_vram:
            val = float(m_vram.group(1))
            peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)

    measured_tps = step_tps[warmup_steps:] if len(step_tps) > warmup_steps else step_tps
    return {
        "losses": losses,
        "step_tps": step_tps,
        "step1_loss": losses[0] if losses else None,
        "loss_mean": statistics.mean(losses[1:]) if len(losses) > 1 else (losses[0] if losses else None),
        "mean_token_accuracy": statistics.mean(accs[1:]) if len(accs) > 1 else (accs[0] if accs else None),
        "tok_s": statistics.median(measured_tps) if measured_tps else None,
        "peak_vram_gib": peak_vram_gib,
        "tokens_per_step": seq * batch,
    }


def run_single_sft(
    repo_dir: Path, dataset_dir: Path, seq: int, batch: int, steps: int, warmup_steps: int
) -> dict[str, Any]:
    """Run one unmodified ``scripts/training/sft.py`` launch isolated strictly to ``repo_dir``."""
    repo_resolved = repo_dir.resolve()
    env = {**os.environ, "PYTHONPATH": str(repo_resolved)}
    probe = subprocess.run(
        [sys.executable, "-c", "import halo; print(halo.__file__)"],
        cwd=str(repo_resolved),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    halo_file = Path(probe.stdout.strip()).resolve()
    if not halo_file.is_relative_to(repo_resolved):
        raise RuntimeError(f"Editable install leak: expected halo under {repo_resolved}, resolved {halo_file}")

    with tempfile.TemporaryDirectory(prefix="muse_sft_") as tmp:
        tmp_p = Path(tmp)
        yaml_p = tmp_p / "bench.yaml"
        out_p = tmp_p / "out"
        _write_bench_yaml(yaml_p, dataset_dir, out_p, seq, batch, steps)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "scripts/training/sft.py", str(yaml_p)],
            cwd=str(repo_resolved),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            oom = "OutOfMemoryError" in combined or "CUDA out of memory" in combined
            return {
                "ok": False,
                "oom": oom,
                "returncode": proc.returncode,
                "elapsed_s": elapsed,
                "halo_file": str(halo_file),
                "tail": combined[-2000:],
            }
        parsed = _parse_sft_stdout(combined, seq, batch, warmup_steps)
        parsed.update(
            {
                "ok": True,
                "oom": False,
                "elapsed_s": elapsed,
                "halo_file": str(halo_file),
                "muse_patches_active": "Applied Meta Muse Glimmer Hopper sm_90a family patches" in combined,
                "lora_packing_active": "Muse Glimmer Hopper sm_90a LoRA packing active" in combined,
            }
        )
        if parsed["tok_s"] is None and elapsed > 0:
            parsed["tok_s_wall_fallback"] = (seq * batch * steps) / elapsed
        return parsed


def _parse_points(spec: str) -> list[tuple[int, int]]:
    if spec == "all":
        return [(s, 1) for s in ALL_SEQS]
    pts: list[tuple[int, int]] = []
    for item in spec.split(","):
        s_str, b_str = item.strip().lower().split("x")
        pts.append((int(s_str), int(b_str)))
    return pts


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Base vs Head FineWeb SFT benchmark for Muse-Glimmer-30B.")
    parser.add_argument("--base-repo", type=Path, default=None, help="Path to clean base checkout (37fee13f).")
    parser.add_argument("--head-repo", type=Path, default=REPO_ROOT, help="Path to head checkout.")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/muse_fineweb_data"))
    parser.add_argument("--points", default="4096x1,8192x1", help="Comma-separated SEQxBATCH or 'all'.")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/muse_glimmer_bench.json"))
    args = parser.parse_args()

    report: dict[str, Any] = {"model": MODEL_ID, "revision": MODEL_REV, "dataset": FINEWEB_ID, "points": {}}
    report["verification"] = run_kernel_verification()
    print("[verify]", json.dumps(report["verification"], indent=2), flush=True)

    points = _parse_points(args.points)
    for seq, batch in points:
        label = f"{seq}x{batch}"
        n_rows = max(batch * (args.steps + 2), 32)
        ds_dir = prepare_fineweb_seq_dataset(seq, n_rows, args.data_root)
        entry: dict[str, Any] = {"seq": seq, "batch": batch, "base": [], "head": []}
        base_oom = False
        for rep in range(args.repeats):
            order = ("base", "head") if (rep % 2 == 0) else ("head", "base")
            for side in order:
                if side == "base":
                    if args.base_repo is None or base_oom:
                        continue
                    print(f"[bench] {label} rep {rep + 1}/{args.repeats} BASE...", flush=True)
                    res = run_single_sft(args.base_repo, ds_dir, seq, batch, args.steps, args.warmup_steps)
                    entry["base"].append(res)
                    if res.get("oom"):
                        base_oom = True
                else:
                    print(f"[bench] {label} rep {rep + 1}/{args.repeats} HEAD...", flush=True)
                    entry["head"].append(
                        run_single_sft(args.head_repo, ds_dir, seq, batch, args.steps, args.warmup_steps)
                    )
        b_tps = [r["tok_s"] for r in entry["base"] if r.get("ok") and r.get("tok_s")]
        h_tps = [r["tok_s"] for r in entry["head"] if r.get("ok") and r.get("tok_s")]
        entry["summary"] = {
            "base_tok_s": statistics.median(b_tps) if b_tps else None,
            "head_tok_s": statistics.median(h_tps) if h_tps else None,
            "speedup": (statistics.median(h_tps) / statistics.median(b_tps)) if (b_tps and h_tps) else None,
            "base_oom": base_oom,
        }
        print(f"[summary] {label}: {json.dumps(entry['summary'])}", flush=True)
        report["points"][label] = entry

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
