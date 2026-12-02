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
import yaml
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig  # noqa: E402
from halo.kernels.muse_sm90_ptx import get_muse_ptx_module  # noqa: E402
from halo.models.families.muse_glimmer import verify_muse_glimmer_ptx_parity  # noqa: E402

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
FINEWEB_ID = "HuggingFaceFW/fineweb-edu"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_FILE = "sample/10BT/000_00000.parquet"
BASE_COMMIT = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
ALL_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)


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
    """Build exact ``seq``-token Halo preprocessed dataset from pinned public FineWeb-Edu."""
    out_dir = data_root / f"fineweb_muse_seq{seq}_n{n_rows}"
    if (out_dir / "metadata.json").is_file() and (out_dir / "train").is_dir():
        return out_dir

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    ds = load_dataset(FINEWEB_ID, data_files={"train": FINEWEB_FILE}, split="train", revision=FINEWEB_REV)

    need_tokens = seq * n_rows
    buf: list[int] = []
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            buf.extend(ids)
            buf.append(eos_id)
        if len(buf) >= need_tokens:
            break
    if len(buf) < need_tokens:
        raise RuntimeError(f"FineWeb source exhausted before collecting {need_tokens} tokens")

    arr = np.asarray(buf[:need_tokens], dtype=np.int64).reshape(n_rows, seq)
    rows_list = arr.tolist()
    train_ds = Dataset.from_dict({"input_ids": rows_list, "labels": rows_list})
    out_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": train_ds}).save_to_disk(str(out_dir))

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
        format_version=1,
        model_name=MODEL_ID,
        config=asdict(cfg),
        splits={"train": n_rows},
        token_counts={"train": need_tokens},
        is_vlm=False,
    )
    (out_dir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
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
        "train_on_completions_only": False,
        "remove_unused_columns": False,
        "dataset": [str(dataset_dir)],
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
            for k in ("tokens_per_second_per_gpu", "efficiency/tokens_per_second_per_gpu", "train_tokens_per_second"):
                if k in rec and float(rec[k]) > 0:
                    step_tps.append(float(rec[k]))
                    break
            for k in ("peak_memory_gib", "efficiency/peak_memory_gib", "max_memory_allocated_gib"):
                if k in rec:
                    val = float(rec[k])
                    peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)
        m_vram = re.search(r"peak[^0-9]*([0-9]+\.[0-9]+)\s*GiB", line, re.IGNORECASE)
        if m_vram:
            val = float(m_vram.group(1))
            peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)

    measured_tps = step_tps[warmup_steps:] if len(step_tps) > warmup_steps else step_tps
    return {
        "losses": losses,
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
    """Run one unmodified ``scripts/training/sft.py`` launch in ``repo_dir``."""
    with tempfile.TemporaryDirectory(prefix="muse_sft_") as tmp:
        tmp_p = Path(tmp)
        yaml_p = tmp_p / "bench.yaml"
        out_p = tmp_p / "out"
        _write_bench_yaml(yaml_p, dataset_dir, out_p, seq, batch, steps)
        env = dict(os.environ)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "scripts/training/sft.py", str(yaml_p)],
            cwd=str(repo_dir),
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
                "tail": combined[-2000:],
            }
        parsed = _parse_sft_stdout(combined, seq, batch, warmup_steps)
        parsed.update({"ok": True, "oom": False, "elapsed_s": elapsed})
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
        for rep in range(args.repeats):
            if args.base_repo is not None:
                print(f"[bench] {label} rep {rep + 1}/{args.repeats} BASE...", flush=True)
                entry["base"].append(run_single_sft(args.base_repo, ds_dir, seq, batch, args.steps, args.warmup_steps))
            print(f"[bench] {label} rep {rep + 1}/{args.repeats} HEAD...", flush=True)
            entry["head"].append(run_single_sft(args.head_repo, ds_dir, seq, batch, args.steps, args.warmup_steps))
        report["points"][label] = entry

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
