#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Multi-seed evaluator for QwenInvariant-4B (ft-hf, Qwen/Qwen3-4B-Instruct-2507).

Supports:
  1. OpenAI-compatible vLLM server (`--vllm-url http://localhost:8000/v1 --served-model ...`), and
  2. Standalone HuggingFace `transformers` + `peft` batched generation.

Verification backends:
  - `--verifier-backend modal`: hosted isolated `modal.Sandbox(..., block_network=True)` CPU containers
    (0 GPU slots), recording full sandbox telemetry.
  - `--verifier-backend local`: local AST-checked + `RLIMIT_CPU`/`RLIMIT_AS` subprocesses.

Eval metric: strict 24/24 exact-match binary pass (`strict_pass == 1`), reported across
overall, split (`id_inv`, `ood_inv`, `general_anchor`), and per-family breakdowns.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.ft_hf.modal_sandbox_grader import grade_batch_modal  # noqa: E402
from projects.ft_hf.verifier import verify_batch  # noqa: E402

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def load_eval_items(eval_source: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = Path(eval_source)
    if path.is_file():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        ds = load_dataset(eval_source, split="test")
        rows = []
        for row in ds:
            item = dict(row)
            if isinstance(item.get("verifier_spec"), str):
                item["verifier_spec"] = json.loads(item["verifier_spec"])
            if isinstance(item.get("prompt"), str):
                item["prompt"] = json.loads(item["prompt"])
            rows.append(item)
    return rows[:limit] if limit is not None else rows


def _query_vllm_one(
    vllm_url: str,
    served_model: str,
    messages: list[dict[str, str]],
    seed: int,
    temperature: float,
    max_tokens: int,
) -> str:
    payload: dict[str, Any] = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0.0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    base_vllm = vllm_url.rstrip("/")
    if not base_vllm.endswith("/v1"):
        base_vllm = f"{base_vllm}/v1"
    req = urllib.request.Request(
        f"{base_vllm}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"].get("content") or "")


def _agg_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    strict_pct = 100.0 * sum(r["strict_pass"] for r in records) / max(n, 1)
    assert_pct = 100.0 * sum(r["passed"] / max(r["total"], 1) for r in records) / max(n, 1)
    return {
        "count": n,
        "strict_pass_pct": round(strict_pct, 2),
        "assertion_pass_pct": round(assert_pct, 2),
    }


def _score_outputs(
    items: list[dict[str, Any]],
    outputs: list[str],
    *,
    seed: int,
    elapsed_s: float,
    verifier_backend: str,
    verify_workers: int,
    num_sandboxes: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    pairs = [(out, it["verifier_spec"]) for out, it in zip(outputs, items, strict=True)]
    telemetry: dict[str, Any] | None = None
    if verifier_backend == "modal":
        verifications, telemetry = grade_batch_modal(pairs, num_sandboxes=num_sandboxes, cpu_cores=2.0)
    else:
        verifications = verify_batch(pairs, max_workers=verify_workers)

    by_split: dict[str, list[dict[str, Any]]] = {
        "overall": [],
        "id_inv": [],
        "ood_inv": [],
        "general_anchor": [],
    }
    by_family: dict[str, list[dict[str, Any]]] = {}
    item_results: list[dict[str, Any]] = []

    for it, ver in zip(items, verifications, strict=True):
        by_split["overall"].append(ver)
        sp = it.get("split", "id_inv")
        by_split.setdefault(sp, []).append(ver)
        fam = it.get("family", "unknown")
        by_family.setdefault(fam, []).append(ver)
        item_results.append(
            {
                "id": it["id"],
                "split": sp,
                "family": fam,
                "strict_pass": ver["strict_pass"],
                "passed": ver["passed"],
                "total": ver["total"],
                "error": ver["error"],
                "backend": ver.get("backend", verifier_backend),
            }
        )

    rep = {
        "seed": seed,
        "elapsed_seconds": round(elapsed_s, 2),
        "splits": {k: _agg_bucket(v) for k, v in by_split.items() if v},
        "families": {k: _agg_bucket(v) for k, v in sorted(by_family.items()) if v},
        "item_results": item_results,
    }
    return rep, telemetry


def evaluate_via_vllm(
    items: list[dict[str, Any]],
    *,
    vllm_url: str,
    served_model: str,
    seeds: list[int],
    temperature: float,
    max_tokens: int,
    concurrency: int,
    verifier_backend: str,
    verify_workers: int,
    num_sandboxes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_reports = []
    telemetries = []
    for seed in seeds:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(_query_vllm_one, vllm_url, served_model, it["prompt"], seed, temperature, max_tokens)
                for it in items
            ]
            outputs = [f.result() for f in futs]
        rep, tel = _score_outputs(
            items,
            outputs,
            seed=seed,
            elapsed_s=time.time() - t0,
            verifier_backend=verifier_backend,
            verify_workers=verify_workers,
            num_sandboxes=num_sandboxes,
        )
        seed_reports.append(rep)
        if tel is not None:
            telemetries.append(tel)
    return seed_reports, telemetries


def evaluate_via_transformers(
    items: list[dict[str, Any]],
    *,
    model_id: str,
    revision: str | None,
    adapter_id: str | None,
    seeds: list[int],
    temperature: float,
    max_tokens: int,
    batch_size: int,
    verifier_backend: str,
    verify_workers: int,
    num_sandboxes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto", **tok_kwargs)
    if adapter_id:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter_id)
    model.eval()

    rendered = [
        tokenizer.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True) for it in items
    ]
    input_device = next(p.device for p in model.parameters() if p.device.type != "meta")
    seed_reports = []
    telemetries = []
    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        t0 = time.time()
        outputs: list[str] = []
        for start in range(0, len(rendered), batch_size):
            chunk = rendered[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to(input_device)
            prompt_w = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    top_p=0.95 if temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row_ids in gen[:, prompt_w:]:
                outputs.append(tokenizer.decode(row_ids, skip_special_tokens=True))
        rep, tel = _score_outputs(
            items,
            outputs,
            seed=seed,
            elapsed_s=time.time() - t0,
            verifier_backend=verifier_backend,
            verify_workers=verify_workers,
            num_sandboxes=num_sandboxes,
        )
        seed_reports.append(rep)
        if tel is not None:
            telemetries.append(tel)
    return seed_reports, telemetries


def aggregate_reports(
    model_id: str,
    adapter_id: str | None,
    seeds: list[int],
    seed_reports: list[dict[str, Any]],
    telemetries: list[dict[str, Any]],
) -> dict[str, Any]:
    def _msd(vals: list[float]) -> dict[str, float]:
        return {
            "mean_pct": round(statistics.mean(vals), 2),
            "sd_pct": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 2),
        }

    split_keys = list(seed_reports[0]["splits"].keys())
    fam_keys = list(seed_reports[0]["families"].keys())
    overall_vals = [sr["splits"]["overall"]["strict_pass_pct"] for sr in seed_reports]

    return {
        "model": model_id,
        "adapter": adapter_id,
        "seeds": seeds,
        "overall_strict_pass_mean_pct": round(statistics.mean(overall_vals), 2),
        "overall_strict_pass_sd_pct": round(statistics.stdev(overall_vals) if len(overall_vals) > 1 else 0.0, 2),
        "overall_per_seed_pct": overall_vals,
        "splits": {
            k: {
                "count": seed_reports[0]["splits"][k]["count"],
                **_msd([sr["splits"][k]["strict_pass_pct"] for sr in seed_reports]),
                "per_seed": [sr["splits"][k]["strict_pass_pct"] for sr in seed_reports],
            }
            for k in split_keys
        },
        "families": {
            k: {
                "count": seed_reports[0]["families"][k]["count"],
                **_msd([sr["families"][k]["strict_pass_pct"] for sr in seed_reports]),
            }
            for k in fam_keys
        },
        "modal_sandbox_telemetries": telemetries,
        "seed_reports": seed_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-4B on QwenInvariant-4B (3-seed strict binary).")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--vllm-url", default=None)
    parser.add_argument("--served-model", default=None)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--verifier-backend", choices=("local", "modal"), default="local")
    parser.add_argument("--verify-workers", type=int, default=16)
    parser.add_argument("--num-sandboxes", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = load_eval_items(args.eval_data, limit=args.limit)

    if args.vllm_url:
        served = args.served_model or args.adapter or args.model
        seed_reports, telemetries = evaluate_via_vllm(
            items,
            vllm_url=args.vllm_url,
            served_model=served,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            verifier_backend=args.verifier_backend,
            verify_workers=args.verify_workers,
            num_sandboxes=args.num_sandboxes,
        )
    else:
        seed_reports, telemetries = evaluate_via_transformers(
            items,
            model_id=args.model,
            revision=args.revision,
            adapter_id=args.adapter,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            verifier_backend=args.verifier_backend,
            verify_workers=args.verify_workers,
            num_sandboxes=args.num_sandboxes,
        )

    summary = aggregate_reports(args.model, args.adapter, seeds, seed_reports, telemetries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"Overall strict pass ({len(seeds)} seeds): "
        f"{summary['overall_strict_pass_mean_pct']:.2f}% +- {summary['overall_strict_pass_sd_pct']:.2f}%\n"
    )


if __name__ == "__main__":
    main()
