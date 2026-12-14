#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Multi-seed evaluator for SiliconBit-Bench (ft-gpt-oss, openai/gpt-oss-20b).

Supports:
  1. OpenAI-compatible vLLM server (`--vllm-url http://localhost:8000/v1 --served-model ...`), and
  2. Standalone HuggingFace `transformers` + `peft` batched generation.

Eval metric: strict 32/32 bit-vector pass (`strict_pass == 1.0`), reported across
overall, split (`id_bit`, `ood_bit`, `general_anchor`), and per-family breakdowns.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.ft_gpt_oss.verifier import extract_final_channel, verify_batch  # noqa: E402

DEFAULT_BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
DEFAULT_BASE_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
CHAT_TEMPLATE_REL = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def load_eval_items(eval_source: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = Path(eval_source)
    if path.is_file():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    reasoning_effort: str,
) -> str:
    payload: dict[str, Any] = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if reasoning_effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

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
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    return extract_final_channel(content)


def evaluate_via_vllm(
    items: list[dict[str, Any]],
    *,
    vllm_url: str,
    served_model: str,
    seeds: list[int],
    temperature: float,
    max_tokens: int,
    concurrency: int,
    verify_workers: int,
    reasoning_effort: str,
) -> list[dict[str, Any]]:
    seed_reports = []
    for seed in seeds:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    _query_vllm_one,
                    vllm_url,
                    served_model,
                    it["prompt"],
                    seed,
                    temperature,
                    max_tokens,
                    reasoning_effort,
                )
                for it in items
            ]
            outputs = [f.result() for f in futs]
        seed_reports.append(
            _score_outputs(items, outputs, seed=seed, elapsed_s=time.time() - t0, verify_workers=verify_workers)
        )
    return seed_reports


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
    verify_workers: int,
) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    tmpl_path = REPO_ROOT / CHAT_TEMPLATE_REL
    if tmpl_path.is_file() and not tokenizer.chat_template:
        tokenizer.chat_template = tmpl_path.read_text(encoding="utf-8")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        **tok_kwargs,
    )
    if adapter_id:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter_id)
    model.eval()

    rendered_prompts = [
        tokenizer.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True) for it in items
    ]
    input_device = next(p.device for p in model.parameters() if p.device.type != "meta")
    seed_reports = []
    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        t0 = time.time()
        outputs: list[str] = []
        for start in range(0, len(rendered_prompts), batch_size):
            chunk = rendered_prompts[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to(input_device)
            prompt_width = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    top_p=0.95 if temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row_ids in gen[:, prompt_width:]:
                raw = tokenizer.decode(row_ids, skip_special_tokens=False)
                outputs.append(extract_final_channel(raw))
        seed_reports.append(
            _score_outputs(items, outputs, seed=seed, elapsed_s=time.time() - t0, verify_workers=verify_workers)
        )
    return seed_reports


def _agg_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    strict_pct = 100.0 * sum(r["strict_pass"] for r in records) / n
    vec_pct = 100.0 * sum(r["pass_fraction"] for r in records) / n
    return {
        "count": n,
        "strict_pass_pct": round(strict_pct, 2),
        "vector_pass_pct": round(vec_pct, 2),
    }


def _score_outputs(
    items: list[dict[str, Any]],
    outputs: list[str],
    *,
    seed: int,
    elapsed_s: float,
    verify_workers: int,
) -> dict[str, Any]:
    verifications = verify_batch(items, outputs, max_workers=verify_workers)
    by_split: dict[str, list[dict[str, Any]]] = {
        "overall": [],
        "id_bit": [],
        "ood_bit": [],
        "general_anchor": [],
    }
    by_family: dict[str, list[dict[str, Any]]] = {}
    item_results: list[dict[str, Any]] = []

    for it, ver in zip(items, verifications, strict=True):
        by_split["overall"].append(ver)
        sp = it.get("split", "id_bit")
        by_split.setdefault(sp, []).append(ver)
        fam = it.get("family", "unknown")
        by_family.setdefault(fam, []).append(ver)
        item_results.append(
            {
                "id": it["id"],
                "split": sp,
                "family": fam,
                "strict_pass": ver["strict_pass"],
                "passed_vectors": ver["passed_vectors"],
                "total_vectors": ver["total_vectors"],
                "error": ver["error"],
            }
        )

    return {
        "seed": seed,
        "elapsed_seconds": round(elapsed_s, 2),
        "splits": {k: _agg_bucket(v) for k, v in by_split.items() if v},
        "families": {k: _agg_bucket(v) for k, v in sorted(by_family.items()) if v},
        "item_results": item_results,
    }


def summarize_multi_seed(seed_reports: list[dict[str, Any]], label: str) -> dict[str, Any]:
    split_names = list(seed_reports[0]["splits"].keys())
    family_names = list(seed_reports[0]["families"].keys())

    agg_splits = {}
    for sp in split_names:
        strict_vals = [r["splits"][sp]["strict_pass_pct"] for r in seed_reports]
        vec_vals = [r["splits"][sp]["vector_pass_pct"] for r in seed_reports]
        agg_splits[sp] = {
            "count": seed_reports[0]["splits"][sp]["count"],
            "strict_pass_mean_pct": round(statistics.mean(strict_vals), 2),
            "strict_pass_std_pct": round(statistics.pstdev(strict_vals), 2),
            "vector_pass_mean_pct": round(statistics.mean(vec_vals), 2),
            "per_seed_strict_pass_pct": strict_vals,
        }

    agg_families = {}
    for fam in family_names:
        strict_vals = [r["families"][fam]["strict_pass_pct"] for r in seed_reports]
        vec_vals = [r["families"][fam]["vector_pass_pct"] for r in seed_reports]
        agg_families[fam] = {
            "count": seed_reports[0]["families"][fam]["count"],
            "strict_pass_mean_pct": round(statistics.mean(strict_vals), 2),
            "strict_pass_std_pct": round(statistics.pstdev(strict_vals), 2),
            "vector_pass_mean_pct": round(statistics.mean(vec_vals), 2),
            "per_seed_strict_pass_pct": strict_vals,
        }

    return {
        "benchmark": "SiliconBit-Bench",
        "label": label,
        "repeats": len(seed_reports),
        "overall_strict_pass_mean_pct": agg_splits["overall"]["strict_pass_mean_pct"],
        "overall_strict_pass_std_pct": agg_splits["overall"]["strict_pass_std_pct"],
        "splits": agg_splits,
        "families": agg_families,
        "seed_reports": seed_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate openai/gpt-oss-20b (base or LoRA) on SiliconBit-Bench.")
    parser.add_argument("--model", default=os.environ.get("EVAL_MODEL", DEFAULT_BASE_MODEL))
    parser.add_argument("--revision", default=os.environ.get("EVAL_REVISION", DEFAULT_BASE_REVISION))
    parser.add_argument("--adapter", default=os.environ.get("EVAL_ADAPTER", ""))
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vllm-url", default=os.environ.get("VLLM_SERVER_URL", ""))
    parser.add_argument("--served-model", default="")
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--verify-workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("/tmp/siliconbit_eval_report.json"))
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = load_eval_items(args.eval_data, limit=args.limit)
    adapter = args.adapter.strip() or None
    label = f"{args.model}+{adapter}" if adapter else args.model

    if args.vllm_url.strip():
        served = args.served_model.strip() or (adapter or args.model)
        reports = evaluate_via_vllm(
            items,
            vllm_url=args.vllm_url.strip(),
            served_model=served,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            verify_workers=args.verify_workers,
            reasoning_effort=args.reasoning_effort.strip(),
        )
    else:
        rev = args.revision.strip() if (args.model == DEFAULT_BASE_MODEL and args.revision) else None
        reports = evaluate_via_transformers(
            items,
            model_id=args.model,
            revision=rev,
            adapter_id=adapter,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            verify_workers=args.verify_workers,
        )

    summary = summarize_multi_seed(reports, label=label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "seed_reports"}
    sys.stdout.write(json.dumps(compact, indent=2) + "\n")


if __name__ == "__main__":
    main()
