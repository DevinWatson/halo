#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Generate mixed-temperature vLLM rollouts and grade them via hosted modal.Sandbox or local RLIMIT.

Produces:
  - Halo Offline GRPO JSONL (`prompt`, `completions`, `rewards`):
    R_train = 1.0 on 24/24 strict pass, else 0.15 * (passed / 24), ZERO length penalty.
  - Verified-trace SFT JSONL (`messages`): deduplicated 1.0-passing completions (<= 2 per prompt).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.ft_hf.modal_sandbox_grader import grade_batch_modal  # noqa: E402
from projects.ft_hf.verifier import verify_batch  # noqa: E402


def _sample_one_prompt(
    vllm_url: str,
    served_model: str,
    messages: list[dict[str, str]],
    *,
    group_size: int,
    max_tokens: int,
    seed: int,
) -> list[str]:
    base_vllm = vllm_url.rstrip("/")
    if not base_vllm.endswith("/v1"):
        base_vllm = f"{base_vllm}/v1"

    n_low = group_size // 2
    n_high = group_size - n_low
    batches = [(n_low, 0.7, seed), (n_high, 1.0, seed + 100003)] if group_size >= 2 else [(group_size, 0.8, seed)]
    completions: list[str] = []
    for n_req, temp_req, seed_req in batches:
        payload = {
            "model": served_model,
            "messages": messages,
            "n": n_req,
            "temperature": temp_req,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "seed": seed_req,
        }
        req = urllib.request.Request(
            f"{base_vllm}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        completions.extend(str(c["message"].get("content") or "") for c in body["choices"])
    return completions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vLLM rollouts + modal.Sandbox / local grading.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--grpo-output", type=Path, required=True)
    parser.add_argument("--sft-output", type=Path, required=True)
    parser.add_argument("--stats-output", type=Path, default=None)
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--verifier-backend", choices=("modal", "local"), default="modal")
    parser.add_argument("--num-sandboxes", type=int, default=16)
    parser.add_argument("--verify-workers", type=int, default=16)
    args = parser.parse_args()

    items = [json.loads(ln) for ln in args.prompts.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                _sample_one_prompt,
                args.vllm_url,
                args.served_model,
                it["prompt"],
                group_size=args.group_size,
                max_tokens=args.max_tokens,
                seed=args.seed + idx,
            )
            for idx, it in enumerate(items)
        ]
        all_groups = [f.result() for f in futs]

    flat_pairs: list[tuple[str, dict[str, Any]]] = []
    for it, comps in zip(items, all_groups, strict=True):
        for comp in comps:
            flat_pairs.append((comp, it["verifier_spec"]))

    telemetry: dict[str, Any] | None = None
    if args.verifier_backend == "modal":
        verifications, telemetry = grade_batch_modal(flat_pairs, num_sandboxes=args.num_sandboxes, cpu_cores=2.0)
    else:
        verifications = verify_batch(flat_pairs, max_workers=args.verify_workers)

    grpo_rows = []
    sft_rows = []
    pos = 0
    total_passes = 0
    non_deg = 0
    for it, comps in zip(items, all_groups, strict=True):
        vers = verifications[pos : pos + len(comps)]
        pos += len(comps)
        rewards = [round(float(v["train_reward"]), 6) for v in vers]
        passes = [int(v["strict_pass"]) for v in vers]
        total_passes += sum(passes)
        if len(set(rewards)) > 1:
            non_deg += 1
        grpo_rows.append(
            {
                "id": it["id"],
                "family": it["family"],
                "prompt": it["prompt"],
                "completions": [[{"role": "assistant", "content": c}] for c in comps],
                "rewards": rewards,
            }
        )
        seen: set[str] = set()
        kept = 0
        for c, sp in zip(comps, passes, strict=True):
            if sp == 1 and c.strip() not in seen and kept < 2:
                seen.add(c.strip())
                kept += 1
                sft_rows.append(
                    {
                        "id": f"{it['id']}_sft_{kept}",
                        "family": it["family"],
                        "messages": [*it["prompt"], {"role": "assistant", "content": c}],
                    }
                )

    args.grpo_output.parent.mkdir(parents=True, exist_ok=True)
    args.sft_output.parent.mkdir(parents=True, exist_ok=True)
    args.grpo_output.write_text("\n".join(json.dumps(r) for r in grpo_rows) + "\n", encoding="utf-8")
    args.sft_output.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    stats = {
        "groups": len(grpo_rows),
        "total_completions": len(flat_pairs),
        "train_pass_at_1_pct": round(100.0 * total_passes / max(len(flat_pairs), 1), 2),
        "non_degenerate_groups": non_deg,
        "sft_verified_traces": len(sft_rows),
        "modal_sandbox_telemetry": telemetry,
    }
    if args.stats_output:
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
