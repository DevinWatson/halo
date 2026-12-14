#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Sample multi-rollout trajectories from vLLM and grade them with SiliconBit-Bench's
hardened 32-vector verifier into Halo's Offline GRPO format (`prompt`, `completions`, `rewards`).

GRPO training rollout reward uses exact bitwise popcount shaping (zero length penalty):
- Passing (`32/32`): flat `1.0` (preserves full Harmony medium-thinking CoT)
- Failing (`< 32/32`): `0.15 * (matching_bits / 1024.0)` (`0.0` on empty/syntax/timeout/exception)
Held-out evaluation remains 100% strict binary exact-match `{0, 1}` with zero partial credit.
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

from projects.ft_gpt_oss.verifier import extract_final_channel, verify_item  # noqa: E402


def _sample_group(
    vllm_url: str,
    served_model: str,
    item: dict[str, Any],
    *,
    group_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str,
    mixed_temps: bool = True,
) -> dict[str, Any]:
    base_vllm = vllm_url.rstrip("/")
    if not base_vllm.endswith("/v1"):
        base_vllm = f"{base_vllm}/v1"

    # Mixed-temperature sampling (half @ T=0.7 + half @ T=1.0) maximizes intra-group variance
    if mixed_temps and group_size >= 2:
        n_low = group_size // 2
        n_high = group_size - n_low
        batches = [(n_low, 0.7, seed), (n_high, 1.0, seed + 100003)]
    else:
        batches = [(group_size, temperature, seed)]

    choices: list[dict[str, Any]] = []
    for n_req, temp_req, seed_req in batches:
        payload: dict[str, Any] = {
            "model": served_model,
            "messages": item["prompt"],
            "n": n_req,
            "temperature": temp_req,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "seed": seed_req,
        }
        if reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        req = urllib.request.Request(
            f"{base_vllm}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices.extend(body["choices"])

    completions: list[list[dict[str, Any]]] = []
    rewards: list[float] = []
    strict_passes: list[int] = []

    for choice in choices:
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        raw_content = msg.get("content") or ""
        content = extract_final_channel(raw_content)
        if not content:
            reward = 0.0
            strict = 0
        else:
            ver = verify_item(item, content)
            strict = int(ver["strict_pass"])
            reward = 1.0 if strict == 1 else float(ver["reward"])
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            assistant_msg["thinking"] = reasoning
        completions.append([assistant_msg])
        rewards.append(round(reward, 6))
        strict_passes.append(strict)

    out_row: dict[str, Any] = {
        "id": item["id"],
        "family": item["family"],
        "prompt": item["prompt"],
        "completions": completions,
        "rewards": rewards,
        "group_pass_count": sum(strict_passes),
    }
    if reasoning_effort:
        out_row["reasoning_effort"] = reasoning_effort
    return out_row


def generate_offline_grpo_dataset(
    prompts_jsonl: Path,
    out_jsonl: Path,
    *,
    vllm_url: str,
    served_model: str,
    group_size: int = 8,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    concurrency: int = 32,
    seed: int = 20261214,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    items = [json.loads(line) for line in prompts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                _sample_group,
                vllm_url,
                served_model,
                it,
                group_size=group_size,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed + idx,
                reasoning_effort=reasoning_effort,
            )
            for idx, it in enumerate(items)
        ]
        for fut in futs:
            rows.append(fut.result())

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            rec: dict[str, Any] = {
                "id": row["id"],
                "family": row["family"],
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": row["rewards"],
            }
            if "reasoning_effort" in row:
                rec["reasoning_effort"] = row["reasoning_effort"]
            fh.write(json.dumps(rec) + "\n")

    total_completions = sum(len(r["rewards"]) for r in rows)
    total_passes = sum(r["group_pass_count"] for r in rows)
    total_reward = sum(sum(r["rewards"]) for r in rows)
    groups_with_pass = sum(1 for r in rows if r["group_pass_count"] > 0)
    non_degenerate = sum(1 for r in rows if len(set(r["rewards"])) > 1)

    by_family: dict[str, dict[str, Any]] = {}
    for row in rows:
        fam = row["family"]
        st = by_family.setdefault(fam, {"groups": 0, "passes": 0, "completions": 0, "non_degenerate": 0})
        st["groups"] += 1
        st["passes"] += row["group_pass_count"]
        st["completions"] += len(row["rewards"])
        st["non_degenerate"] += int(len(set(row["rewards"])) > 1)
    for st in by_family.values():
        st["pass_at_1_pct"] = round(100.0 * st["passes"] / max(st["completions"], 1), 2)

    return {
        "groups": len(rows),
        "group_size": group_size,
        "total_completions": total_completions,
        "train_pass_at_1_pct": round(100.0 * total_passes / max(total_completions, 1), 2),
        "train_pass_at_k_pct": round(100.0 * groups_with_pass / max(len(rows), 1), 2),
        "mean_reward": round(total_reward / max(total_completions, 1), 4),
        "non_degenerate_groups": non_degenerate,
        "by_family": by_family,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vLLM rollouts + 32-vector rewards for Offline GRPO.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", default="unsloth/gpt-oss-20b-BF16")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--reasoning-effort", default="")
    args = parser.parse_args()

    stats = generate_offline_grpo_dataset(
        args.prompts,
        args.output,
        vllm_url=args.vllm_url,
        served_model=args.served_model,
        group_size=args.group_size,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort.strip(),
    )
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
