#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Sample multi-rollout trajectories from vLLM and grade them with Glimmer-SpecVerify executable verifiers
into Halo's Offline GRPO dataset format (`prompt`, `completions`, `rewards`)."""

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

from projects.ft_meta.evaluate import extract_final_user_segment  # noqa: E402
from projects.ft_meta.verifier import verify_item  # noqa: E402


def _sample_group(
    vllm_url: str,
    served_model: str,
    item: dict[str, Any],
    group_size: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    effort = item.get("reasoning_effort") or "medium"
    payload = {
        "model": served_model,
        "messages": item["prompt"],
        "n": group_size,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    req = urllib.request.Request(
        f"{vllm_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    completions: list[list[dict[str, Any]]] = []
    rewards: list[float] = []
    strict_passes: list[int] = []
    for choice in body["choices"]:
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        raw_content = msg.get("content") or ""
        content = (
            extract_final_user_segment(raw_content) if "to=user<|message|>" in raw_content else raw_content.strip()
        )
        ver = verify_item(item, content)
        is_clean_fence = content.startswith("```") and content.endswith("```")
        # Small tie-breaking bonus for clean fenced formatting and concise reasoning without altering strict_pass.
        reward = float(ver["reward"]) + (0.02 if is_clean_fence else 0.0)
        if not content:
            reward = -0.1
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        completions.append([assistant_msg])
        rewards.append(round(reward, 6))
        strict_passes.append(int(ver["strict_pass"]))

    return {
        "id": item["id"],
        "family": item["family"],
        "reasoning_effort": effort,
        "prompt": item["prompt"],
        "completions": completions,
        "rewards": rewards,
        "group_pass_count": sum(strict_passes),
    }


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
    seed: int = 20261205,
) -> dict[str, Any]:
    items = [json.loads(line) for line in prompts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(_sample_group, vllm_url, served_model, it, group_size, temperature, max_tokens, seed + idx)
            for idx, it in enumerate(items)
        ]
        for fut in futs:
            rows.append(fut.result())

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "family": r["family"],
                        "reasoning_effort": r["reasoning_effort"],
                        "prompt": r["prompt"],
                        "completions": r["completions"],
                        "rewards": r["rewards"],
                    }
                )
                + "\n"
            )

    total_completions = sum(len(r["rewards"]) for r in rows)
    total_passes = sum(r["group_pass_count"] for r in rows)
    groups_with_pass = sum(1 for r in rows if r["group_pass_count"] > 0)
    non_degenerate = sum(1 for r in rows if len(set(r["rewards"])) > 1)
    return {
        "groups": len(rows),
        "group_size": group_size,
        "total_completions": total_completions,
        "train_pass_at_1_pct": round(100.0 * total_passes / max(total_completions, 1), 2),
        "train_pass_at_k_pct": round(100.0 * groups_with_pass / max(len(rows), 1), 2),
        "non_degenerate_groups": non_degenerate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vLLM rollouts + executable rewards for Offline GRPO.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261205)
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
    )
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
