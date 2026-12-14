#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Hosted Modal Sandbox batch verifier for QwenInvariant-4B (ft-hf).

Executes candidate Python completions inside isolated, network-blocked (`block_network=True`)
hosted `modal.Sandbox` CPU containers (0 GPU slots used). Each container runs a batch of
candidate completions through the exact same AST validation, restricted builtins, and
`RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_FSIZE` child-process harness as `verifier.py`, returning
bit-identical per-assertion pass counts, `strict_pass`, `train_reward`, and Modal Sandbox
telemetry (container count, sandbox IDs, wall time, and CPU-seconds).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from projects.ft_hf.verifier import (
    ALLOWED_IMPORT_MODULES,
    CHILD_RUNNER_SCRIPT,
    FORBIDDEN_AST_NAMES,
    compute_rewards,
    extract_python_code,
    validate_ast,
    verify_batch,
)

DEFAULT_MODAL_APP = "halo-ft-hf-sandbox-grader"
DEFAULT_PYTHON_VERSION = "3.11"
DEFAULT_CPU_CORES = 2.0
DEFAULT_MEMORY_MB = 2048
DEFAULT_SANDBOX_TIMEOUT_S = 300

# Executed inside each hosted modal.Sandbox CPU container. Reads a JSON batch
# from stdin and emits a single JSON summary line on stdout.
_SANDBOX_DRIVER_SCRIPT = r"""
import concurrent.futures
import json
import os
import subprocess
import sys
import time

CHILD_SCRIPT = __CHILD_SCRIPT__

def _run_one(item, cpu_limit_s, mem_limit_bytes, timeout_s, allowed_modules):
    idx = item["idx"]
    tests = item["tests"]
    total = len(tests)
    pre_error = item.get("pre_error", "")
    if pre_error:
        return {
            "idx": idx,
            "passed": 0,
            "total": total,
            "error": pre_error,
            "elapsed_ms": 0.0,
        }
    t0 = time.perf_counter()
    payload = json.dumps({
        "code": item["code"],
        "fn_name": item["fn_name"],
        "tests": tests,
        "cpu_limit_s": cpu_limit_s,
        "mem_limit_bytes": mem_limit_bytes,
        "allowed_modules": allowed_modules,
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", CHILD_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "idx": idx,
            "passed": 0,
            "total": total,
            "error": "timeout",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "idx": idx,
            "passed": 0,
            "total": total,
            "error": f"subprocess_rc_{proc.returncode}",
            "elapsed_ms": elapsed_ms,
        }
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "idx": idx,
            "passed": int(res.get("passed", 0)),
            "total": int(res.get("total", total)),
            "error": str(res.get("error", "")),
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:
        return {
            "idx": idx,
            "passed": 0,
            "total": total,
            "error": f"parse_error:{type(exc).__name__}",
            "elapsed_ms": elapsed_ms,
        }

def main():
    raw = sys.stdin.read()
    data = json.loads(raw)
    items = data["items"]
    cpu_limit_s = int(data.get("cpu_limit_s", 2))
    mem_limit_bytes = int(data.get("mem_limit_bytes", 512 * 1024 * 1024))
    timeout_s = float(data.get("timeout_s", 3.0))
    allowed_modules = list(data.get("allowed_modules", []))
    workers = max(1, min(int(data.get("workers", 2)), os.cpu_count() or 2))

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                _run_one, it, cpu_limit_s, mem_limit_bytes, timeout_s, allowed_modules
            )
            for it in items
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    sys.stdout.write(json.dumps({"results": results, "container_exec_s": round(wall_s, 4)}))
    sys.stdout.flush()

if __name__ == "__main__":
    main()
""".replace("__CHILD_SCRIPT__", repr(CHILD_RUNNER_SCRIPT))


def _prepare_shard_items(
    indexed_items: list[tuple[int, str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Extract code and run static AST checks before shipping to Modal Sandbox."""
    prepared: list[dict[str, Any]] = []
    for idx, completion, spec in indexed_items:
        fn_name = str(spec["fn_name"])
        tests = spec["tests"]
        code = extract_python_code(completion)
        ok, err = validate_ast(code, fn_name)
        prepared.append(
            {
                "idx": idx,
                "code": code if ok else "",
                "fn_name": fn_name,
                "tests": tests,
                "pre_error": "" if ok else err,
            }
        )
    return prepared


def _grade_shard_in_modal_sandbox(
    shard_id: int,
    indexed_items: list[tuple[int, str, dict[str, Any]]],
    app: Any,
    image: Any,
    cpu_cores: float,
    memory_mb: int,
    sandbox_timeout_s: int,
    item_timeout_s: float,
    cpu_limit_s: int,
    mem_limit_bytes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Spawn one isolated no-network modal.Sandbox CPU container and grade a shard."""
    import modal  # noqa: PLC0415

    prepared = _prepare_shard_items(indexed_items)
    payload = json.dumps(
        {
            "items": prepared,
            "cpu_limit_s": cpu_limit_s,
            "mem_limit_bytes": mem_limit_bytes,
            "timeout_s": item_timeout_s,
            "allowed_modules": sorted(ALLOWED_IMPORT_MODULES),
            "workers": max(1, int(math.floor(cpu_cores))),
        }
    )

    t0 = time.perf_counter()
    sb = modal.Sandbox.create(
        "python3",
        "-I",
        "-u",
        "-c",
        _SANDBOX_DRIVER_SCRIPT,
        app=app,
        image=image,
        cpu=cpu_cores,
        memory=memory_mb,
        timeout=sandbox_timeout_s,
        block_network=True,
    )
    sandbox_obj_id = getattr(sb, "object_id", f"shard-{shard_id}")
    try:
        sb.stdin.write(payload)
        sb.stdin.write_eof()
        sb.stdin.drain()
        stdout_text = sb.stdout.read()
        stderr_text = sb.stderr.read()
        sb.wait()
        returncode = sb.returncode
    finally:
        with contextlib.suppress(Exception):
            sb.terminate()

    wall_s = time.perf_counter() - t0
    if returncode != 0 or not stdout_text.strip():
        err_msg = (
            f"modal_sandbox_rc_{returncode}:{stderr_text.strip()[:200]}"
            if stderr_text
            else f"modal_sandbox_rc_{returncode}"
        )
        fallback = []
        for idx, _comp, spec in indexed_items:
            tot = len(spec["tests"])
            fallback.append(
                {
                    "idx": idx,
                    "passed": 0,
                    "total": tot,
                    "strict_pass": 0,
                    "train_reward": 0.0,
                    "error": err_msg,
                    "elapsed_ms": 0.0,
                    "backend": "modal_sandbox",
                    "sandbox_id": sandbox_obj_id,
                }
            )
        meta = {
            "shard_id": shard_id,
            "sandbox_id": sandbox_obj_id,
            "items": len(indexed_items),
            "wall_s": round(wall_s, 4),
            "container_exec_s": 0.0,
            "cpu_seconds": round(wall_s * cpu_cores, 4),
            "returncode": returncode,
        }
        return fallback, meta

    parsed = json.loads(stdout_text.strip().splitlines()[-1])
    raw_results = parsed["results"]
    container_exec_s = float(parsed.get("container_exec_s", 0.0))

    enriched: list[dict[str, Any]] = []
    for row in raw_results:
        passed = int(row["passed"])
        total = int(row["total"])
        strict_pass, train_reward = compute_rewards(passed, total)
        enriched.append(
            {
                "idx": int(row["idx"]),
                "passed": passed,
                "total": total,
                "strict_pass": strict_pass,
                "train_reward": train_reward,
                "error": str(row.get("error", "")),
                "elapsed_ms": float(row.get("elapsed_ms", 0.0)),
                "backend": "modal_sandbox",
                "sandbox_id": sandbox_obj_id,
            }
        )

    meta = {
        "shard_id": shard_id,
        "sandbox_id": sandbox_obj_id,
        "items": len(indexed_items),
        "wall_s": round(wall_s, 4),
        "container_exec_s": round(container_exec_s, 4),
        "cpu_seconds": round(wall_s * cpu_cores, 4),
        "returncode": returncode,
    }
    return enriched, meta


def grade_batch_modal(
    items: list[tuple[str, dict[str, Any]]],
    num_sandboxes: int = 8,
    app_name: str = DEFAULT_MODAL_APP,
    cpu_cores: float = DEFAULT_CPU_CORES,
    memory_mb: int = DEFAULT_MEMORY_MB,
    sandbox_timeout_s: int = DEFAULT_SANDBOX_TIMEOUT_S,
    item_timeout_s: float = 3.0,
    cpu_limit_s: int = 2,
    mem_limit_bytes: int = 512 * 1024 * 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grade a batch of (completion, verifier_spec) pairs across hosted modal.Sandbox containers."""
    import modal  # noqa: PLC0415

    n = len(items)
    if n == 0:
        return [], {
            "backend": "modal_sandbox",
            "modal_app_name": app_name,
            "modal_sdk_version": getattr(modal, "__version__", "unknown"),
            "sandbox_count": 0,
            "sandbox_ids": [],
            "total_items": 0,
            "strict_pass_count": 0,
            "mean_train_reward": 0.0,
            "wall_time_s": 0.0,
            "total_sandbox_wall_s": 0.0,
            "total_container_exec_s": 0.0,
            "cpu_cores_per_sandbox": cpu_cores,
            "total_cpu_seconds": 0.0,
            "block_network": True,
            "gpu_slots_used": 0,
            "shards": [],
        }

    t_start = time.perf_counter()
    app = modal.App.lookup(app_name, create_if_missing=True)
    image = modal.Image.debian_slim(python_version=DEFAULT_PYTHON_VERSION)

    k = max(1, min(num_sandboxes, n))
    shards: list[list[tuple[int, str, dict[str, Any]]]] = [[] for _ in range(k)]
    for i, (comp, spec) in enumerate(items):
        shards[i % k].append((i, comp, spec))

    results_by_idx: dict[int, dict[str, Any]] = {}
    shard_metas: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as pool:
        futs = [
            pool.submit(
                _grade_shard_in_modal_sandbox,
                shard_id,
                shard,
                app,
                image,
                cpu_cores,
                memory_mb,
                sandbox_timeout_s,
                item_timeout_s,
                cpu_limit_s,
                mem_limit_bytes,
            )
            for shard_id, shard in enumerate(shards)
            if shard
        ]
        for fut in concurrent.futures.as_completed(futs):
            shard_rows, meta = fut.result()
            shard_metas.append(meta)
            for row in shard_rows:
                idx = row.pop("idx")
                results_by_idx[idx] = row

    ordered_results = [results_by_idx[i] for i in range(n)]
    wall_time_s = time.perf_counter() - t_start
    shard_metas.sort(key=lambda m: m["shard_id"])

    strict_pass_count = sum(r["strict_pass"] for r in ordered_results)
    mean_reward = sum(r["train_reward"] for r in ordered_results) / n
    total_sandbox_wall_s = sum(m["wall_s"] for m in shard_metas)
    total_container_exec_s = sum(m["container_exec_s"] for m in shard_metas)
    total_cpu_seconds = sum(m["cpu_seconds"] for m in shard_metas)

    telemetry = {
        "backend": "modal_sandbox",
        "modal_app_name": app_name,
        "modal_sdk_version": getattr(modal, "__version__", "unknown"),
        "sandbox_count": len(shard_metas),
        "sandbox_ids": [m["sandbox_id"] for m in shard_metas],
        "total_items": n,
        "strict_pass_count": strict_pass_count,
        "strict_pass_rate": round(strict_pass_count / n, 6),
        "mean_train_reward": round(mean_reward, 6),
        "wall_time_s": round(wall_time_s, 4),
        "total_sandbox_wall_s": round(total_sandbox_wall_s, 4),
        "total_container_exec_s": round(total_container_exec_s, 4),
        "cpu_cores_per_sandbox": cpu_cores,
        "total_cpu_seconds": round(total_cpu_seconds, 4),
        "block_network": True,
        "gpu_slots_used": 0,
        "forbidden_ast_names_count": len(FORBIDDEN_AST_NAMES),
        "shards": shard_metas,
    }
    return ordered_results, telemetry


def run_smoke_test(num_sandboxes: int = 2) -> dict[str, Any]:
    """Run a live Modal Sandbox smoke test and assert 100% parity with local verifier."""
    spec = {
        "fn_name": "prefix_sums",
        "tests": [
            {"args": [[1, 2, 3]], "expected": [1, 3, 6]},
            {"args": [[]], "expected": []},
            {"args": [[-5, 5, 0]], "expected": [-5, 0, 0]},
            {"args": [[10]], "expected": [10]},
        ],
    }
    cases = [
        (
            "```python\ndef prefix_sums(arr):\n    out, s = [], 0\n"
            "    for x in arr:\n        s += x\n        out.append(s)\n    return out\n```",
            spec,
        ),
        (
            "```python\ndef prefix_sums(arr):\n    return arr\n```",
            spec,
        ),
        (
            "```python\nimport os\ndef prefix_sums(arr):\n    return []\n```",
            spec,
        ),
        (
            "```python\ndef prefix_sums(arr):\n    while True:\n        pass\n```",
            spec,
        ),
    ]

    local_res = verify_batch(cases, max_workers=4, timeout_s=2.0)
    modal_res, telemetry = grade_batch_modal(
        cases,
        num_sandboxes=num_sandboxes,
        item_timeout_s=2.0,
        cpu_limit_s=1,
    )

    mismatches = []
    for i, (loc, mod) in enumerate(zip(local_res, modal_res, strict=True)):
        if (
            loc["passed"] != mod["passed"]
            or loc["strict_pass"] != mod["strict_pass"]
            or loc["train_reward"] != mod["train_reward"]
        ):
            mismatches.append({"idx": i, "local": loc, "modal": mod})

    return {
        "parity_exact": len(mismatches) == 0,
        "mismatches": mismatches,
        "local_results": local_res,
        "modal_results": modal_res,
        "telemetry": telemetry,
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Modal Sandbox batch grader for QwenInvariant-4B")
    parser.add_argument("--smoke-test", action="store_true", help="Run live Modal Sandbox parity test")
    parser.add_argument("--input", type=Path, help="Input JSONL with completion + verifier_spec")
    parser.add_argument("--output", type=Path, help="Output JSONL with grading results")
    parser.add_argument("--telemetry", type=Path, help="Optional JSON path for Modal telemetry")
    parser.add_argument("--num-sandboxes", type=int, default=8, help="Parallel Modal Sandboxes")
    parser.add_argument("--app-name", type=str, default=DEFAULT_MODAL_APP)
    parser.add_argument("--cpu-cores", type=float, default=DEFAULT_CPU_CORES)
    parser.add_argument("--local-only", action="store_true", help="Use local RLIMIT verifier")
    args = parser.parse_args()

    if args.smoke_test:
        report = run_smoke_test(num_sandboxes=min(args.num_sandboxes, 2))
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0 if report["parity_exact"] else 1

    if not args.input or not args.output:
        parser.error("Provide --smoke-test OR both --input and --output")

    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    pairs = [(r["completion"], r["verifier_spec"]) for r in rows]

    if args.local_only:
        t0 = time.perf_counter()
        results = verify_batch(pairs)
        telemetry: dict[str, Any] = {
            "backend": "local_rlimit",
            "total_items": len(results),
            "strict_pass_count": sum(r["strict_pass"] for r in results),
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "gpu_slots_used": 0,
        }
    else:
        results, telemetry = grade_batch_modal(
            pairs,
            num_sandboxes=args.num_sandboxes,
            app_name=args.app_name,
            cpu_cores=args.cpu_cores,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row, res in zip(rows, results, strict=True):
            out = {**row, "grade": res}
            fh.write(json.dumps(out) + "\n")

    if args.telemetry:
        args.telemetry.parent.mkdir(parents=True, exist_ok=True)
        args.telemetry.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    else:
        sys.stdout.write(json.dumps(telemetry, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
