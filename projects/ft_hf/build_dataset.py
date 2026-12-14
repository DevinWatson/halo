#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Deterministic builder and overlap auditor for QwenInvariant-4B (ft-hf).

Generates:
  - 560 train items across 4 algorithmic data-structure invariant families (140 each)
  - 240 eval items:
      * 120 `id_inv` (in-distribution, 30 per family, disjoint phrasing & parameters)
      * 80 `ood_inv` (out-of-distribution composite invariant operators, 20 per family)
      * 40 `general_anchor` (non-invariant general algorithmic retention tasks)

Every item contains 24 deterministic property/counterexample assertions. All 800/800
reference oracles are verified through the hardened AST + RLIMIT verifier and then
stripped before writing the output JSONL files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from projects.ft_hf._families import (
    gen_anchor_coin_witness,
    gen_anchor_hop_shortest,
    gen_anchor_matrix_pow,
    gen_anchor_weighted_edit,
    gen_bounded_diff_subarray,
    gen_dag_critical_slack,
    gen_dsu_bipartite_parity,
    gen_dsu_checkpoint_rollback,
    gen_dsu_dynamic_lifetimes,
    gen_dsu_weighted_potential,
    gen_fenwick_order_stat,
    gen_histogram_span_rect,
    gen_lazy_add_min_witness,
    gen_lazy_affine_sum,
    gen_lazy_assign_xor,
    gen_lex_kahn_dag_longest,
    gen_ood_circular_window,
    gen_ood_dsu_mod_rollback,
    gen_ood_dsu_rollback_bipartite,
    gen_ood_fenwick_2d,
    gen_ood_min_times_sum,
    gen_ood_precedence_release_sched,
    gen_ood_segtree_clamp,
    gen_ood_sweep_capacity,
    gen_shortest_subarray_ge_k,
    gen_sweep_line_peak,
    gen_weighted_interval_dp,
    gen_window_jump_dp,
)
from projects.ft_hf.verifier import verify_batch

MASTER_SEED = 20261214
_WORD_RE = re.compile(r"[a-z0-9_]+")

GenFn = Callable[[random.Random, str, int], dict[str, Any]]

TRAIN_SCHEDULE: list[tuple[GenFn, int]] = [
    # Family 1: fenwick_segtree_lazy (140)
    (gen_lazy_affine_sum, 35),
    (gen_lazy_add_min_witness, 35),
    (gen_fenwick_order_stat, 35),
    (gen_lazy_assign_xor, 35),
    # Family 2: monotonic_deque_window (140)
    (gen_bounded_diff_subarray, 35),
    (gen_window_jump_dp, 35),
    (gen_histogram_span_rect, 35),
    (gen_shortest_subarray_ge_k, 35),
    # Family 3: dsu_rollback_invariant (140)
    (gen_dsu_checkpoint_rollback, 35),
    (gen_dsu_bipartite_parity, 35),
    (gen_dsu_weighted_potential, 35),
    (gen_dsu_dynamic_lifetimes, 35),
    # Family 4: topo_interval_sched (140)
    (gen_weighted_interval_dp, 35),
    (gen_lex_kahn_dag_longest, 35),
    (gen_sweep_line_peak, 35),
    (gen_dag_critical_slack, 35),
]

EVAL_ID_SCHEDULE: list[tuple[GenFn, int]] = [
    # Family 1: 30
    (gen_lazy_affine_sum, 8),
    (gen_lazy_add_min_witness, 8),
    (gen_fenwick_order_stat, 7),
    (gen_lazy_assign_xor, 7),
    # Family 2: 30
    (gen_bounded_diff_subarray, 8),
    (gen_window_jump_dp, 8),
    (gen_histogram_span_rect, 7),
    (gen_shortest_subarray_ge_k, 7),
    # Family 3: 30
    (gen_dsu_checkpoint_rollback, 8),
    (gen_dsu_bipartite_parity, 8),
    (gen_dsu_weighted_potential, 7),
    (gen_dsu_dynamic_lifetimes, 7),
    # Family 4: 30
    (gen_weighted_interval_dp, 8),
    (gen_lex_kahn_dag_longest, 8),
    (gen_sweep_line_peak, 7),
    (gen_dag_critical_slack, 7),
]

EVAL_OOD_SCHEDULE: list[tuple[GenFn, int]] = [
    (gen_ood_segtree_clamp, 10),
    (gen_ood_fenwick_2d, 10),
    (gen_ood_circular_window, 10),
    (gen_ood_min_times_sum, 10),
    (gen_ood_dsu_rollback_bipartite, 10),
    (gen_ood_dsu_mod_rollback, 10),
    (gen_ood_precedence_release_sched, 10),
    (gen_ood_sweep_capacity, 10),
]

EVAL_ANCHOR_SCHEDULE: list[tuple[GenFn, int]] = [
    (gen_anchor_matrix_pow, 10),
    (gen_anchor_weighted_edit, 10),
    (gen_anchor_hop_shortest, 10),
    (gen_anchor_coin_witness, 10),
]


def _prompt_text(prompt: Any, user_only: bool) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = []
        for msg in prompt:
            if not isinstance(msg, dict):
                continue
            if user_only and msg.get("role") != "user":
                continue
            parts.append(str(msg.get("content", "")))
        return "\n".join(parts)
    return str(prompt)


def _ngrams(text: str, mode: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower()) if mode == "word" else text.lower().split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _max_jaccard(
    set_a: list[set[tuple[str, ...]]],
    set_b: list[set[tuple[str, ...]]],
) -> float:
    best = 0.0
    for sa in set_a:
        if not sa:
            continue
        for sb in set_b:
            if not sb:
                continue
            inter = len(sa & sb)
            if inter == 0:
                continue
            union = len(sa) + len(sb) - inter
            jac = inter / union
            if jac > best:
                best = jac
    return round(best, 6)


def compute_overlap_metrics(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact & 5-gram Jaccard overlap between two prompt sets."""
    a_full_word = [_ngrams(_prompt_text(r["prompt"], False), "word") for r in rows_a]
    b_full_word = [_ngrams(_prompt_text(r["prompt"], False), "word") for r in rows_b]
    a_user_word = [_ngrams(_prompt_text(r["prompt"], True), "word") for r in rows_a]
    b_user_word = [_ngrams(_prompt_text(r["prompt"], True), "word") for r in rows_b]
    a_full_ws = [_ngrams(_prompt_text(r["prompt"], False), "ws") for r in rows_a]
    b_full_ws = [_ngrams(_prompt_text(r["prompt"], False), "ws") for r in rows_b]
    a_user_ws = [_ngrams(_prompt_text(r["prompt"], True), "ws") for r in rows_a]
    b_user_ws = [_ngrams(_prompt_text(r["prompt"], True), "ws") for r in rows_b]

    a_prompts = {_prompt_text(r["prompt"], False) for r in rows_a}
    b_prompts = {_prompt_text(r["prompt"], False) for r in rows_b}
    a_ids = {r.get("id", "") for r in rows_a}
    b_ids = {r.get("id", "") for r in rows_b}

    wf = _max_jaccard(a_full_word, b_full_word)
    wu = _max_jaccard(a_user_word, b_user_word)
    sf = _max_jaccard(a_full_ws, b_full_ws)
    su = _max_jaccard(a_user_ws, b_user_ws)

    return {
        "count_a": len(rows_a),
        "count_b": len(rows_b),
        "exact_prompt_overlap": len(a_prompts & b_prompts),
        "exact_id_overlap": len((a_ids & b_ids) - {""}),
        "max_5gram_jaccard_word_full": wf,
        "max_5gram_jaccard_word_user": wu,
        "max_5gram_jaccard_ws_full": sf,
        "max_5gram_jaccard_ws_user": su,
        "pass_threshold_0_05": max(wf, wu, sf, su) < 0.05,
    }


def _build_split(
    schedule: list[tuple[GenFn, int]],
    split: str,
    rng: random.Random,
    start_idx: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    items: list[dict[str, Any]] = []
    oracles: list[str] = []
    idx = start_idx
    for gen_fn, count in schedule:
        for _ in range(count):
            rec = gen_fn(rng, split, idx)
            assert len(rec["verifier_spec"]["tests"]) == 24, (
                f"Expected 24 tests for {rec['verifier_spec']['fn_name']}, "
                f"got {len(rec['verifier_spec']['tests'])}"
            )
            item_id = f"qi-{split}-{rec['subfamily']}-{idx:04d}"
            items.append(
                {
                    "id": item_id,
                    "split": split,
                    "family": rec["family"],
                    "subfamily": rec["subfamily"],
                    "prompt": rec["prompt"],
                    "verifier_spec": rec["verifier_spec"],
                }
            )
            oracles.append(f"```python\n{rec['oracle_code']}\n```")
            idx += 1
    return items, oracles


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_all(
    out_dir: Path,
    seed: int = MASTER_SEED,
    cross_track_files: list[Path] | None = None,
    verify_workers: int = 16,
) -> dict[str, Any]:
    """Generate, oracle-verify, strip, audit, and write QwenInvariant-4B datasets."""
    rng = random.Random(seed)

    train_items, train_oracles = _build_split(TRAIN_SCHEDULE, "train", rng, 1000)
    id_items, id_oracles = _build_split(EVAL_ID_SCHEDULE, "id_inv", rng, 2000)
    ood_items, ood_oracles = _build_split(EVAL_OOD_SCHEDULE, "ood_inv", rng, 3000)
    anchor_items, anchor_oracles = _build_split(EVAL_ANCHOR_SCHEDULE, "general_anchor", rng, 4000)

    eval_items = id_items + ood_items + anchor_items
    eval_oracles = id_oracles + ood_oracles + anchor_oracles

    all_items = train_items + eval_items
    all_oracles = train_oracles + eval_oracles

    assert len(train_items) == 560, f"Expected 560 train, got {len(train_items)}"
    assert len(eval_items) == 240, f"Expected 240 eval, got {len(eval_items)}"
    assert len(id_items) == 120
    assert len(ood_items) == 80
    assert len(anchor_items) == 40

    # Verify all 800/800 oracles through the hardened AST + RLIMIT verifier.
    pairs = [(orc, it["verifier_spec"]) for orc, it in zip(all_oracles, all_items, strict=True)]
    grades = verify_batch(pairs, max_workers=verify_workers, timeout_s=4.0)

    failures = []
    for it, gr in zip(all_items, grades, strict=True):
        if gr["strict_pass"] != 1 or gr["passed"] != 24 or gr["total"] != 24:
            failures.append({"id": it["id"], "grade": gr})
    if failures:
        raise RuntimeError(f"Oracle verification failed on {len(failures)} items: {failures[:3]}")

    # Ensure zero oracle leakage in emitted records.
    for it in all_items:
        assert "oracle_code" not in it
        assert "solution" not in it

    # Train vs eval overlap audit.
    train_eval_audit = compute_overlap_metrics(train_items, eval_items)
    cross_track_audits: dict[str, Any] = {}
    if cross_track_files:
        for p in cross_track_files:
            if not p.exists():
                continue
            ext_rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            ext_rows = [r for r in ext_rows if "prompt" in r]
            if ext_rows:
                cross_track_audits[str(p)] = compute_overlap_metrics(all_items, ext_rows)

    all_pass = train_eval_audit["pass_threshold_0_05"] and all(
        v["pass_threshold_0_05"] for v in cross_track_audits.values()
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "qweninvariant_train.jsonl"
    eval_path = out_dir / "qweninvariant_eval.jsonl"
    audit_path = out_dir / "overlap_audit.json"
    manifest_path = out_dir / "dataset_manifest.json"

    with train_path.open("w", encoding="utf-8") as fh:
        for row in train_items:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    with eval_path.open("w", encoding="utf-8") as fh:
        for row in eval_items:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    audit_report = {
        "train_count": len(train_items),
        "eval_count": len(eval_items),
        "oracle_verified": len(all_items),
        "oracle_total": len(all_items),
        "oracle_stripped": True,
        "train_vs_eval": train_eval_audit,
        "cross_track": cross_track_audits,
        "pass_threshold_0_05": all_pass,
    }
    audit_path.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "benchmark": "QwenInvariant-4B",
        "seed": seed,
        "train_count": len(train_items),
        "eval_count": len(eval_items),
        "eval_split_counts": dict(Counter(r["split"] for r in eval_items)),
        "train_family_counts": dict(Counter(r["family"] for r in train_items)),
        "eval_family_counts": dict(Counter(r["family"] for r in eval_items)),
        "assertions_per_item": 24,
        "oracle_verified_count": len(all_items),
        "train_sha256": _sha256_file(train_path),
        "eval_sha256": _sha256_file(eval_path),
        "overlap_pass": all_pass,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"audit": audit_report, "manifest": manifest}


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Build QwenInvariant-4B (560/240) benchmark")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("projects/ft_hf/data"),
        help="Output directory for JSONL datasets and audit JSON",
    )
    parser.add_argument("--seed", type=int, default=MASTER_SEED)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--cross-track",
        type=Path,
        nargs="*",
        default=[],
        help="Optional sibling ft-* JSONL paths for cross-track 5-gram Jaccard audit",
    )
    args = parser.parse_args()
    report = build_all(
        out_dir=args.out_dir,
        seed=args.seed,
        cross_track_files=args.cross_track,
        verify_workers=args.workers,
    )
    import sys  # noqa: PLC0415

    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["audit"]["pass_threshold_0_05"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
