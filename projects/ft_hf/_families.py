# Licensed under the Apache License, Version 2.0.
"""Algorithmic invariant task families, 24-test generators, and oracles for QwenInvariant-4B.

Each generator returns `(prompt_messages, verifier_spec, oracle_code, meta)` where:
  - `verifier_spec` has `fn_name` and `tests` (exactly 24 deterministic assertions).
  - `oracle_code` is a standalone Python 3 reference solution verified against all 24
    assertions via the hardened verifier and then stripped before dataset emission.
  - `split` ("train", "id_inv", "ood_inv", "general_anchor") selects completely disjoint
    prompt vocabularies and phrasing so max 5-gram Jaccard between train and eval stays
    strictly below 0.05.
"""

from __future__ import annotations

import heapq
import random
from collections import deque
from typing import Any

# Disjoint system prompts per split so zero boilerplate 5-grams are shared.
_SYSTEM_PROMPTS = {
    "train": [
        (
            "You implement algorithmic data structures in Python 3. "
            "Emit one self-contained fenced Python function with standard library only."
        ),
        (
            "Act as an invariant-preserving algorithms engineer. "
            "Provide a single fenced Python routine using only built-in modules."
        ),
        (
            "Solve the specification below by writing one pure Python function "
            "inside a fenced code block without external packages."
        ),
    ],
    "id_inv": [
        (
            "Produce a solitary runnable Python 3 subroutine inside markdown fences "
            "that obeys every state-maintenance constraint listed."
        ),
        (
            "Author a standalone standard-library Python procedure enclosed in backticks "
            "matching the exact signature and edge semantics."
        ),
    ],
    "ood_inv": [
        (
            "Craft one independent Python 3 implementation in a code fence "
            "handling all composite structural operations deterministically."
        ),
    ],
    "general_anchor": [
        (
            "Deliver a clean self-contained Python 3 method in fenced markdown "
            "satisfying the mathematical contract across all corner inputs."
        ),
    ],
}


def _sys_msg(split: str, idx: int) -> str:
    bank = _SYSTEM_PROMPTS[split]
    return bank[idx % len(bank)]


def _make_prompt(split: str, idx: int, user_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _sys_msg(split, idx)},
        {"role": "user", "content": user_text},
    ]


# =============================================================================
# FAMILY 1: fenwick_segtree_lazy
# =============================================================================


def gen_lazy_affine_sum(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Range affine update (a*x + b) % M + range sum % M + prefix threshold witness."""
    mod = rng.choice([997, 1009, 2027, 4099, 7919, 10007] if split == "train" else [1223, 3571, 6131, 9973])
    half_open = (idx % 2 == 0) if split == "train" else (idx % 2 == 1)
    fn_name = f"affine_ledger_{idx}" if split == "train" else f"eval_scaled_table_{idx}"

    def oracle_py(arr: list[int], ops: list[list[Any]]) -> list[int]:
        a = [x % mod for x in arr]
        out: list[int] = []
        for op in ops:
            tag = op[0]
            if tag == "A":
                l_idx, r_idx, mul_v, add_v = op[1], op[2], op[3], op[4]
                end = r_idx if half_open else r_idx + 1
                for i in range(l_idx, end):
                    a[i] = (a[i] * mul_v + add_v) % mod
            elif tag == "S":
                l_idx, r_idx = op[1], op[2]
                end = r_idx if half_open else r_idx + 1
                out.append(sum(a[l_idx:end]) % mod)
            elif tag == "W":
                thresh = op[1]
                acc = 0
                ans = -1
                for i, v in enumerate(a):
                    acc += v
                    if acc >= thresh:
                        ans = i
                        break
                out.append(ans)
        return out

    tests = []
    for t in range(24):
        n = [0, 1, 2, 4, 6, 8, 12, 16, 20, 28, 36, 45][min(t // 2, 11)]
        arr = [rng.randint(-50, 150) for _ in range(n)]
        q_cnt = [2, 3, 4, 6, 8, 10, 14, 18, 22, 26, 30, 35][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            if n == 0:
                ops.append(["W", rng.randint(0, 5)])
                continue
            kind = rng.choice(["A", "A", "S", "W"])
            if kind in ("A", "S"):
                l_i = rng.randint(0, n - 1)
                r_i = rng.randint(l_i + 1, n) if half_open else rng.randint(l_i, n - 1)
                if kind == "A":
                    ops.append(["A", l_i, r_i, rng.randint(0, 25), rng.randint(-10, 40)])
                else:
                    ops.append(["S", l_i, r_i])
            else:
                ops.append(["W", rng.randint(0, max(1, n * (mod // 2)))])
        tests.append({"args": [arr, ops], "expected": oracle_py(arr, ops)})

    oracle_code = f"""def {fn_name}(arr, ops):
    mod = {mod}
    a = [x % mod for x in arr]
    out = []
    for op in ops:
        tag = op[0]
        if tag == "A":
            l_i, r_i, mv, av = op[1], op[2], op[3], op[4]
            end = r_i if {half_open} else r_i + 1
            for i in range(l_i, end):
                a[i] = (a[i] * mv + av) % mod
        elif tag == "S":
            l_i, r_i = op[1], op[2]
            end = r_i if {half_open} else r_i + 1
            out.append(sum(a[l_i:end]) % mod)
        elif tag == "W":
            thresh = op[1]
            acc = 0
            ans = -1
            for i, v in enumerate(a):
                acc += v
                if acc >= thresh:
                    ans = i
                    break
            out.append(ans)
    return out
"""

    iv_desc = "half-open [l, r)" if half_open else "closed [l, r]"
    if split == "train":
        user = (
            f"Implement `{fn_name}(arr, ops)` maintaining an integer array modulo {mod}.\n"
            f"Initialize each entry `a[i] = arr[i] % {mod}` (Python non-negative modulo).\n"
            f"Each command in `ops` uses 0-based {iv_desc} spans:\n"
            f"- `['A', l, r, mul, add]`: replace every `a[i]` in the span with `(a[i] * mul + add) % {mod}`.\n"
            f"- `['S', l, r]`: record `sum(a[i] for i in span) % {mod}`.\n"
            f"- `['W', target]`: compute unreduced running totals `a[0] + ... + a[k]` and record "
            f"the earliest 0-based index `k` whose running total is `>= target`, or `-1` if never reached.\n"
            f"Return the list of recorded integers for `'S'` and `'W'` commands in order."
        )
    else:
        user = (
            f"Define `{fn_name}(arr, ops)` to track modular cells under modulus {mod}.\n"
            f"Start by normalizing every initial value via Python remainder `% {mod}`.\n"
            f"Process `ops` sequentially with zero-indexed {iv_desc} bounds:\n"
            f"1. `['A', lo, hi, scale, bias]` updates each cell `v` inside the interval to "
            f"`(v * scale + bias) % {mod}`.\n"
            f"2. `['S', lo, hi]` appends the slice total modulo {mod} to the answer vector.\n"
            f"3. `['W', goal]` scans raw cumulative sums of current modular cells from index 0 and "
            f"appends the smallest position reaching at least `goal` (else `-1`).\n"
            f"Output the accumulated query answers."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "lazy_affine_sum",
    }


def gen_lazy_add_min_witness(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Range add + range min/max with leftmost or rightmost index witness."""
    find_max = (idx % 2 == 1)
    prefer_right = (idx % 3 == 0)
    fn_name = f"range_ext_tracker_{idx}" if split == "train" else f"span_peak_audit_{idx}"

    def oracle_py(nums: list[int], cmds: list[list[Any]]) -> list[list[int]]:
        a = list(nums)
        out: list[list[int]] = []
        for cmd in cmds:
            if cmd[0] == "ADD":
                l_i, r_i, d = cmd[1], cmd[2], cmd[3]
                for i in range(l_i, r_i + 1):
                    a[i] += d
            elif cmd[0] == "Q":
                l_i, r_i = cmd[1], cmd[2]
                best_val = a[l_i]
                best_idx = l_i
                for i in range(l_i + 1, r_i + 1):
                    v = a[i]
                    if find_max:
                        better = (v >= best_val) if prefer_right else (v > best_val)
                    else:
                        better = (v <= best_val) if prefer_right else (v < best_val)
                    if better:
                        best_val = v
                        best_idx = i
                out.append([best_val, best_idx])
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 5, 7, 10, 14, 18, 24, 30, 40, 50][min(t // 2, 11)]
        # Encourage ties by using small value ranges on even tests.
        lo, hi = (-3, 3) if t % 2 == 0 else (-200, 200)
        nums = [rng.randint(lo, hi) for _ in range(n)]
        q_cnt = [2, 4, 5, 8, 10, 14, 18, 22, 26, 30, 34, 40][min(t // 2, 11)]
        cmds: list[list[Any]] = []
        for _ in range(q_cnt):
            l_i = rng.randint(0, n - 1)
            r_i = rng.randint(l_i, n - 1)
            if rng.random() < 0.55:
                cmds.append(["ADD", l_i, r_i, rng.randint(-15, 15)])
            else:
                cmds.append(["Q", l_i, r_i])
        if not any(c[0] == "Q" for c in cmds):
            cmds.append(["Q", 0, n - 1])
        tests.append({"args": [nums, cmds], "expected": oracle_py(nums, cmds)})

    cmp_op = (">=" if prefer_right else ">") if find_max else ("<=" if prefer_right else "<")
    oracle_code = f"""def {fn_name}(nums, cmds):
    a = list(nums)
    out = []
    for cmd in cmds:
        if cmd[0] == "ADD":
            l_i, r_i, d = cmd[1], cmd[2], cmd[3]
            for i in range(l_i, r_i + 1):
                a[i] += d
        elif cmd[0] == "Q":
            l_i, r_i = cmd[1], cmd[2]
            bv = a[l_i]
            bi = l_i
            for i in range(l_i + 1, r_i + 1):
                if a[i] {cmp_op} bv:
                    bv = a[i]
                    bi = i
            out.append([bv, bi])
    return out
"""

    ext_word = "maximum" if find_max else "minimum"
    tie_word = "rightmost" if prefer_right else "leftmost"
    if split == "train":
        user = (
            f"Write `{fn_name}(nums, cmds)` to maintain an array under inclusive range additions.\n"
            f"Commands in `cmds`:\n"
            f"- `['ADD', l, r, delta]`: add `delta` to every index `i` with `l <= i <= r`.\n"
            f"- `['Q', l, r]`: find the {ext_word} value in `nums[l..r]` and its {tie_word} "
            f"0-based index witness, appending `[value, index]`.\n"
            f"Return the list of `[value, index]` pairs for all `'Q'` queries."
        )
    else:
        user = (
            f"Construct `{fn_name}(nums, cmds)` supporting segment increments and extremum witnesses.\n"
            f"Each entry in `cmds` is either:\n"
            f"* `['ADD', start, end, step]` shifting all positions `start <= p <= end` by `step`.\n"
            f"* `['Q', start, end]` reporting `[extremum, pos]` where `extremum` is the {ext_word} "
            f"element across `[start, end]` and `pos` breaks ties toward the {tie_word} slot.\n"
            f"Return every `[extremum, pos]` query record sequentially."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "lazy_add_min_witness",
    }


def gen_fenwick_order_stat(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Dynamic frequency Fenwick tree with clamped delta updates + k-th smallest witness."""
    max_val = rng.choice([15, 25, 40, 60] if split == "train" else [20, 32, 50])
    fn_name = f"fenwick_kth_bag_{idx}" if split == "train" else f"rank_multiset_eval_{idx}"

    def oracle_py(ops: list[list[Any]]) -> list[int]:
        freq = [0] * (max_val + 1)
        out: list[int] = []
        for op in ops:
            tag = op[0]
            if tag == "UPD":
                v, d = op[1], op[2]
                freq[v] = max(0, freq[v] + d)
            elif tag == "KTH":
                k = op[1]
                if k <= 0:
                    out.append(-1)
                    continue
                acc = 0
                ans = -1
                for v in range(max_val + 1):
                    acc += freq[v]
                    if acc >= k:
                        ans = v
                        break
                out.append(ans)
            elif tag == "CNT":
                l_v, r_v = op[1], op[2]
                out.append(sum(freq[l_v : r_v + 1]))
        return out

    tests = []
    for t in range(24):
        q_cnt = [3, 5, 8, 12, 16, 20, 24, 28, 32, 36, 42, 48][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            r = rng.random()
            if r < 0.50:
                ops.append(["UPD", rng.randint(0, max_val), rng.randint(-4, 6)])
            elif r < 0.78:
                ops.append(["KTH", rng.randint(0, 25)])
            else:
                lv = rng.randint(0, max_val)
                rv = rng.randint(lv, max_val)
                ops.append(["CNT", lv, rv])
        if not any(o[0] != "UPD" for o in ops):
            ops.append(["KTH", 1])
        tests.append({"args": [ops], "expected": oracle_py(ops)})

    oracle_code = f"""def {fn_name}(ops):
    freq = [0] * ({max_val} + 1)
    out = []
    for op in ops:
        tag = op[0]
        if tag == "UPD":
            v, d = op[1], op[2]
            freq[v] = max(0, freq[v] + d)
        elif tag == "KTH":
            k = op[1]
            if k <= 0:
                out.append(-1)
                continue
            acc = 0
            ans = -1
            for v in range({max_val} + 1):
                acc += freq[v]
                if acc >= k:
                    ans = v
                    break
            out.append(ans)
        elif tag == "CNT":
            l_v, r_v = op[1], op[2]
            out.append(sum(freq[l_v : r_v + 1]))
    return out
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(ops)` maintaining a frequency table over integers `0..{max_val}` "
            f"(initially all counts are 0).\n"
            f"Supported commands:\n"
            f"- `['UPD', val, delta]`: adjust count of `val` by `delta`, clamping at 0 if negative.\n"
            f"- `['KTH', k]`: return the 1-indexed `k`-th smallest value in the multiset "
            f"(or `-1` if `k <= 0` or `k` exceeds total count).\n"
            f"- `['CNT', lo, hi]`: return total multiplicity of values in `lo <= v <= hi`.\n"
            f"Return the list of results for `'KTH'` and `'CNT'`."
        )
    else:
        user = (
            f"Write `{fn_name}(ops)` managing an initially empty bounded bag of keys `0..{max_val}`.\n"
            f"Operations arrive as lists:\n"
            f"1. `['UPD', key, diff]` changes multiplicity of `key` to `max(0, count[key] + diff)`.\n"
            f"2. `['KTH', rank]` emits the `rank`-th order statistic (1-based), or `-1` when out of range.\n"
            f"3. `['CNT', a, b]` emits the combined frequency of keys from `a` through `b` inclusive.\n"
            f"Collect and return every emitted query integer."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "fenwick_order_stat",
    }


def gen_lazy_assign_xor(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Range overwrite + range XOR toggle + range sum & range XOR queries."""
    bits = rng.choice([8, 10, 12] if split == "train" else [9, 11, 13])
    mask_lim = (1 << bits) - 1
    fn_name = f"lazy_xor_bank_{idx}" if split == "train" else f"audit_set_xor_{idx}"

    def oracle_py(init: list[int], ops: list[list[Any]]) -> list[int]:
        a = [x & mask_lim for x in init]
        out: list[int] = []
        for op in ops:
            tag, l_i, r_i = op[0], op[1], op[2]
            if tag == "SET":
                v = op[3] & mask_lim
                for i in range(l_i, r_i + 1):
                    a[i] = v
            elif tag == "XOR":
                m = op[3] & mask_lim
                for i in range(l_i, r_i + 1):
                    a[i] ^= m
            elif tag == "SUM":
                out.append(sum(a[l_i : r_i + 1]))
            elif tag == "XSUM":
                acc = 0
                for i in range(l_i, r_i + 1):
                    acc ^= a[i]
                out.append(acc)
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 4, 6, 8, 12, 16, 20, 25, 32, 40, 48][min(t // 2, 11)]
        init = [rng.randint(0, mask_lim * 2) for _ in range(n)]
        q_cnt = [3, 5, 7, 10, 14, 18, 22, 26, 30, 34, 38, 44][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            l_i = rng.randint(0, n - 1)
            r_i = rng.randint(l_i, n - 1)
            tag = rng.choice(["SET", "XOR", "XOR", "SUM", "XSUM"])
            if tag in ("SET", "XOR"):
                ops.append([tag, l_i, r_i, rng.randint(0, mask_lim)])
            else:
                ops.append([tag, l_i, r_i])
        if not any(o[0] in ("SUM", "XSUM") for o in ops):
            ops.append(["SUM", 0, n - 1])
        tests.append({"args": [init, ops], "expected": oracle_py(init, ops)})

    oracle_code = f"""def {fn_name}(init, ops):
    mask = {mask_lim}
    a = [x & mask for x in init]
    out = []
    for op in ops:
        tag, l_i, r_i = op[0], op[1], op[2]
        if tag == "SET":
            v = op[3] & mask
            for i in range(l_i, r_i + 1):
                a[i] = v
        elif tag == "XOR":
            m = op[3] & mask
            for i in range(l_i, r_i + 1):
                a[i] ^= m
        elif tag == "SUM":
            out.append(sum(a[l_i : r_i + 1]))
        elif tag == "XSUM":
            acc = 0
            for i in range(l_i, r_i + 1):
                acc ^= a[i]
            out.append(acc)
    return out
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(init, ops)` over {bits}-bit unsigned cells (mask each initial "
            f"and update value with `& {mask_lim}`).\n"
            f"All spans `[l, r]` are 0-based inclusive:\n"
            f"- `['SET', l, r, v]`: overwrite `a[l..r]` with `v & {mask_lim}`.\n"
            f"- `['XOR', l, r, m]`: toggle every `a[i]` in `l..r` via `a[i] ^= (m & {mask_lim})`.\n"
            f"- `['SUM', l, r]`: record arithmetic sum of `a[l..r]`.\n"
            f"- `['XSUM', l, r]`: record bitwise XOR of `a[l..r]`.\n"
            f"Return all recorded query values in sequence."
        )
    else:
        user = (
            f"Author `{fn_name}(init, ops)` tracking {bits}-bit lanes masked by `{mask_lim}`.\n"
            f"Start from `[x & {mask_lim} for x in init]` and apply closed-interval operations:\n"
            f"* `['SET', lo, hi, val]` assigns `val & {mask_lim}` across `lo..hi`.\n"
            f"* `['XOR', lo, hi, pat]` applies `^= (pat & {mask_lim})` across `lo..hi`.\n"
            f"* `['SUM', lo, hi]` outputs the integer total of `lo..hi`.\n"
            f"* `['XSUM', lo, hi]` outputs the parity-XOR reduction of `lo..hi`.\n"
            f"Return the list of outputs produced by `'SUM'` and `'XSUM'`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "lazy_assign_xor",
    }


def gen_ood_segtree_clamp(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Range chmin / chmax / add + range sum & count-above-threshold witness."""
    fn_name = f"ood_clamp_segtree_{idx}"

    def oracle_py(arr: list[int], ops: list[list[Any]]) -> list[int]:
        a = list(arr)
        out: list[int] = []
        for op in ops:
            tag = op[0]
            if tag == "CHMIN":
                l_i, r_i, cap = op[1], op[2], op[3]
                for i in range(l_i, r_i + 1):
                    if a[i] > cap:
                        a[i] = cap
            elif tag == "CHMAX":
                l_i, r_i, flr = op[1], op[2], op[3]
                for i in range(l_i, r_i + 1):
                    if a[i] < flr:
                        a[i] = flr
            elif tag == "ADD":
                l_i, r_i, d = op[1], op[2], op[3]
                for i in range(l_i, r_i + 1):
                    a[i] += d
            elif tag == "SUM":
                l_i, r_i = op[1], op[2]
                out.append(sum(a[l_i : r_i + 1]))
            elif tag == "GT":
                l_i, r_i, thr = op[1], op[2], op[3]
                out.append(sum(1 for i in range(l_i, r_i + 1) if a[i] > thr))
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 4, 6, 9, 12, 16, 20, 26, 32, 40, 48][min(t // 2, 11)]
        arr = [rng.randint(-40, 40) for _ in range(n)]
        q_cnt = [3, 5, 8, 12, 16, 20, 24, 28, 32, 36, 40, 46][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            l_i = rng.randint(0, n - 1)
            r_i = rng.randint(l_i, n - 1)
            tag = rng.choice(["CHMIN", "CHMAX", "ADD", "SUM", "GT"])
            if tag in ("CHMIN", "CHMAX", "GT"):
                ops.append([tag, l_i, r_i, rng.randint(-30, 30)])
            elif tag == "ADD":
                ops.append([tag, l_i, r_i, rng.randint(-12, 12)])
            else:
                ops.append([tag, l_i, r_i])
        if not any(o[0] in ("SUM", "GT") for o in ops):
            ops.append(["SUM", 0, n - 1])
        tests.append({"args": [arr, ops], "expected": oracle_py(arr, ops)})

    oracle_code = f"""def {fn_name}(arr, ops):
    a = list(arr)
    out = []
    for op in ops:
        tag = op[0]
        if tag == "CHMIN":
            l_i, r_i, cap = op[1], op[2], op[3]
            for i in range(l_i, r_i + 1):
                if a[i] > cap:
                    a[i] = cap
        elif tag == "CHMAX":
            l_i, r_i, flr = op[1], op[2], op[3]
            for i in range(l_i, r_i + 1):
                if a[i] < flr:
                    a[i] = flr
        elif tag == "ADD":
            l_i, r_i, d = op[1], op[2], op[3]
            for i in range(l_i, r_i + 1):
                a[i] += d
        elif tag == "SUM":
            out.append(sum(a[op[1] : op[2] + 1]))
        elif tag == "GT":
            l_i, r_i, thr = op[1], op[2], op[3]
            out.append(sum(1 for i in range(l_i, r_i + 1) if a[i] > thr))
    return out
"""

    user = (
        f"Implement `{fn_name}(arr, ops)` supporting composite Beats-style clamping and additive "
        f"mutations on closed ranges `[l, r]`:\n"
        f"- `['CHMIN', l, r, cap]`: replace `a[i]` with `min(a[i], cap)` for `l <= i <= r`.\n"
        f"- `['CHMAX', l, r, floor]`: replace `a[i]` with `max(a[i], floor)` for `l <= i <= r`.\n"
        f"- `['ADD', l, r, d]`: increment `a[i]` by `d` for `l <= i <= r`.\n"
        f"- `['SUM', l, r]`: record sum of `a[l..r]`.\n"
        f"- `['GT', l, r, thr]`: record how many indices in `l..r` satisfy `a[i] > thr`.\n"
        f"Return the list of query answers."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "ood_segtree_clamp",
    }


def gen_ood_fenwick_2d(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: 2D grid point add/set + submatrix sum + lex-smallest prefix witness."""
    fn_name = f"ood_grid_prefix_{idx}"

    def oracle_py(rows: int, cols: int, ops: list[list[Any]]) -> list[Any]:
        g = [[0] * cols for _ in range(rows)]
        out: list[Any] = []
        for op in ops:
            tag = op[0]
            if tag == "ADD":
                g[op[1]][op[2]] += op[3]
            elif tag == "SET":
                g[op[1]][op[2]] = op[3]
            elif tag == "RECT":
                r1, c1, r2, c2 = op[1], op[2], op[3], op[4]
                s = 0
                for r in range(r1, r2 + 1):
                    s += sum(g[r][c1 : c2 + 1])
                out.append(s)
            elif tag == "WIT":
                thr = op[1]
                ans = [-1, -1]
                # Prefix rectangle (0..r, 0..c) sum >= thr, lex smallest (r, c)
                ps = [[0] * (cols + 1) for _ in range(rows + 1)]
                found = False
                for r in range(rows):
                    for c in range(cols):
                        ps[r + 1][c + 1] = g[r][c] + ps[r][c + 1] + ps[r + 1][c] - ps[r][c]
                        if not found and ps[r + 1][c + 1] >= thr:
                            ans = [r, c]
                            found = True
                out.append(ans)
        return out

    tests = []
    for t in range(24):
        rows = [1, 2, 3, 4, 5, 6, 7, 8][min(t // 3, 7)]
        cols = [1, 2, 3, 4, 5, 6, 7, 8][min((t + 1) // 3, 7)]
        q_cnt = [3, 5, 8, 11, 14, 18, 22, 26][min(t // 3, 7)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            tag = rng.choice(["ADD", "ADD", "SET", "RECT", "WIT"])
            if tag in ("ADD", "SET"):
                ops.append([tag, rng.randint(0, rows - 1), rng.randint(0, cols - 1), rng.randint(-5, 12)])
            elif tag == "RECT":
                r1 = rng.randint(0, rows - 1)
                r2 = rng.randint(r1, rows - 1)
                c1 = rng.randint(0, cols - 1)
                c2 = rng.randint(c1, cols - 1)
                ops.append([tag, r1, c1, r2, c2])
            else:
                ops.append([tag, rng.randint(-2, 30)])
        if not any(o[0] in ("RECT", "WIT") for o in ops):
            ops.append(["RECT", 0, 0, rows - 1, cols - 1])
        tests.append({"args": [rows, cols, ops], "expected": oracle_py(rows, cols, ops)})

    oracle_code = f"""def {fn_name}(rows, cols, ops):
    g = [[0] * cols for _ in range(rows)]
    out = []
    for op in ops:
        tag = op[0]
        if tag == "ADD":
            g[op[1]][op[2]] += op[3]
        elif tag == "SET":
            g[op[1]][op[2]] = op[3]
        elif tag == "RECT":
            r1, c1, r2, c2 = op[1], op[2], op[3], op[4]
            s = 0
            for r in range(r1, r2 + 1):
                s += sum(g[r][c1 : c2 + 1])
            out.append(s)
        elif tag == "WIT":
            thr = op[1]
            ans = [-1, -1]
            ps = [[0] * (cols + 1) for _ in range(rows + 1)]
            found = False
            for r in range(rows):
                for c in range(cols):
                    ps[r + 1][c + 1] = g[r][c] + ps[r][c + 1] + ps[r + 1][c] - ps[r][c]
                    if not found and ps[r + 1][c + 1] >= thr:
                        ans = [r, c]
                        found = True
            out.append(ans)
    return out
"""

    user = (
        f"Build `{fn_name}(rows, cols, ops)` for a zero-initialized `rows x cols` integer matrix.\n"
        f"Handle operations in order:\n"
        f"- `['ADD', r, c, delta]`: add `delta` to cell `(r, c)`.\n"
        f"- `['SET', r, c, val]`: set cell `(r, c)` to `val`.\n"
        f"- `['RECT', r1, c1, r2, c2]`: append the sum of submatrix `r1 <= r <= r2`, `c1 <= c <= c2`.\n"
        f"- `['WIT', thr]`: find the lexicographically smallest `[r, c]` whose top-left prefix "
        f"submatrix `(0..r, 0..c)` has sum `>= thr`; append `[-1, -1]` if none exists.\n"
        f"Return the list of query answers."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "fenwick_segtree_lazy",
        "subfamily": "ood_fenwick_2d",
    }


# =============================================================================
# FAMILY 2: monotonic_deque_window
# =============================================================================


def gen_bounded_diff_subarray(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Longest subarray with max - min <= limit (earliest [l, r]) + count of valid subarrays."""
    strict_lt = (idx % 2 == 1)
    fn_name = f"bounded_window_span_{idx}" if split == "train" else f"eval_spread_subseq_{idx}"

    def oracle_py(nums: list[int], limit: int) -> list[int]:
        if not nums:
            return [0, -1, -1, 0]
        max_q: deque[int] = deque()
        min_q: deque[int] = deque()
        left = 0
        best_len = 0
        best_l = -1
        best_r = -1
        total_valid = 0
        for right, x in enumerate(nums):
            while max_q and nums[max_q[-1]] <= x:
                max_q.pop()
            max_q.append(right)
            while min_q and nums[min_q[-1]] >= x:
                min_q.pop()
            min_q.append(right)
            while left <= right:
                diff = nums[max_q[0]] - nums[min_q[0]]
                bad = (diff >= limit) if strict_lt else (diff > limit)
                if not bad:
                    break
                left += 1
                if max_q[0] < left:
                    max_q.popleft()
                if min_q[0] < left:
                    min_q.popleft()
            if left <= right:
                cur_len = right - left + 1
                total_valid += cur_len
                if cur_len > best_len:
                    best_len = cur_len
                    best_l = left
                    best_r = right
        return [best_len, best_l, best_r, total_valid]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 14, 18, 24, 32, 44][min(t // 2, 11)]
        nums = [rng.randint(-15, 15) for _ in range(n)]
        limit = 0 if t in (2, 3) else rng.randint(1, 18)
        tests.append({"args": [nums, limit], "expected": oracle_py(nums, limit)})

    bad_expr = "diff >= limit" if strict_lt else "diff > limit"
    oracle_code = f"""from collections import deque

def {fn_name}(nums, limit):
    if not nums:
        return [0, -1, -1, 0]
    max_q = deque()
    min_q = deque()
    left = 0
    best_len = 0
    best_l = -1
    best_r = -1
    total_valid = 0
    for right, x in enumerate(nums):
        while max_q and nums[max_q[-1]] <= x:
            max_q.pop()
        max_q.append(right)
        while min_q and nums[min_q[-1]] >= x:
            min_q.pop()
        min_q.append(right)
        while left <= right:
            diff = nums[max_q[0]] - nums[min_q[0]]
            if not ({bad_expr}):
                break
            left += 1
            if max_q[0] < left:
                max_q.popleft()
            if min_q[0] < left:
                min_q.popleft()
        if left <= right:
            cur_len = right - left + 1
            total_valid += cur_len
            if cur_len > best_len:
                best_len = cur_len
                best_l = left
                best_r = right
    return [best_len, best_l, best_r, total_valid]
"""

    rel_str = "< limit" if strict_lt else "<= limit"
    if split == "train":
        user = (
            f"Implement `{fn_name}(nums, limit)` for contiguous subarrays whose spread "
            f"`max(sub) - min(sub) {rel_str}`.\n"
            f"Return `[best_len, best_l, best_r, total_valid]` where:\n"
            f"- `best_len` is the maximum length of any valid non-empty subarray "
            f"(0 if none, with `best_l = best_r = -1`).\n"
            f"- `[best_l, best_r]` is the earliest 0-based inclusive witness achieving `best_len`.\n"
            f"- `total_valid` is the total count of non-empty valid subarrays."
        )
    else:
        user = (
            f"Define `{fn_name}(nums, limit)` analyzing every non-empty contiguous slice satisfying "
            f"`max(slice) - min(slice) {rel_str}`.\n"
            f"Output a four-integer list `[longest, start, end, count]`:\n"
            f"1. `longest`: length of the widest qualifying slice (0 when none qualify).\n"
            f"2. `start, end`: leftmost inclusive endpoints of a slice of length `longest` "
            f"(`-1, -1` if none).\n"
            f"3. `count`: total number of qualifying slices."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "bounded_diff_subarray",
    }


def gen_window_jump_dp(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Sliding-window jump DP with step penalty + lex-smallest optimal path witness."""
    penalty = rng.choice([0, 1, 2, 3] if split == "train" else [0, 2, 4])
    fn_name = f"window_jump_plan_{idx}" if split == "train" else f"eval_hop_corridor_{idx}"

    def oracle_py(vals: list[int], k: int) -> list[Any]:
        n = len(vals)
        if n == 0:
            return [0, []]
        if n == 1:
            return [vals[0], [0]]
        dp = [-10**18] * n
        parent = [-1] * n
        dp[0] = vals[0]
        # dp[i] = vals[i] + max_{max(0, i-k) <= j < i} (dp[j] - penalty * (i - j))
        # Tie-break: lexicographically smallest path -> compare paths or pick smallest predecessor?
        # Wait: let's define tie-break cleanly as smallest predecessor index j at each step!
        for i in range(1, n):
            best_v = -10**18
            best_j = -1
            for j in range(max(0, i - k), i):
                cand = dp[j] - penalty * (i - j) + vals[i]
                if cand > best_v:
                    best_v = cand
                    best_j = j
            dp[i] = best_v
            parent[i] = best_j
        path = []
        cur = n - 1
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return [dp[n - 1], path]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 14, 18, 24, 30, 38][min(t // 2, 11)]
        vals = [rng.randint(-12, 12) for _ in range(n)]
        k = rng.randint(1, max(1, min(6, n)))
        tests.append({"args": [vals, k], "expected": oracle_py(vals, k)})

    oracle_code = f"""def {fn_name}(vals, k):
    n = len(vals)
    if n == 0:
        return [0, []]
    if n == 1:
        return [vals[0], [0]]
    pen = {penalty}
    dp = [-(10**18)] * n
    parent = [-1] * n
    dp[0] = vals[0]
    for i in range(1, n):
        bv = -(10**18)
        bj = -1
        for j in range(max(0, i - k), i):
            cand = dp[j] - pen * (i - j) + vals[i]
            if cand > bv:
                bv = cand
                bj = j
        dp[i] = bv
        parent[i] = bj
    path = []
    cur = n - 1
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return [dp[n - 1], path]
"""

    if split == "train":
        user = (
            f"Write `{fn_name}(vals, k)` for sliding-window jump DP from index `0` to `len(vals)-1`.\n"
            f"From index `j`, you may jump to any `i` with `1 <= i - j <= k`, earning "
            f"`vals[i] - {penalty} * (i - j)`. Initial score at index `0` is `vals[0]`.\n"
            f"If `vals` is empty return `[0, []]`. When multiple predecessors `j` tie for maximum "
            f"`dp[i]`, choose the smallest predecessor index `j`.\n"
            f"Return `[max_score, path]` where `path` is the reconstructed list of visited indices."
        )
    else:
        user = (
            f"Create `{fn_name}(vals, k)` maximizing cumulative reward across a corridor of length `n`.\n"
            f"Begin at slot `0` with `vals[0]` (return `[0, []]` when `vals` is empty). Each move steps "
            f"forward by `1..k` slots from `j` to `i`, adding `vals[i] - {penalty} * (i - j)`.\n"
            f"Break ties for optimal predecessor of each slot `i` in favor of the earliest index `j`.\n"
            f"Output `[best_total, route]` ending at `n - 1`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "window_jump_dp",
    }


def gen_histogram_span_rect(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Largest rectangle under bar heights with minimum-width w_min constraint."""
    fn_name = f"hist_minw_rect_{idx}" if split == "train" else f"eval_bar_window_{idx}"

    def oracle_py(heights: list[int], w_min: int) -> list[int]:
        n = len(heights)
        if n == 0 or w_min > n:
            return [0, -1, -1]
        # Monotonic stack finds for each bar i its maximal span [L[i], R[i]] where heights >= heights[i].
        left_b = [0] * n
        right_b = [n - 1] * n
        st: list[int] = []
        for i in range(n):
            while st and heights[st[-1]] >= heights[i]:
                st.pop()
            left_b[i] = st[-1] + 1 if st else 0
            st.append(i)
        st.clear()
        for i in range(n - 1, -1, -1):
            while st and heights[st[-1]] >= heights[i]:
                st.pop()
            right_b[i] = st[-1] - 1 if st else n - 1
            st.append(i)

        best_area = -1
        best_l = -1
        best_r = -1
        for i in range(n):
            l_i, r_i = left_b[i], right_b[i]
            width = r_i - l_i + 1
            if width >= w_min:
                area = heights[i] * width
                if area > best_area or (
                    area == best_area and (l_i < best_l or (l_i == best_l and r_i < best_r))
                ):
                    best_area = area
                    best_l = l_i
                    best_r = r_i
        if best_area < 0:
            return [0, -1, -1]
        return [best_area, best_l, best_r]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 14, 18, 24, 32, 42][min(t // 2, 11)]
        heights = [rng.randint(0, 15) for _ in range(n)]
        w_min = 1 if n == 0 else rng.randint(1, max(1, min(n + 1, 6)))
        tests.append({"args": [heights, w_min], "expected": oracle_py(heights, w_min)})

    oracle_code = f"""def {fn_name}(heights, w_min):
    n = len(heights)
    if n == 0 or w_min > n:
        return [0, -1, -1]
    left_b = [0] * n
    right_b = [n - 1] * n
    st = []
    for i in range(n):
        while st and heights[st[-1]] >= heights[i]:
            st.pop()
        left_b[i] = st[-1] + 1 if st else 0
        st.append(i)
    st.clear()
    for i in range(n - 1, -1, -1):
        while st and heights[st[-1]] >= heights[i]:
            st.pop()
        right_b[i] = st[-1] - 1 if st else n - 1
        st.append(i)
    best_area = -1
    best_l = -1
    best_r = -1
    for i in range(n):
        l_i, r_i = left_b[i], right_b[i]
        width = r_i - l_i + 1
        if width >= w_min:
            area = heights[i] * width
            if area > best_area or (
                area == best_area and (l_i < best_l or (l_i == best_l and r_i < best_r))
            ):
                best_area = area
                best_l = l_i
                best_r = r_i
    if best_area < 0:
        return [0, -1, -1]
    return [best_area, best_l, best_r]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(heights, w_min)` over non-negative bar heights.\n"
            f"For each bar `i`, let `[L, R]` be its maximal inclusive span where every bar has "
            f"height `>= heights[i]`. Among all such maximal spans with width `R - L + 1 >= w_min`, "
            f"maximize `area = heights[i] * (R - L + 1)`.\n"
            f"Break ties by smallest `L`, then smallest `R`. Return `[area, L, R]`, or `[0, -1, -1]` "
            f"if no qualifying maximal span exists."
        )
    else:
        user = (
            f"Write `{fn_name}(heights, w_min)` examining maximal full-height spans of a histogram.\n"
            f"Each bar `i` induces its widest inclusive interval `[lo, hi]` whose entries are all at "
            f"least `heights[i]`. Filter to intervals of length `>= w_min` and pick maximum "
            f"`heights[i] * (hi - lo + 1)`, preferring smaller `lo` then smaller `hi` on ties.\n"
            f"Return `[best_area, lo, hi]` (or `[0, -1, -1]` when none qualify)."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "histogram_span_rect",
    }


def gen_shortest_subarray_ge_k(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Shortest non-empty subarray with sum >= K (allowing negative numbers, earliest l on tie)."""
    fn_name = f"shortest_sum_witness_{idx}" if split == "train" else f"eval_min_prefix_span_{idx}"

    def oracle_py(nums: list[int], target: int) -> list[int]:
        n = len(nums)
        ps = [0] * (n + 1)
        for i, x in enumerate(nums):
            ps[i + 1] = ps[i] + x
        dq: deque[int] = deque()
        best_len = n + 1
        best_l = -1
        best_r = -1
        for r in range(n + 1):
            while dq and ps[r] - ps[dq[0]] >= target:
                l_i = dq.popleft()
                cur_len = r - l_i
                if cur_len < best_len or (cur_len == best_len and l_i < best_l):
                    best_len = cur_len
                    best_l = l_i
                    best_r = r - 1
            while dq and ps[r] <= ps[dq[-1]]:
                dq.pop()
            dq.append(r)
        if best_len > n:
            return [-1, -1, -1]
        return [best_len, best_l, best_r]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 14, 18, 24, 32, 44][min(t // 2, 11)]
        nums = [rng.randint(-12, 14) for _ in range(n)]
        target = rng.randint(1, 28) if t % 3 != 0 else rng.randint(-5, 10)
        tests.append({"args": [nums, target], "expected": oracle_py(nums, target)})

    oracle_code = f"""from collections import deque

def {fn_name}(nums, target):
    n = len(nums)
    ps = [0] * (n + 1)
    for i, x in enumerate(nums):
        ps[i + 1] = ps[i] + x
    dq = deque()
    best_len = n + 1
    best_l = -1
    best_r = -1
    for r in range(n + 1):
        while dq and ps[r] - ps[dq[0]] >= target:
            l_i = dq.popleft()
            cur_len = r - l_i
            if cur_len < best_len or (cur_len == best_len and l_i < best_l):
                best_len = cur_len
                best_l = l_i
                best_r = r - 1
        while dq and ps[r] <= ps[dq[-1]]:
            dq.pop()
        dq.append(r)
    if best_len > n:
        return [-1, -1, -1]
    return [best_len, best_l, best_r]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(nums, target)` where `nums` may contain negative, zero, and "
            f"positive integers.\n"
            f"Find the shortest non-empty contiguous subarray `nums[l..r]` whose sum is `>= target`.\n"
            f"If multiple subarrays tie for minimum length, return the one with smallest `l`.\n"
            f"Return `[length, l, r]` (0-based inclusive), or `[-1, -1, -1]` if none exists."
        )
    else:
        user = (
            f"Author `{fn_name}(nums, target)` over signed integer sequences.\n"
            f"Locate a non-empty inclusive slice `[lo, hi]` of minimum width satisfying "
            f"`sum(nums[lo : hi + 1]) >= target`, choosing the leftmost `lo` when lengths tie.\n"
            f"Emit `[width, lo, hi]`, or `[-1, -1, -1]` when no slice reaches `target`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "shortest_subarray_ge_k",
    }


def gen_ood_circular_window(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Circular array max-sum subarray with length in [l_min, l_max]."""
    fn_name = f"ood_ring_window_{idx}"

    def oracle_py(nums: list[int], l_min: int, l_max: int) -> list[int]:
        n = len(nums)
        if n == 0 or l_min > n:
            return [0, -1, 0]
        eff_max = min(l_max, n)
        ext = nums + nums
        ps = [0] * (2 * n + 1)
        for i, x in enumerate(ext):
            ps[i + 1] = ps[i] + x
        best_sum = -(10**18)
        best_s = -1
        best_len = 0
        for s in range(n):
            for length in range(l_min, eff_max + 1):
                cur = ps[s + length] - ps[s]
                if cur > best_sum:
                    best_sum = cur
                    best_s = s
                    best_len = length
        return [best_sum, best_s, best_len]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 14, 18, 22, 28, 36][min(t // 2, 11)]
        nums = [rng.randint(-15, 15) for _ in range(n)]
        l_min = 1 if n == 0 else rng.randint(1, max(1, min(n, 4)))
        l_max = l_min + rng.randint(0, max(0, min(n, 6)))
        tests.append({"args": [nums, l_min, l_max], "expected": oracle_py(nums, l_min, l_max)})

    oracle_code = f"""def {fn_name}(nums, l_min, l_max):
    n = len(nums)
    if n == 0 or l_min > n:
        return [0, -1, 0]
    eff_max = min(l_max, n)
    ext = nums + nums
    ps = [0] * (2 * n + 1)
    for i, x in enumerate(ext):
        ps[i + 1] = ps[i] + x
    best_sum = -(10**18)
    best_s = -1
    best_len = 0
    for s in range(n):
        for length in range(l_min, eff_max + 1):
            cur = ps[s + length] - ps[s]
            if cur > best_sum:
                best_sum = cur
                best_s = s
                best_len = length
    return [best_sum, best_s, best_len]
"""

    user = (
        f"Build `{fn_name}(nums, l_min, l_max)` for a circular ring of signed integers.\n"
        f"Consider every cyclic contiguous arc starting at `s` (`0 <= s < n`) with length `L` in "
        f"`l_min <= L <= min(l_max, n)`.\n"
        f"Maximize the arc sum; break ties by smallest `s`, then smallest `L`.\n"
        f"Return `[best_sum, s, L]`, or `[0, -1, 0]` if `nums` is empty or `l_min > n`."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "ood_circular_window",
    }


def gen_ood_min_times_sum(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Subarray maximizing min(sub) * sum(sub) with max length cap W."""
    fn_name = f"ood_min_sum_prod_{idx}"

    def oracle_py(nums: list[int], max_w: int) -> list[int]:
        n = len(nums)
        if n == 0 or max_w <= 0:
            return [0, -1, -1]
        best_val = -1
        best_l = -1
        best_r = -1
        for l_i in range(n):
            cur_min = nums[l_i]
            cur_sum = 0
            limit = min(n, l_i + max_w)
            for r_i in range(l_i, limit):
                v = nums[r_i]
                if v < cur_min:
                    cur_min = v
                cur_sum += v
                score = cur_min * cur_sum
                if score > best_val:
                    best_val = score
                    best_l = l_i
                    best_r = r_i
        return [best_val, best_l, best_r]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 4, 6, 9, 12, 16, 20, 25, 30, 36][min(t // 2, 11)]
        nums = [rng.randint(0, 18) for _ in range(n)]
        max_w = rng.randint(1, max(1, min(n, 8)))
        tests.append({"args": [nums, max_w], "expected": oracle_py(nums, max_w)})

    oracle_code = f"""def {fn_name}(nums, max_w):
    n = len(nums)
    if n == 0 or max_w <= 0:
        return [0, -1, -1]
    best_val = -1
    best_l = -1
    best_r = -1
    for l_i in range(n):
        cur_min = nums[l_i]
        cur_sum = 0
        limit = min(n, l_i + max_w)
        for r_i in range(l_i, limit):
            v = nums[r_i]
            if v < cur_min:
                cur_min = v
            cur_sum += v
            score = cur_min * cur_sum
            if score > best_val:
                best_val = score
                best_l = l_i
                best_r = r_i
    return [best_val, best_l, best_r]
"""

    user = (
        f"Author `{fn_name}(nums, max_w)` over non-negative integer arrays.\n"
        f"Evaluate every non-empty contiguous window `[lo, hi]` with width `hi - lo + 1 <= max_w`, "
        f"maximizing the product `min(nums[lo : hi + 1]) * sum(nums[lo : hi + 1])`.\n"
        f"Resolve equal scores toward the leftmost start `lo`, then shortest end `hi`. "
        f"Output `[best_product, lo, hi]`, falling back to `[0, -1, -1]` when `nums` is empty "
        f"or `max_w <= 0`."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "monotonic_deque_window",
        "subfamily": "ood_min_times_sum",
    }


# =============================================================================
# FAMILY 3: dsu_rollback_invariant
# =============================================================================


def gen_dsu_checkpoint_rollback(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """DSU with UNION, SNAPSHOT, ROLLBACK, COMP, SAME, MAXSIZE."""
    fn_name = f"dsu_undo_log_{idx}" if split == "train" else f"eval_partition_rewind_{idx}"

    def oracle_py(n: int, ops: list[list[Any]]) -> list[int]:
        parent = list(range(n))
        size = [1] * n
        comps = n
        history: list[tuple[int, int, int, int]] = []
        snaps: list[int] = []
        max_sz_hist = [1 if n > 0 else 0]

        def find(x: int) -> int:
            while parent[x] != x:
                x = parent[x]
            return x

        out: list[int] = []
        for op in ops:
            tag = op[0]
            if tag == "SNAP":
                snaps.append(len(history))
            elif tag == "ROLLBACK":
                target = snaps.pop() if snaps else 0
                while len(history) > target:
                    u, v, old_sz_u, old_comps = history.pop()
                    parent[v] = v
                    size[u] = old_sz_u
                    comps = old_comps
                    max_sz_hist.pop()
            elif tag == "UNION":
                u, v = find(op[1]), find(op[2])
                if u != v:
                    if size[u] < size[v]:
                        u, v = v, u
                    history.append((u, v, size[u], comps))
                    parent[v] = u
                    size[u] += size[v]
                    comps -= 1
                    max_sz_hist.append(max(max_sz_hist[-1], size[u]))
            elif tag == "COMP":
                out.append(comps)
            elif tag == "SAME":
                out.append(1 if find(op[1]) == find(op[2]) else 0)
            elif tag == "MAXSZ":
                out.append(max_sz_hist[-1])
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 4, 6, 8, 10, 14, 18, 22, 28, 36][min(t // 2, 11)]
        q_cnt = [4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 42, 48][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            tag = rng.choice(["UNION", "UNION", "SNAP", "ROLLBACK", "COMP", "SAME", "MAXSZ"])
            if tag in ("UNION", "SAME"):
                ops.append([tag, rng.randint(0, n - 1), rng.randint(0, n - 1)])
            else:
                ops.append([tag])
        if not any(o[0] in ("COMP", "SAME", "MAXSZ") for o in ops):
            ops.append(["COMP"])
        tests.append({"args": [n, ops], "expected": oracle_py(n, ops)})

    oracle_code = f"""def {fn_name}(n, ops):
    parent = list(range(n))
    size = [1] * n
    comps = n
    history = []
    snaps = []
    max_sz = [1 if n > 0 else 0]

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    out = []
    for op in ops:
        tag = op[0]
        if tag == "SNAP":
            snaps.append(len(history))
        elif tag == "ROLLBACK":
            target = snaps.pop() if snaps else 0
            while len(history) > target:
                u, v, old_sz_u, old_comps = history.pop()
                parent[v] = v
                size[u] = old_sz_u
                comps = old_comps
                max_sz.pop()
        elif tag == "UNION":
            u, v = find(op[1]), find(op[2])
            if u != v:
                if size[u] < size[v]:
                    u, v = v, u
                history.append((u, v, size[u], comps))
                parent[v] = u
                size[u] += size[v]
                comps -= 1
                max_sz.append(max(max_sz[-1], size[u]))
        elif tag == "COMP":
            out.append(comps)
        elif tag == "SAME":
            out.append(1 if find(op[1]) == find(op[2]) else 0)
        elif tag == "MAXSZ":
            out.append(max_sz[-1])
    return out
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(n, ops)` for a rollback-capable Disjoint-Set Union over nodes "
            f"`0..n-1`.\n"
            f"Commands in `ops`:\n"
            f"- `['UNION', u, v]`: merge components of `u` and `v`.\n"
            f"- `['SNAP']`: push a checkpoint onto the snapshot stack.\n"
            f"- `['ROLLBACK']`: pop the top checkpoint and revert all unions since it "
            f"(if the stack is empty, revert all unions back to initial singleton state).\n"
            f"- `['COMP']`: record current component count.\n"
            f"- `['SAME', u, v]`: record `1` if `u` and `v` share a component, else `0`.\n"
            f"- `['MAXSZ']`: record the size of the largest component (`0` if `n == 0`).\n"
            f"Return all recorded query integers."
        )
    else:
        user = (
            f"Write `{fn_name}(n, ops)` managing a reversible partition of vertices `0..n-1`.\n"
            f"Apply each instruction sequentially:\n"
            f"1. `['UNION', a, b]` connects the sets containing `a` and `b`.\n"
            f"2. `['SNAP']` saves the current state onto a LIFO checkpoint stack.\n"
            f"3. `['ROLLBACK']` restores the latest saved state (or resets to all singletons when "
            f"no checkpoints remain).\n"
            f"4. `['COMP']` emits the number of disjoint components.\n"
            f"5. `['SAME', a, b]` emits `1` if `a` and `b` are connected, otherwise `0`.\n"
            f"6. `['MAXSZ']` emits the maximum component cardinality.\n"
            f"Return the list of emitted integers."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "dsu_checkpoint_rollback",
    }


def gen_dsu_bipartite_parity(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Parity-tracking DSU rejecting odd-cycle conflicts without corrupting state."""
    fn_name = f"bipartite_guard_dsu_{idx}" if split == "train" else f"eval_parity_constraints_{idx}"

    def oracle_py(n: int, ops: list[list[Any]]) -> list[int]:
        parent = list(range(n))
        parity = [0] * n  # xor with parent
        size = [1] * n

        def find(x: int) -> tuple[int, int]:
            p = 0
            while parent[x] != x:
                p ^= parity[x]
                x = parent[x]
            return x, p

        out: list[int] = []
        for op in ops:
            tag, u, v = op[0], op[1], op[2]
            ru, pu = find(u)
            rv, pv = find(v)
            if tag in ("SAME", "DIFF"):
                want = 0 if tag == "SAME" else 1
                if ru == rv:
                    out.append(1 if (pu ^ pv) == want else 0)
                else:
                    if size[ru] < size[rv]:
                        ru, rv = rv, ru
                        pu, pv = pv, pu
                    parent[rv] = ru
                    parity[rv] = pu ^ pv ^ want
                    size[ru] += size[rv]
                    out.append(1)
            elif tag == "REL":
                if ru != rv:
                    out.append(-1)
                else:
                    out.append(pu ^ pv)
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 4, 6, 8, 10, 14, 18, 24, 30, 38][min(t // 2, 11)]
        q_cnt = [4, 6, 9, 12, 16, 20, 24, 28, 32, 36, 42, 48][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            tag = rng.choice(["SAME", "DIFF", "DIFF", "REL"])
            ops.append([tag, rng.randint(0, n - 1), rng.randint(0, n - 1)])
        tests.append({"args": [n, ops], "expected": oracle_py(n, ops)})

    oracle_code = f"""def {fn_name}(n, ops):
    parent = list(range(n))
    parity = [0] * n
    size = [1] * n

    def find(x):
        p = 0
        while parent[x] != x:
            p ^= parity[x]
            x = parent[x]
        return x, p

    out = []
    for op in ops:
        tag, u, v = op[0], op[1], op[2]
        ru, pu = find(u)
        rv, pv = find(v)
        if tag in ("SAME", "DIFF"):
            want = 0 if tag == "SAME" else 1
            if ru == rv:
                out.append(1 if (pu ^ pv) == want else 0)
            else:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                    pu, pv = pv, pu
                parent[rv] = ru
                parity[rv] = pu ^ pv ^ want
                size[ru] += size[rv]
                out.append(1)
        elif tag == "REL":
            out.append(-1 if ru != rv else (pu ^ pv))
    return out
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(n, ops)` maintaining 2-coloring parity constraints on nodes `0..n-1`.\n"
            f"Commands:\n"
            f"- `['SAME', u, v]`: assert `color[u] == color[v]`; if consistent, accept and emit `1`, "
            f"else ignore and emit `0`.\n"
            f"- `['DIFF', u, v]`: assert `color[u] != color[v]`; if consistent, accept and emit `1`, "
            f"else ignore and emit `0`.\n"
            f"- `['REL', u, v]`: emit `0` if guaranteed same color, `1` if guaranteed opposite color, "
            f"or `-1` if unconstrained.\n"
            f"Return the list of emitted integers."
        )
    else:
        user = (
            f"Define `{fn_name}(n, ops)` tracking boolean parity relations across vertices `0..n-1`.\n"
            f"Process `ops`:\n"
            f"* `['SAME', a, b]` enforces equal parity; record `1` if compatible (applying it), "
            f"else discard and record `0`.\n"
            f"* `['DIFF', a, b]` enforces opposite parity; record `1` if compatible (applying it), "
            f"else discard and record `0`.\n"
            f"* `['REL', a, b]` reports `0` (forced equal), `1` (forced opposite), or `-1` (independent).\n"
            f"Return all recorded values."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "dsu_bipartite_parity",
    }


def gen_dsu_weighted_potential(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Weighted potential DSU maintaining pot[v] - pot[u] = w (mod M or integer)."""
    use_mod = (idx % 2 == 0)
    mod = rng.choice([7, 11, 13, 17] if split == "train" else [5, 19, 23]) if use_mod else 0
    fn_name = f"potential_dsu_net_{idx}" if split == "train" else f"eval_offset_graph_{idx}"

    def oracle_py(n: int, ops: list[list[Any]]) -> list[Any]:
        parent = list(range(n))
        # Potential offset relative to parent node.
        diff = [0] * n
        size = [1] * n

        def find(x: int) -> tuple[int, int]:
            acc = 0
            while parent[x] != x:
                acc += diff[x]
                x = parent[x]
            return x, (acc % mod if mod else acc)

        out: list[Any] = []
        for op in ops:
            tag = op[0]
            if tag == "ADD":
                u, v, w = op[1], op[2], op[3]
                if mod:
                    w %= mod
                ru, du = find(u)
                rv, dv = find(v)
                if ru == rv:
                    cur = (dv - du) % mod if mod else (dv - du)
                    out.append(1 if cur == w else 0)
                else:
                    if size[ru] < size[rv]:
                        # attach ru under rv: pot[ru] - pot[rv] = dv - du - w
                        parent[ru] = rv
                        val = dv - du - w
                        diff[ru] = val % mod if mod else val
                        size[rv] += size[ru]
                    else:
                        # attach rv under ru: pot[rv] - pot[ru] = du + w - dv
                        parent[rv] = ru
                        val = du + w - dv
                        diff[rv] = val % mod if mod else val
                        size[ru] += size[rv]
                    out.append(1)
            elif tag == "Q":
                u, v = op[1], op[2]
                ru, du = find(u)
                rv, dv = find(v)
                if ru != rv:
                    out.append(None)
                else:
                    val = dv - du
                    out.append(val % mod if mod else val)
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 4, 6, 8, 10, 14, 18, 22, 28, 34][min(t // 2, 11)]
        q_cnt = [4, 6, 9, 12, 16, 20, 24, 28, 32, 36, 40, 46][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            if rng.random() < 0.6:
                ops.append(["ADD", rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(-15, 15)])
            else:
                ops.append(["Q", rng.randint(0, n - 1), rng.randint(0, n - 1)])
        if not any(o[0] == "Q" for o in ops):
            ops.append(["Q", 0, n - 1])
        tests.append({"args": [n, ops], "expected": oracle_py(n, ops)})

    oracle_code = f"""def {fn_name}(n, ops):
    mod = {mod}
    parent = list(range(n))
    diff = [0] * n
    size = [1] * n

    def find(x):
        acc = 0
        while parent[x] != x:
            acc += diff[x]
            x = parent[x]
        return x, (acc % mod if mod else acc)

    out = []
    for op in ops:
        tag = op[0]
        if tag == "ADD":
            u, v, w = op[1], op[2], op[3]
            if mod:
                w %= mod
            ru, du = find(u)
            rv, dv = find(v)
            if ru == rv:
                cur = (dv - du) % mod if mod else (dv - du)
                out.append(1 if cur == w else 0)
            else:
                if size[ru] < size[rv]:
                    parent[ru] = rv
                    val = dv - du - w
                    diff[ru] = val % mod if mod else val
                    size[rv] += size[ru]
                else:
                    parent[rv] = ru
                    val = du + w - dv
                    diff[rv] = val % mod if mod else val
                    size[ru] += size[rv]
                out.append(1)
        elif tag == "Q":
            u, v = op[1], op[2]
            ru, du = find(u)
            rv, dv = find(v)
            if ru != rv:
                out.append(None)
            else:
                val = dv - du
                out.append(val % mod if mod else val)
    return out
"""

    arith = f"modulo {mod} (Python non-negative `% {mod}`)" if use_mod else "over exact integers"
    if split == "train":
        user = (
            f"Implement `{fn_name}(n, ops)` maintaining difference constraints `pot[v] - pot[u] = w` "
            f"{arith} on nodes `0..n-1`.\n"
            f"Commands:\n"
            f"- `['ADD', u, v, w]`: if consistent with existing equations, accept and emit `1`; "
            f"otherwise ignore and emit `0`.\n"
            f"- `['Q', u, v]`: emit `pot[v] - pot[u]` ({arith}) if determined, else `None`.\n"
            f"Return the list of results."
        )
    else:
        user = (
            f"Write `{fn_name}(n, ops)` for a weighted potential union-find on vertices `0..n-1` "
            f"working {arith}.\n"
            f"* `['ADD', src, dst, delta]` proposes `pot[dst] - pot[src] == delta`; record `1` if "
            f"satisfiable (committing it), else reject and record `0`.\n"
            f"* `['Q', src, dst]` reports the implied difference `pot[dst] - pot[src]`, or `None` "
            f"when disconnected.\n"
            f"Output every recorded item."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "dsu_weighted_potential",
    }


def gen_dsu_dynamic_lifetimes(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Offline dynamic connectivity with edge lifetimes [t_start, t_end] and point queries."""
    fn_name = f"dynamic_conn_times_{idx}" if split == "train" else f"eval_temporal_edges_{idx}"

    def oracle_py(n: int, edges: list[list[int]], queries: list[list[int]]) -> list[list[int]]:
        out: list[list[int]] = []
        for t, u, v in queries:
            parent = list(range(n))
            comps = n

            def find(x: int, p: list[int] = parent) -> int:
                while p[x] != x:
                    p[x] = p[p[x]]
                    x = p[x]
                return x

            for a, b, s, e in edges:
                if s <= t <= e:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra
                        comps -= 1
            out.append([1 if find(u) == find(v) else 0, comps])
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 5, 7, 9, 12, 15, 18, 22, 26, 30][min(t // 2, 11)]
        e_cnt = [0, 1, 3, 6, 10, 14, 18, 22, 26, 30, 36, 42][min(t // 2, 11)]
        q_cnt = [2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24][min(t // 2, 11)]
        max_t = 12
        edges = []
        for _ in range(e_cnt):
            s = rng.randint(0, max_t)
            e = rng.randint(s, max_t)
            edges.append([rng.randint(0, n - 1), rng.randint(0, n - 1), s, e])
        queries = [
            [rng.randint(0, max_t), rng.randint(0, n - 1), rng.randint(0, n - 1)]
            for _ in range(q_cnt)
        ]
        tests.append({"args": [n, edges, queries], "expected": oracle_py(n, edges, queries)})

    oracle_code = f"""def {fn_name}(n, edges, queries):
    out = []
    for t, u, v in queries:
        parent = list(range(n))
        comps = n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b, s, e in edges:
            if s <= t <= e:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
                    comps -= 1
        out.append([1 if find(u) == find(v) else 0, comps])
    return out
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(n, edges, queries)` for temporal undirected graphs on `0..n-1`.\n"
            f"Each edge `[a, b, t_start, t_end]` is active at integer time `t` iff "
            f"`t_start <= t <= t_end`.\n"
            f"For each query `[t, u, v]`, emit `[connected, comp_count]` where `connected` is `1` if "
            f"`u` and `v` are reachable at time `t` (else `0`), and `comp_count` is the total number "
            f"of connected components at time `t`.\n"
            f"Return the list of `[connected, comp_count]` answers."
        )
    else:
        user = (
            f"Define `{fn_name}(n, edges, queries)` evaluating connectivity snapshots on `n` vertices.\n"
            f"An undirected link `[x, y, lo, hi]` exists at timestamp `t` precisely when `lo <= t <= hi`.\n"
            f"Each query `[t, p, q]` asks for `[same_comp, num_comps]` at time `t` "
            f"(`same_comp` in `{{0, 1}}`).\n"
            f"Return all snapshot pairs in query order."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "dsu_dynamic_lifetimes",
    }


def gen_ood_dsu_rollback_bipartite(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Combined rollback + bipartite parity DSU."""
    fn_name = f"ood_undo_bipartite_{idx}"

    def oracle_py(n: int, ops: list[list[Any]]) -> list[int]:
        parent = list(range(n))
        parity = [0] * n
        size = [1] * n
        is_bip = [1] * n
        hist: list[tuple[str, Any]] = []
        snaps: list[int] = []

        def find(x: int) -> tuple[int, int]:
            p = 0
            while parent[x] != x:
                p ^= parity[x]
                x = parent[x]
            return x, p

        out: list[int] = []
        for op in ops:
            tag = op[0]
            if tag == "SNAP":
                snaps.append(len(hist))
            elif tag == "ROLLBACK":
                target = snaps.pop() if snaps else 0
                while len(hist) > target:
                    kind, data = hist.pop()
                    if kind == "MERGE":
                        ru, rv, old_sz, old_bip = data
                        parent[rv] = rv
                        parity[rv] = 0
                        size[ru] = old_sz
                        is_bip[ru] = old_bip
                    else:
                        ru, old_bip = data
                        is_bip[ru] = old_bip
            elif tag == "EDGE":
                u, v = op[1], op[2]
                ru, pu = find(u)
                rv, pv = find(v)
                if ru == rv:
                    if (pu ^ pv) == 0 and is_bip[ru] == 1:
                        hist.append(("ODD", (ru, is_bip[ru])))
                        is_bip[ru] = 0
                else:
                    if size[ru] < size[rv]:
                        ru, rv = rv, ru
                        pu, pv = pv, pu
                    hist.append(("MERGE", (ru, rv, size[ru], is_bip[ru])))
                    parent[rv] = ru
                    parity[rv] = pu ^ pv ^ 1
                    size[ru] += size[rv]
                    is_bip[ru] = is_bip[ru] & is_bip[rv]
            elif tag == "BIP":
                ru, _ = find(op[1])
                out.append(is_bip[ru])
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 4, 6, 8, 10, 14, 18, 22, 28, 34][min(t // 2, 11)]
        q_cnt = [4, 6, 9, 12, 16, 20, 24, 28, 32, 36, 40, 46][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            tag = rng.choice(["EDGE", "EDGE", "SNAP", "ROLLBACK", "BIP"])
            if tag == "EDGE":
                ops.append([tag, rng.randint(0, n - 1), rng.randint(0, n - 1)])
            elif tag == "BIP":
                ops.append([tag, rng.randint(0, n - 1)])
            else:
                ops.append([tag])
        if not any(o[0] == "BIP" for o in ops):
            ops.append(["BIP", 0])
        tests.append({"args": [n, ops], "expected": oracle_py(n, ops)})

    oracle_code = f"""def {fn_name}(n, ops):
    parent = list(range(n))
    parity = [0] * n
    size = [1] * n
    is_bip = [1] * n
    hist = []
    snaps = []

    def find(x):
        p = 0
        while parent[x] != x:
            p ^= parity[x]
            x = parent[x]
        return x, p

    out = []
    for op in ops:
        tag = op[0]
        if tag == "SNAP":
            snaps.append(len(hist))
        elif tag == "ROLLBACK":
            target = snaps.pop() if snaps else 0
            while len(hist) > target:
                kind, data = hist.pop()
                if kind == "MERGE":
                    ru, rv, old_sz, old_bip = data
                    parent[rv] = rv
                    parity[rv] = 0
                    size[ru] = old_sz
                    is_bip[ru] = old_bip
                else:
                    ru, old_bip = data
                    is_bip[ru] = old_bip
        elif tag == "EDGE":
            u, v = op[1], op[2]
            ru, pu = find(u)
            rv, pv = find(v)
            if ru == rv:
                if (pu ^ pv) == 0 and is_bip[ru] == 1:
                    hist.append(("ODD", (ru, is_bip[ru])))
                    is_bip[ru] = 0
            else:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                    pu, pv = pv, pu
                hist.append(("MERGE", (ru, rv, size[ru], is_bip[ru])))
                parent[rv] = ru
                parity[rv] = pu ^ pv ^ 1
                size[ru] += size[rv]
                is_bip[ru] = is_bip[ru] & is_bip[rv]
        elif tag == "BIP":
            ru, _ = find(op[1])
            out.append(is_bip[ru])
    return out
"""

    user = (
        f"Implement `{fn_name}(n, ops)` combining undirected edge additions, rollback checkpoints, "
        f"and per-component bipartiteness tracking on `0..n-1`.\n"
        f"- `['EDGE', u, v]`: add undirected edge `(u, v)` (an odd cycle marks the component non-bipartite).\n"
        f"- `['SNAP']`: push a checkpoint.\n"
        f"- `['ROLLBACK']`: undo all edges back to the latest checkpoint (or empty graph if stack empty).\n"
        f"- `['BIP', u]`: emit `1` if `u`'s current component is bipartite, else `0`.\n"
        f"Return the list of `'BIP'` query results."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "ood_dsu_rollback_bipartite",
    }


def gen_ood_dsu_mod_rollback(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Mod-K potential DSU with checkpoint/rollback and conflict rejection."""
    mod = rng.choice([3, 4, 5])
    fn_name = f"ood_mod_undo_dsu_{idx}"

    def oracle_py(n: int, ops: list[list[Any]]) -> list[Any]:
        parent = list(range(n))
        diff = [0] * n
        size = [1] * n
        hist: list[tuple[int, int, int]] = []
        snaps: list[int] = []

        def find(x: int) -> tuple[int, int]:
            acc = 0
            while parent[x] != x:
                acc += diff[x]
                x = parent[x]
            return x, acc % mod

        out: list[Any] = []
        for op in ops:
            tag = op[0]
            if tag == "SNAP":
                snaps.append(len(hist))
            elif tag == "ROLLBACK":
                target = snaps.pop() if snaps else 0
                while len(hist) > target:
                    root, child, old_sz = hist.pop()
                    parent[child] = child
                    diff[child] = 0
                    size[root] = old_sz
            elif tag == "ADD":
                u, v, w = op[1], op[2], op[3] % mod
                ru, du = find(u)
                rv, dv = find(v)
                if ru == rv:
                    out.append(1 if (dv - du) % mod == w else 0)
                else:
                    if size[ru] < size[rv]:
                        hist.append((rv, ru, size[rv]))
                        parent[ru] = rv
                        diff[ru] = (dv - du - w) % mod
                        size[rv] += size[ru]
                    else:
                        hist.append((ru, rv, size[ru]))
                        parent[rv] = ru
                        diff[rv] = (du + w - dv) % mod
                        size[ru] += size[rv]
                    out.append(1)
            elif tag == "Q":
                ru, du = find(op[1])
                rv, dv = find(op[2])
                out.append(None if ru != rv else (dv - du) % mod)
        return out

    tests = []
    for t in range(24):
        n = [1, 2, 3, 5, 7, 9, 12, 16, 20, 24, 28, 34][min(t // 2, 11)]
        q_cnt = [4, 6, 9, 12, 16, 20, 24, 28, 32, 36, 40, 46][min(t // 2, 11)]
        ops: list[list[Any]] = []
        for _ in range(q_cnt):
            tag = rng.choice(["ADD", "ADD", "SNAP", "ROLLBACK", "Q"])
            if tag == "ADD":
                ops.append([tag, rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, mod - 1)])
            elif tag == "Q":
                ops.append([tag, rng.randint(0, n - 1), rng.randint(0, n - 1)])
            else:
                ops.append([tag])
        if not any(o[0] in ("ADD", "Q") for o in ops):
            ops.append(["Q", 0, n - 1])
        tests.append({"args": [n, ops], "expected": oracle_py(n, ops)})

    oracle_code = f"""def {fn_name}(n, ops):
    mod = {mod}
    parent = list(range(n))
    diff = [0] * n
    size = [1] * n
    hist = []
    snaps = []

    def find(x):
        acc = 0
        while parent[x] != x:
            acc += diff[x]
            x = parent[x]
        return x, acc % mod

    out = []
    for op in ops:
        tag = op[0]
        if tag == "SNAP":
            snaps.append(len(hist))
        elif tag == "ROLLBACK":
            target = snaps.pop() if snaps else 0
            while len(hist) > target:
                root, child, old_sz = hist.pop()
                parent[child] = child
                diff[child] = 0
                size[root] = old_sz
        elif tag == "ADD":
            u, v, w = op[1], op[2], op[3] % mod
            ru, du = find(u)
            rv, dv = find(v)
            if ru == rv:
                out.append(1 if (dv - du) % mod == w else 0)
            else:
                if size[ru] < size[rv]:
                    hist.append((rv, ru, size[rv]))
                    parent[ru] = rv
                    diff[ru] = (dv - du - w) % mod
                    size[rv] += size[ru]
                else:
                    hist.append((ru, rv, size[ru]))
                    parent[rv] = ru
                    diff[rv] = (du + w - dv) % mod
                    size[ru] += size[rv]
                out.append(1)
        elif tag == "Q":
            ru, du = find(op[1])
            rv, dv = find(op[2])
            out.append(None if ru != rv else (dv - du) % mod)
    return out
"""

    user = (
        f"Build `{fn_name}(n, ops)` tracking modulo-{mod} vertex offsets "
        f"`(phi[b] - phi[a]) % {mod} == delta` with LIFO undo checkpoints over `0..n-1`.\n"
        f"* `['ADD', a, b, delta]`: record `1` and apply when compatible; otherwise discard and record `0`.\n"
        f"* `['SNAP']`: push a restore point.\n"
        f"* `['ROLLBACK']`: unwind accepted equations to the latest restore point (or empty if none).\n"
        f"* `['Q', a, b]`: report `(phi[b] - phi[a]) % {mod}` if linked, else `None`.\n"
        f"Return every recorded output from `'ADD'` and `'Q'`."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "dsu_rollback_invariant",
        "subfamily": "ood_dsu_mod_rollback",
    }


# =============================================================================
# FAMILY 4: topo_interval_sched
# =============================================================================


def gen_weighted_interval_dp(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Weighted non-overlapping intervals with cooldown gap + lex-smallest ID list witness."""
    gap = rng.choice([0, 1, 2, 3] if split == "train" else [0, 2, 4])
    fn_name = f"weighted_gap_sched_{idx}" if split == "train" else f"eval_interval_pack_{idx}"

    def oracle_py(jobs: list[list[int]]) -> list[Any]:
        if not jobs:
            return [0, []]
        # jobs: [id, start, end, weight]; non-overlapping means prev_end + gap <= next_start
        items = sorted(jobs, key=lambda x: (x[2], x[1], x[0]))
        m = len(items)
        ends = [it[2] for it in items]
        best_w = [0] * (m + 1)
        best_ids: list[list[int]] = [[] for _ in range(m + 1)]
        for i in range(1, m + 1):
            jid, s, _e, w = items[i - 1]
            # find largest p <= i-1 with ends[p-1] + gap <= s
            p = 0
            for k in range(i - 1, 0, -1):
                if ends[k - 1] + gap <= s:
                    p = k
                    break
            skip_w, skip_ids = best_w[i - 1], best_ids[i - 1]
            take_w = best_w[p] + w
            take_ids = sorted(best_ids[p] + [jid])
            if take_w > skip_w or (take_w == skip_w and take_ids < skip_ids):
                best_w[i] = take_w
                best_ids[i] = take_ids
            else:
                best_w[i] = skip_w
                best_ids[i] = skip_ids
        return [best_w[m], best_ids[m]]

    tests = []
    for t in range(24):
        m = [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22][min(t // 2, 11)]
        jobs = []
        for jid in range(m):
            s = rng.randint(0, 20)
            e = s + rng.randint(1, 8)
            w = rng.randint(1, 12)
            jobs.append([jid + 1, s, e, w])
        rng.shuffle(jobs)
        tests.append({"args": [jobs], "expected": oracle_py(jobs)})

    oracle_code = f"""def {fn_name}(jobs):
    if not jobs:
        return [0, []]
    gap = {gap}
    items = sorted(jobs, key=lambda x: (x[2], x[1], x[0]))
    m = len(items)
    ends = [it[2] for it in items]
    best_w = [0] * (m + 1)
    best_ids = [[] for _ in range(m + 1)]
    for i in range(1, m + 1):
        jid, s, _e, w = items[i - 1]
        p = 0
        for k in range(i - 1, 0, -1):
            if ends[k - 1] + gap <= s:
                p = k
                break
        skip_w, skip_ids = best_w[i - 1], best_ids[i - 1]
        take_w = best_w[p] + w
        take_ids = sorted(best_ids[p] + [jid])
        if take_w > skip_w or (take_w == skip_w and take_ids < skip_ids):
            best_w[i] = take_w
            best_ids[i] = take_ids
        else:
            best_w[i] = skip_w
            best_ids[i] = skip_ids
    return [best_w[m], best_ids[m]]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(jobs)` where each job is `[job_id, start, end, weight]` "
            f"(positive integer weights, unique `job_id`).\n"
            f"Two selected jobs are compatible iff the earlier one's `end + {gap} <=` the later "
            f"one's `start`.\n"
            f"Maximize total weight; on ties choose the lexicographically smallest sorted list of "
            f"`job_id`s.\n"
            f"Return `[max_weight, sorted_job_ids]` (or `[0, []]` if `jobs` is empty)."
        )
    else:
        user = (
            f"Write `{fn_name}(jobs)` selecting non-conflicting weighted tasks `[tid, s, e, val]`.\n"
            f"A cooldown of `{gap}` units separates chosen tasks: `e_prev + {gap} <= s_next`.\n"
            f"Pick the subset maximizing total `val`; break ties via lexicographically smallest "
            f"ascending list of task IDs.\n"
            f"Return `[best_val, chosen_ids]`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "weighted_interval_dp",
    }


def gen_lex_kahn_dag_longest(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """DAG cycle detection + lexicographically smallest topo order + max weighted path length."""
    fn_name = f"dag_topo_longest_{idx}" if split == "train" else f"eval_acyclic_rank_{idx}"

    def oracle_py(n: int, weights: list[int], edges: list[list[int]]) -> list[Any]:
        if n == 0:
            return [0, []]
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for u, v in edges:
            adj[u].append(v)
            indeg[v] += 1
        heap = [i for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        order: list[int] = []
        dp = list(weights)
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in adj[u]:
                if dp[u] + weights[v] > dp[v]:
                    dp[v] = dp[u] + weights[v]
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)
        if len(order) < n:
            return [-1, []]
        return [max(dp), order]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 4, 6, 8, 10, 14, 18, 22, 26][min(t // 2, 11)]
        weights = [rng.randint(1, 20) for _ in range(n)]
        edges: list[list[int]] = []
        if n >= 2:
            # Make ~1/4 of tests cyclic to verify cycle detection invariant.
            make_cycle = (t % 4 == 3)
            perm = list(range(n))
            rng.shuffle(perm)
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.28:
                        edges.append([perm[i], perm[j]])
            if make_cycle:
                a, b = perm[0], perm[-1]
                edges.append([b, a])
                if not any(e[0] == a and e[1] == b for e in edges):
                    edges.append([a, b])
        tests.append({"args": [n, weights, edges], "expected": oracle_py(n, weights, edges)})

    oracle_code = f"""import heapq

def {fn_name}(n, weights, edges):
    if n == 0:
        return [0, []]
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order = []
    dp = list(weights)
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            if dp[u] + weights[v] > dp[v]:
                dp[v] = dp[u] + weights[v]
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if len(order) < n:
        return [-1, []]
    return [max(dp), order]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(n, weights, edges)` on a directed graph with vertices `0..n-1`, "
            f"positive node weights `weights`, and directed edges `[u, v]`.\n"
            f"If `n == 0` return `[0, []]`. If the graph contains a cycle return `[-1, []]`.\n"
            f"Otherwise return `[max_path_weight, lex_topo]` where `max_path_weight` is the maximum "
            f"sum of node weights along any directed path and `lex_topo` is the lexicographically "
            f"smallest topological ordering."
        )
    else:
        user = (
            f"Define `{fn_name}(n, weights, edges)` for a node-weighted digraph on `0..n-1`.\n"
            f"Emit `[0, []]` when `n == 0` and `[-1, []]` whenever a directed cycle exists.\n"
            f"For acyclic inputs, compute the heaviest directed path sum `best_sum` and the "
            f"lexicographically first topological permutation `topo`, returning `[best_sum, topo]`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "lex_kahn_dag_longest",
    }


def gen_sweep_line_peak(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Sweep-line minimum machines needed + earliest peak-overlap timestamp + max scheduled on K."""
    fn_name = f"sweep_peak_machines_{idx}" if split == "train" else f"eval_overlap_slots_{idx}"

    def oracle_py(intervals: list[list[int]], k_machines: int) -> list[int]:
        if not intervals:
            return [0, -1, 0]
        # Half-open [s, e): end event before start event at same timestamp
        events: list[tuple[int, int]] = []
        for s, e in intervals:
            events.append((s, 1))
            events.append((e, -1))
        events.sort(key=lambda x: (x[0], x[1]))
        cur = 0
        peak = 0
        peak_t = -1
        for t, d in events:
            cur += d
            if cur > peak:
                peak = cur
                peak_t = t
        # Max intervals schedulable on k_machines: sort by end, greedily assign to machine
        # with largest free time <= start!
        if k_machines <= 0:
            sched = 0
        else:
            sorted_iv = sorted(intervals, key=lambda x: (x[1], x[0]))
            free = [-(10**18)] * k_machines
            sched = 0
            for s, e in sorted_iv:
                best_m = -1
                best_t = -(10**18) - 1
                for m_idx, ft in enumerate(free):
                    if ft <= s and ft > best_t:
                        best_t = ft
                        best_m = m_idx
                if best_m != -1:
                    free[best_m] = e
                    sched += 1
        return [peak, peak_t, sched]

    tests = []
    for t in range(24):
        m = [0, 1, 2, 3, 5, 7, 10, 14, 18, 22, 28, 34][min(t // 2, 11)]
        intervals = []
        for _ in range(m):
            s = rng.randint(0, 18)
            e = s + rng.randint(1, 7)
            intervals.append([s, e])
        k_machines = rng.randint(0, 4)
        tests.append({"args": [intervals, k_machines], "expected": oracle_py(intervals, k_machines)})

    oracle_code = f"""def {fn_name}(intervals, k_machines):
    if not intervals:
        return [0, -1, 0]
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    peak = 0
    peak_t = -1
    for t, d in events:
        cur += d
        if cur > peak:
            peak = cur
            peak_t = t
    if k_machines <= 0:
        sched = 0
    else:
        sorted_iv = sorted(intervals, key=lambda x: (x[1], x[0]))
        free = [-(10**18)] * k_machines
        sched = 0
        for s, e in sorted_iv:
            best_m = -1
            best_t = -(10**18) - 1
            for m_idx, ft in enumerate(free):
                if ft <= s and ft > best_t:
                    best_t = ft
                    best_m = m_idx
            if best_m != -1:
                free[best_m] = e
                sched += 1
    return [peak, peak_t, sched]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(intervals, k_machines)` for half-open intervals `[start, end)` "
            f"(`start < end`).\n"
            f"Compute `[peak_overlap, earliest_peak_time, max_scheduled]`:\n"
            f"- `peak_overlap`: maximum number of intervals active simultaneously (`0` if empty).\n"
            f"- `earliest_peak_time`: smallest timestamp where `peak_overlap` is attained (`-1` if empty).\n"
            f"- `max_scheduled`: maximum number of intervals that can be assigned to `k_machines` "
            f"identical non-overlapping machines.\n"
            f"Return `[peak_overlap, earliest_peak_time, max_scheduled]`."
        )
    else:
        user = (
            f"Author `{fn_name}(intervals, k_machines)` over half-open jobs `[s, e)`.\n"
            f"Determine three integers `[min_rooms, first_peak_t, max_fit]`:\n"
            f"1. `min_rooms`: minimum machines required to run every job concurrently.\n"
            f"2. `first_peak_t`: earliest integer time achieving `min_rooms` active jobs (`-1` if none).\n"
            f"3. `max_fit`: largest subset of jobs schedulable across `k_machines` machines.\n"
            f"Return `[min_rooms, first_peak_t, max_fit]`."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "sweep_line_peak",
    }


def gen_dag_critical_slack(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """Project scheduling DAG: makespan + sorted list of zero-slack critical tasks."""
    fn_name = f"dag_critical_slack_{idx}" if split == "train" else f"eval_zero_slack_dag_{idx}"

    def oracle_py(durations: list[int], deps: list[list[int]]) -> list[Any]:
        n = len(durations)
        if n == 0:
            return [0, []]
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for u, v in deps:
            adj[u].append(v)
            indeg[v] += 1
        q = deque(i for i in range(n) if indeg[i] == 0)
        order: list[int] = []
        es = [0] * n
        ef = [0] * n
        while q:
            u = q.popleft()
            order.append(u)
            ef[u] = es[u] + durations[u]
            for v in adj[u]:
                if ef[u] > es[v]:
                    es[v] = ef[u]
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) < n:
            return [-1, []]
        makespan = max(ef)
        lf = [makespan] * n
        ls = [0] * n
        for u in reversed(order):
            for v in adj[u]:
                if ls[v] < lf[u]:
                    lf[u] = ls[v]
            ls[u] = lf[u] - durations[u]
        crit = [i for i in range(n) if ls[i] == es[i]]
        return [makespan, crit]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 24, 28][min(t // 2, 11)]
        durations = [rng.randint(1, 15) for _ in range(n)]
        deps: list[list[int]] = []
        if n >= 2:
            perm = list(range(n))
            rng.shuffle(perm)
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.25:
                        deps.append([perm[i], perm[j]])
            if t % 5 == 4:
                deps.append([perm[-1], perm[0]])
                deps.append([perm[0], perm[-1]])
        tests.append({"args": [durations, deps], "expected": oracle_py(durations, deps)})

    oracle_code = f"""from collections import deque

def {fn_name}(durations, deps):
    n = len(durations)
    if n == 0:
        return [0, []]
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    es = [0] * n
    ef = [0] * n
    while q:
        u = q.popleft()
        order.append(u)
        ef[u] = es[u] + durations[u]
        for v in adj[u]:
            if ef[u] > es[v]:
                es[v] = ef[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) < n:
        return [-1, []]
    makespan = max(ef)
    lf = [makespan] * n
    ls = [0] * n
    for u in reversed(order):
        for v in adj[u]:
            if ls[v] < lf[u]:
                lf[u] = ls[v]
        ls[u] = lf[u] - durations[u]
    crit = [i for i in range(n) if ls[i] == es[i]]
    return [makespan, crit]
"""

    if split == "train":
        user = (
            f"Implement `{fn_name}(durations, deps)` for CPM project scheduling on tasks `0..n-1`.\n"
            f"Each dependency `[u, v]` requires task `u` to finish before task `v` starts "
            f"(unlimited parallel workers).\n"
            f"Return `[0, []]` if empty, `[-1, []]` if cyclic, else `[makespan, critical_ids]` "
            f"where `critical_ids` is the ascending list of tasks with zero slack (`LS[i] == ES[i]`)."
        )
    else:
        user = (
            f"Write `{fn_name}(durations, deps)` analyzing critical-path slack in a task network.\n"
            f"Edges `[pre, post]` force `finish(pre) <= start(post)` under infinite concurrency.\n"
            f"Return `[0, []]` for zero tasks, `[-1, []]` on cycles, otherwise `[total_span, crit]` "
            f"with `crit` listing every zero-float task index in ascending order."
        )

    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "dag_critical_slack",
    }


def gen_ood_precedence_release_sched(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: DAG scheduling with release times and deadlines -> earliest finish & feasibility."""
    fn_name = f"ood_release_dag_{idx}"

    def oracle_py(tasks: list[list[int]], deps: list[list[int]]) -> list[Any]:
        n = len(tasks)
        if n == 0:
            return [1, 0, []]
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for u, v in deps:
            adj[u].append(v)
            indeg[v] += 1
        q = deque(i for i in range(n) if indeg[i] == 0)
        es = [tasks[i][0] for i in range(n)]
        ef = [0] * n
        seen = 0
        while q:
            u = q.popleft()
            seen += 1
            ef[u] = es[u] + tasks[u][1]
            for v in adj[u]:
                if ef[u] > es[v]:
                    es[v] = ef[u]
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if seen < n:
            return [0, -1, []]
        late = [i for i in range(n) if ef[i] > tasks[i][2]]
        feasible = 1 if not late else 0
        return [feasible, max(ef), late]

    tests = []
    for t in range(24):
        n = [0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 24, 28][min(t // 2, 11)]
        tasks = []
        for _ in range(n):
            rel = rng.randint(0, 10)
            dur = rng.randint(1, 8)
            ddl = rel + dur + rng.randint(0, 18)
            tasks.append([rel, dur, ddl])
        deps: list[list[int]] = []
        if n >= 2:
            perm = list(range(n))
            rng.shuffle(perm)
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.25:
                        deps.append([perm[i], perm[j]])
            if t % 6 == 5:
                deps.append([perm[-1], perm[0]])
                deps.append([perm[0], perm[-1]])
        tests.append({"args": [tasks, deps], "expected": oracle_py(tasks, deps)})

    oracle_code = f"""from collections import deque

def {fn_name}(tasks, deps):
    n = len(tasks)
    if n == 0:
        return [1, 0, []]
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    es = [tasks[i][0] for i in range(n)]
    ef = [0] * n
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        ef[u] = es[u] + tasks[u][1]
        for v in adj[u]:
            if ef[u] > es[v]:
                es[v] = ef[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if seen < n:
        return [0, -1, []]
    late = [i for i in range(n) if ef[i] > tasks[i][2]]
    return [1 if not late else 0, max(ef), late]
"""

    user = (
        f"Build `{fn_name}(tasks, deps)` where `tasks[i] = [release, duration, deadline]` and "
        f"`deps` contains precedence edges `[u, v]` (infinite parallel workers).\n"
        f"Each task starts at `max(release[i], max(finish[u] for u -> i))` and finishes at "
        f"`start + duration`.\n"
        f"Return `[1, 0, []]` if empty, `[0, -1, []]` if cyclic, else `[feasible, makespan, late_ids]` "
        f"where `late_ids` is the sorted list of tasks with `finish > deadline` and `feasible` is `1` "
        f"iff `late_ids` is empty."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "ood_precedence_release_sched",
    }


def gen_ood_sweep_capacity(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """OOD: Sweep-line resource demand monitor with capacity violations & peak witness."""
    fn_name = f"ood_capacity_sweep_{idx}"

    def oracle_py(jobs: list[list[int]], cap: int) -> list[Any]:
        # jobs: [start, end, demand] on half-open [start, end)
        if not jobs:
            return [0, -1, 0]
        events: dict[int, int] = {}
        for s, e, d in jobs:
            events[s] = events.get(s, 0) + d
            events[e] = events.get(e, 0) - d
        times = sorted(events)
        cur = 0
        peak = 0
        peak_t = -1
        overload_len = 0
        for i, t in enumerate(times):
            cur += events[t]
            if cur > peak:
                peak = cur
                peak_t = t
            if i + 1 < len(times) and cur > cap:
                overload_len += times[i + 1] - t
        return [peak, peak_t, overload_len]

    tests = []
    for t in range(24):
        m = [0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 30, 36][min(t // 2, 11)]
        jobs = []
        for _ in range(m):
            s = rng.randint(0, 20)
            e = s + rng.randint(1, 8)
            d = rng.randint(1, 10)
            jobs.append([s, e, d])
        cap = rng.randint(3, 18)
        tests.append({"args": [jobs, cap], "expected": oracle_py(jobs, cap)})

    oracle_code = f"""def {fn_name}(jobs, cap):
    if not jobs:
        return [0, -1, 0]
    events = {{}}
    for s, e, d in jobs:
        events[s] = events.get(s, 0) + d
        events[e] = events.get(e, 0) - d
    times = sorted(events)
    cur = 0
    peak = 0
    peak_t = -1
    overload_len = 0
    for i, t in enumerate(times):
        cur += events[t]
        if cur > peak:
            peak = cur
            peak_t = t
        if i + 1 < len(times) and cur > cap:
            overload_len += times[i + 1] - t
    return [peak, peak_t, overload_len]
"""

    user = (
        f"Implement `{fn_name}(jobs, cap)` for half-open resource reservations `[start, end, demand]`.\n"
        f"Return `[peak_demand, earliest_peak_t, overload_duration]` where `peak_demand` is the "
        f"maximum simultaneous demand, `earliest_peak_t` is the first timestamp attaining it "
        f"(`-1` if `jobs` is empty), and `overload_duration` is the total time length during which "
        f"simultaneous demand strictly exceeds `cap`."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "topo_interval_sched",
        "subfamily": "ood_sweep_capacity",
    }


# =============================================================================
# FAMILY 5: general_anchor (40 eval items, 4 distinct non-invariant families)
# =============================================================================


def gen_anchor_matrix_pow(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """General anchor: modular k x k matrix exponentiation."""
    mod = rng.choice([997, 1009, 2029, 4093, 9973])
    fn_name = f"anchor_mat_pow_{idx}"

    def oracle_py(mat: list[list[int]], exp: int) -> list[list[int]]:
        k = len(mat)
        res = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
        base = [[v % mod for v in row] for row in mat]

        def mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
            c = [[0] * k for _ in range(k)]
            for i in range(k):
                for t_k in range(k):
                    ai = a[i][t_k]
                    if ai:
                        for j in range(k):
                            c[i][j] = (c[i][j] + ai * b[t_k][j]) % mod
            return c

        e = exp
        while e > 0:
            if e & 1:
                res = mul(res, base)
            base = mul(base, base)
            e >>= 1
        return res

    tests = []
    for t in range(24):
        k = [1, 2, 2, 3, 3, 4][min(t // 4, 5)]
        mat = [[rng.randint(-10, 20) for _ in range(k)] for _ in range(k)]
        exp = [0, 1, 2, 3, 5, 11, 27, 1000003][t % 8]
        tests.append({"args": [mat, exp], "expected": oracle_py(mat, exp)})

    oracle_code = f"""def {fn_name}(mat, exp):
    mod = {mod}
    k = len(mat)
    res = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    base = [[v % mod for v in row] for row in mat]

    def mul(a, b):
        c = [[0] * k for _ in range(k)]
        for i in range(k):
            for t_k in range(k):
                ai = a[i][t_k]
                if ai:
                    for j in range(k):
                        c[i][j] = (c[i][j] + ai * b[t_k][j]) % mod
        return c

    e = exp
    while e > 0:
        if e & 1:
            res = mul(res, base)
        base = mul(base, base)
        e >>= 1
    return res
"""

    user = (
        f"Write `{fn_name}(mat, exp)` computing `mat ** exp` modulo `{mod}` for a square integer "
        f"matrix `mat` and non-negative integer `exp` (with `mat ** 0` equal to the identity matrix, "
        f"entries normalized to `0..{mod - 1}`)."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "general_anchor",
        "subfamily": "anchor_matrix_pow",
    }


def gen_anchor_weighted_edit(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """General anchor: weighted Levenshtein edit distance."""
    c_ins = rng.randint(1, 4)
    c_del = rng.randint(1, 4)
    c_sub = rng.randint(1, 5)
    fn_name = f"anchor_edit_cost_{idx}"

    def oracle_py(s1: str, s2: str) -> int:
        m, n = len(s1), len(s2)
        dp = [j * c_ins for j in range(n + 1)]
        for i in range(1, m + 1):
            prev = dp[0]
            dp[0] = i * c_del
            for j in range(1, n + 1):
                temp = dp[j]
                cost_sub = prev + (0 if s1[i - 1] == s2[j - 1] else c_sub)
                dp[j] = min(dp[j] + c_del, dp[j - 1] + c_ins, cost_sub)
                prev = temp
        return dp[n]

    alpha = "abcdef"
    tests = []
    for t in range(24):
        l1 = [0, 1, 2, 3, 5, 7, 9, 12][min(t // 3, 7)]
        l2 = [0, 1, 2, 4, 5, 8, 10, 12][min((t + 1) // 3, 7)]
        s1 = "".join(rng.choice(alpha) for _ in range(l1))
        s2 = "".join(rng.choice(alpha) for _ in range(l2))
        tests.append({"args": [s1, s2], "expected": oracle_py(s1, s2)})

    oracle_code = f"""def {fn_name}(s1, s2):
    c_ins, c_del, c_sub = {c_ins}, {c_del}, {c_sub}
    m, n = len(s1), len(s2)
    dp = [j * c_ins for j in range(n + 1)]
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i * c_del
        for j in range(1, n + 1):
            temp = dp[j]
            cost_sub = prev + (0 if s1[i - 1] == s2[j - 1] else c_sub)
            dp[j] = min(dp[j] + c_del, dp[j - 1] + c_ins, cost_sub)
            prev = temp
    return dp[n]
"""

    user = (
        f"Define `{fn_name}(s1, s2)` returning the minimum cost to transform string `s1` into `s2` "
        f"using single-character edits: insert costs `{c_ins}`, delete costs `{c_del}`, and "
        f"substitute costs `{c_sub}` (matching characters cost `0`)."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "general_anchor",
        "subfamily": "anchor_weighted_edit",
    }


def gen_anchor_hop_shortest(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """General anchor: shortest path with at most K edges."""
    fn_name = f"anchor_khop_dist_{idx}"

    def oracle_py(n: int, edges: list[list[int]], src: int, dst: int, max_hops: int) -> int:
        inf = 10**18
        dist = [inf] * n
        dist[src] = 0
        for _ in range(max_hops):
            nd = list(dist)
            for u, v, w in edges:
                if dist[u] + w < nd[v]:
                    nd[v] = dist[u] + w
            dist = nd
        return -1 if dist[dst] >= inf else dist[dst]

    tests = []
    for t in range(24):
        n = [1, 2, 3, 4, 6, 8, 10, 14][min(t // 3, 7)]
        edges = []
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < 0.35:
                    edges.append([u, v, rng.randint(1, 20)])
        src = rng.randint(0, n - 1)
        dst = rng.randint(0, n - 1)
        max_hops = rng.randint(0, min(n, 5))
        tests.append({"args": [n, edges, src, dst, max_hops], "expected": oracle_py(n, edges, src, dst, max_hops)})

    oracle_code = f"""def {fn_name}(n, edges, src, dst, max_hops):
    inf = 10**18
    dist = [inf] * n
    dist[src] = 0
    for _ in range(max_hops):
        nd = list(dist)
        for u, v, w in edges:
            if dist[u] + w < nd[v]:
                nd[v] = dist[u] + w
        dist = nd
    return -1 if dist[dst] >= inf else dist[dst]
"""

    user = (
        f"Implement `{fn_name}(n, edges, src, dst, max_hops)` for a positively weighted directed "
        f"graph (`edges` contains `[u, v, w]`) on vertices `0..n-1`.\n"
        f"Return the minimum total weight of a path from `src` to `dst` using at most `max_hops` "
        f"edges, or `-1` if unreachable within the hop limit."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "general_anchor",
        "subfamily": "anchor_hop_shortest",
    }


def gen_anchor_coin_witness(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    """General anchor: minimum coins + lexicographically smallest sorted coin multiset."""
    fn_name = f"anchor_coin_pack_{idx}"

    def oracle_py(coins: list[int], target: int) -> list[Any]:
        if target == 0:
            return [0, []]
        uniq = sorted({c for c in coins if c > 0})
        inf = 10**9
        dp = [inf] * (target + 1)
        choice = [-1] * (target + 1)
        dp[0] = 0
        for amt in range(1, target + 1):
            for c in uniq:
                if c <= amt and dp[amt - c] + 1 < dp[amt]:
                    dp[amt] = dp[amt - c] + 1
                    choice[amt] = c
        if dp[target] >= inf:
            return [-1, []]
        used = []
        cur = target
        while cur > 0:
            c = choice[cur]
            used.append(c)
            cur -= c
        used.sort()
        return [len(used), used]

    tests = []
    for t in range(24):
        k = rng.randint(1, 5)
        coins = sorted(rng.sample(range(1, 18), k))
        target = 0 if t == 0 else rng.randint(1, 45)
        tests.append({"args": [coins, target], "expected": oracle_py(coins, target)})

    oracle_code = f"""def {fn_name}(coins, target):
    if target == 0:
        return [0, []]
    uniq = sorted(set(c for c in coins if c > 0))
    inf = 10**9
    dp = [inf] * (target + 1)
    choice = [-1] * (target + 1)
    dp[0] = 0
    for amt in range(1, target + 1):
        for c in uniq:
            if c <= amt and dp[amt - c] + 1 < dp[amt]:
                dp[amt] = dp[amt - c] + 1
                choice[amt] = c
    if dp[target] >= inf:
        return [-1, []]
    used = []
    cur = target
    while cur > 0:
        c = choice[cur]
        used.append(c)
        cur -= c
    used.sort()
    return [len(used), used]
"""

    user = (
        f"Create `{fn_name}(coins, target)` computing the fewest unlimited-supply coins summing to "
        f"`target`.\n"
        f"Return `[0, []]` for `target == 0`, `[-1, []]` if impossible, otherwise `[count, used]` "
        f"where `used` is the lexicographically smallest ascending list of `count` coin denominations."
    )
    return {
        "prompt": _make_prompt(split, idx, user),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "oracle_code": oracle_code,
        "family": "general_anchor",
        "subfamily": "anchor_coin_witness",
    }
