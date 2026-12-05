#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Procedural contamination-free generator for Glimmer-SpecVerify (ft-meta).

Generates:
  - 640 training prompt specifications across 4 structured engineering families + 1 general math anchor family.
  - 240 held-out evaluation benchmark items across:
      * Split 'id_spec' (120 items): disjoint domain entities, phrasings, supernets, and numeric ranges.
      * Split 'ood_spec' (80 items): 2 completely unseen specification families (DAG makespan scheduling & RBAC matrices).
      * Split 'general_anchor' (40 items): disjoint combinatorics / modular arithmetic items for regression checking.

Every generated item constructs an internal witness solution, asserts `verify_item(item, witness)['strict_pass'] == 1`,
and discards the witness before writing the evaluation file so no answer leaks into eval_data.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from projects.ft_meta.verifier import verify_item

TRAIN_REGIONS_POOL = [
    ("us-east", "va-core", "ny-metro", "oh-central", "tx-south", "il-north"),
    ("eu-west", "de-frankfurt", "nl-amsterdam", "se-stockholm", "es-madrid", "pl-warsaw"),
    ("ap-tokyo", "ap-osaka", "ap-seoul", "ap-singapore", "ap-sydney", "ap-mumbai"),
]
EVAL_REGIONS_POOL = [
    ("ca-montreal", "ca-toronto", "br-saopaulo", "cl-santiago", "mx-queretaro", "co-bogota"),
    ("uk-london", "ch-zurich", "it-milan", "at-vienna", "no-oslo", "fi-helsinki"),
    ("za-capetown", "ae-dubai", "il-telaviv", "qa-doha", "in-hyderabad", "nz-auckland"),
]

TRAIN_SERVICES = (
    "telemetry-ingestor",
    "feature-router",
    "billing-ledger",
    "session-broker",
    "artifact-mirror",
    "stream-indexer",
)
EVAL_SERVICES = ("consent-vault", "quota-arbiter", "audit-notary", "parcel-dispatcher", "key-escrow", "metric-rollup")


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _make_fleet_item(rng: random.Random, idx: int, *, is_eval: bool) -> tuple[dict[str, Any], str]:
    n_reg = rng.choice((4, 5))
    pool = rng.choice(EVAL_REGIONS_POOL if is_eval else TRAIN_REGIONS_POOL)
    names = list(pool[:n_reg])
    rng.shuffle(names)
    svc_base = rng.choice(EVAL_SERVICES if is_eval else TRAIN_SERVICES)
    svc = f"{svc_base}-v{rng.randint(2, 9)}-{idx}"

    # Construct feasible replica vector first, then tighten constraints around it so naive guesses fail.
    reps = [rng.randint(2, 7) for _ in range(n_reg)]
    even_pos = rng.randrange(n_reg)
    if reps[even_pos] % 2 == 1:
        reps[even_pos] += 1
    total_rep = sum(reps)
    max_single = max(reps) + rng.choice((0, 1))
    pair_sums = [reps[i] + reps[(i + 1) % n_reg] for i in range(n_reg)]
    failover_cap = max(pair_sums) + rng.choice((0, 1))

    hosts_per_rep = rng.choice((12, 16, 20)) if not is_eval else rng.choice((14, 18, 24))
    reserved = rng.choice((8, 12)) if not is_eval else rng.choice((10, 16))

    # Pick disjoint supernet blocks between train (10.x.0.0/16) and eval (172.16-31.x.0/18).
    if not is_eval:
        oct2 = rng.randint(20, 180)
        supernet = ipaddress.ip_network(f"10.{oct2}.0.0/16")
    else:
        oct2 = rng.randint(16, 31)
        oct3 = rng.choice((0, 64, 128, 192))
        supernet = ipaddress.ip_network(f"172.{oct2}.{oct3}.0/18")

    regions_spec = []
    mem_total = 0
    lat_weighted = 0.0
    cursor_ip = int(supernet.network_address)
    witness_regions = []

    # Sort CIDR allocations largest-first so natural alignment never wastes space, then map back to region order.
    block_sizes = {}
    for i, name in enumerate(names):
        need = hosts_per_rep * reps[i] + reserved
        block_sizes[name] = max(32, _next_pow2(need))
    cidr_by_name: dict[str, str] = {}
    for name in sorted(names, key=lambda k: -block_sizes[k]):
        bsize = block_sizes[name]
        if cursor_ip % bsize != 0:
            cursor_ip += bsize - (cursor_ip % bsize)
        prefix = 32 - int(math.log2(bsize))
        cidr_by_name[name] = f"{ipaddress.IPv4Address(cursor_ip)}/{prefix}"
        cursor_ip += bsize

    for i, name in enumerate(names):
        r_i = reps[i]
        lo = max(1, r_i - rng.randint(1, 2))
        hi = r_i + rng.randint(1, 3)
        mem_per = rng.randint(4, 12)
        lat = round(rng.uniform(14.0, 68.0), 1)
        mem_total += r_i * mem_per
        lat_weighted += r_i * lat
        regions_spec.append(
            {
                "name": name,
                "min_replicas": lo,
                "max_replicas": hi,
                "mem_gb_per_replica": mem_per,
                "latency_ms": lat,
            }
        )
        witness_regions.append(
            {
                "name": name,
                "replicas": r_i,
                "cidr": cidr_by_name[name],
                "failover": names[(i + 1) % n_reg],
            }
        )

    max_mem = mem_total + rng.randint(2, 10)
    max_lat = round(lat_weighted / total_rep + rng.uniform(0.8, 2.6), 2)
    even_region = names[even_pos]

    spec = {
        "service": svc,
        "total_replicas": total_rep,
        "even_region": even_region,
        "max_memory_gb": max_mem,
        "max_single_region_replicas": max_single,
        "max_weighted_latency_ms": max_lat,
        "supernet": str(supernet),
        "hosts_per_replica": hosts_per_rep,
        "reserved_addrs": reserved,
        "failover_pair_cap": failover_cap,
        "regions": regions_spec,
    }

    reg_lines = "\n".join(
        f"  - {r['name']}: replicas in [{r['min_replicas']}, {r['max_replicas']}], "
        f"{r['mem_gb_per_replica']} GiB/replica, latency {r['latency_ms']} ms"
        for r in regions_spec
    )
    if not is_eval:
        prompt_text = (
            f"Produce a JSON deployment plan for service `{svc}` across these {n_reg} regions (in exact listed order):\n"
            f"{reg_lines}\n\n"
            f"All seven rules must hold simultaneously:\n"
            f"1. Top-level JSON object keys must be exactly `service`, `total_replicas`, and `regions`.\n"
            f"2. Each element of `regions` must have keys `name`, `replicas`, `cidr`, and `failover`.\n"
            f"3. `total_replicas` must equal `{total_rep}`, matching the sum of regional `replicas`, and `{even_region}` must have an even replica count.\n"
            f"4. Total memory `sum(replicas * mem_gb_per_replica)` must be `<= {max_mem}` GiB, and no single region may exceed `{max_single}` replicas.\n"
            f"5. Replica-weighted mean latency `sum(replicas * latency_ms) / {total_rep}` must be `<= {max_lat}` ms.\n"
            f"6. Every `cidr` must be a strict IPv4 subnet inside `{supernet}` with at least `{hosts_per_rep} * replicas + {reserved}` total IP addresses, and all regional CIDRs must be pairwise non-overlapping.\n"
            f"7. Every `failover` must name a different listed region such that `replicas[region] + replicas[failover] <= {failover_cap}`.\n\n"
            f"Return only the final JSON object inside a ```json``` block."
        )
    else:
        prompt_text = (
            f"Synthesize a multi-region capacity & subnet JSON manifest for `{svc}`. Preserve the region sequence below:\n"
            f"{reg_lines}\n\n"
            f"Mandatory invariants:\n"
            f'- Root keys: `service` (`"{svc}"`), `total_replicas` (`{total_rep}`), `regions` (array of `{n_reg}` objects with exact keys `name`, `replicas`, `cidr`, `failover`).\n'
            f"- Regional `replicas` sum to `{total_rep}`, obey each `[min, max]` interval, keep `{even_region}` divisible by 2, and cap any individual site at `{max_single}`.\n"
            f"- Aggregate RAM stays at or below `{max_mem}` GiB and replica-weighted latency stays at or below `{max_lat}` ms.\n"
            f"- Carve pairwise disjoint strict IPv4 CIDRs from `{supernet}` where each block's address count (`2^(32-prefix)`) is at least `{hosts_per_rep} * replicas + {reserved}`.\n"
            f"- Assign each site a distinct backup site in `failover` whose combined replicas `replicas[site] + replicas[failover]` do not exceed `{failover_cap}`.\n\n"
            f"Respond with a ```json``` code block holding the JSON document."
        )

    witness = json.dumps({"service": svc, "total_replicas": total_rep, "regions": witness_regions}, indent=2)
    item = {
        "id": f"{'eval' if is_eval else 'train'}_fleet_{idx:04d}",
        "split": "id_spec" if is_eval else "train",
        "family": "fleet_cidr_budget_json",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": spec,
    }
    return item, f"```json\n{witness}\n```"


def _make_sqlite_item(rng: random.Random, idx: int, *, is_eval: bool) -> tuple[dict[str, Any], str]:
    if not is_eval:
        themes = [
            ("warehouses", "shipments", "wh_id", "ship_id", "code", "units", "min_lot", "start_day", "end_day"),
            (
                "projects",
                "milestones",
                "proj_id",
                "ms_id",
                "slug",
                "budget_cents",
                "step_cents",
                "open_seq",
                "close_seq",
            ),
            ("Labs", "Experiments", "lab_id", "exp_id", "tag", "sample_cnt", "batch_mul", "t_begin", "t_finish"),
            (
                "fleets",
                "dispatches",
                "fleet_id",
                "disp_id",
                "callsign",
                "fuel_liters",
                "drum_size",
                "dep_tick",
                "arr_tick",
            ),
        ]
    else:
        themes = [
            (
                "clinics",
                "appointments",
                "clinic_id",
                "appt_id",
                "room_code",
                "dose_mg",
                "unit_mg",
                "slot_start",
                "slot_end",
            ),
            (
                "exchanges",
                "orders",
                "ex_id",
                "ord_id",
                "ticker",
                "qty_shares",
                "lot_shares",
                "valid_from",
                "valid_until",
            ),
            (
                "publishers",
                "editions",
                "pub_id",
                "ed_id",
                "isbn_tag",
                "print_run",
                "pack_size",
                " embargo_day",
                "release_day",
            ),
        ]
    t_parent, t_child, pk_p, pk_c, u_col, qty_col, mul_col, s_col, e_col = rng.choice(themes)
    s_col = s_col.strip()
    lot = rng.choice((5, 10, 25, 50)) if not is_eval else rng.choice((4, 8, 12, 20))
    max_qty = lot * rng.randint(20, 60)
    statuses = ("'DRAFT'", "'ACTIVE'", "'CLOSED'") if not is_eval else ("'QUEUED'", "'LIVE'", "'ARCHIVED'")
    st_clean = [s.strip("'") for s in statuses]
    on_del = rng.choice(("RESTRICT", "CASCADE"))

    witness_ddl = (
        f"CREATE TABLE {t_parent} (\n"
        f"    {pk_p} INTEGER PRIMARY KEY,\n"
        f"    {u_col} TEXT NOT NULL UNIQUE CHECK (length({u_col}) >= 3),\n"
        f"    tier INTEGER NOT NULL CHECK (tier BETWEEN 1 AND 4)\n"
        f");\n"
        f"CREATE TABLE {t_child} (\n"
        f"    {pk_c} INTEGER PRIMARY KEY,\n"
        f"    {pk_p} INTEGER NOT NULL REFERENCES {t_parent}({pk_p}) ON DELETE {on_del},\n"
        f"    slot_no INTEGER NOT NULL,\n"
        f"    status TEXT NOT NULL CHECK (status IN ({', '.join(statuses)})),\n"
        f"    {qty_col} INTEGER NOT NULL CHECK ({qty_col} > 0 AND {qty_col} <= {max_qty} AND {qty_col} % {lot} = 0),\n"
        f"    {s_col} INTEGER NOT NULL,\n"
        f"    {e_col} INTEGER NOT NULL,\n"
        f"    CHECK ({e_col} > {s_col}),\n"
        f"    UNIQUE ({pk_p}, slot_no)\n"
        f");"
    )

    cases = [
        {
            "name": "seed_valid_parents_and_child",
            "persist": True,
            "should_succeed": True,
            "sql": [
                f"INSERT INTO {t_parent} ({pk_p}, {u_col}, tier) VALUES (1, 'ALPHA1', 2);",
                f"INSERT INTO {t_parent} ({pk_p}, {u_col}, tier) VALUES (2, 'BETA2', 4);",
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (100, 1, 1, '{st_clean[0]}', {lot * 2}, 10, 25);",
            ],
        },
        {
            "name": "valid_second_slot_same_parent",
            "persist": False,
            "should_succeed": True,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (101, 1, 2, '{st_clean[1]}', {max_qty}, 0, 5);"
            ],
        },
        {
            "name": "reject_short_unique_code",
            "persist": False,
            "should_succeed": False,
            "sql": [f"INSERT INTO {t_parent} ({pk_p}, {u_col}, tier) VALUES (3, 'AB', 1);"],
        },
        {
            "name": "reject_bad_tier",
            "persist": False,
            "should_succeed": False,
            "sql": [f"INSERT INTO {t_parent} ({pk_p}, {u_col}, tier) VALUES (4, 'GAMMA3', 5);"],
        },
        {
            "name": "reject_orphan_fk",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (102, 999, 1, '{st_clean[0]}', {lot}, 1, 2);"
            ],
        },
        {
            "name": "reject_duplicate_parent_slot",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (103, 1, 1, '{st_clean[1]}', {lot}, 30, 40);"
            ],
        },
        {
            "name": "reject_non_multiple_qty",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (104, 2, 1, '{st_clean[0]}', {lot + 1}, 1, 9);"
            ],
        },
        {
            "name": "reject_over_max_qty",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (105, 2, 2, '{st_clean[0]}', {max_qty + lot}, 1, 9);"
            ],
        },
        {
            "name": "reject_inverted_window",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (106, 2, 3, '{st_clean[2]}', {lot}, 20, 20);"
            ],
        },
        {
            "name": "reject_unknown_status",
            "persist": False,
            "should_succeed": False,
            "sql": [
                f"INSERT INTO {t_child} ({pk_c}, {pk_p}, slot_no, status, {qty_col}, {s_col}, {e_col}) "
                f"VALUES (107, 2, 4, 'INVALID_STATE', {lot}, 1, 5);"
            ],
        },
        {
            "name": "parent_delete_policy",
            "persist": False,
            "should_succeed": (on_del == "CASCADE"),
            "sql": [f"DELETE FROM {t_parent} WHERE {pk_p} = 1;"],
        },
    ]

    if not is_eval:
        prompt_text = (
            f"Write an executable SQLite DDL script (`PRAGMA foreign_keys = ON`) defining two tables, `{t_parent}` and `{t_child}`:\n"
            f"1. `{t_parent}` columns: `{pk_p}` (INTEGER PRIMARY KEY), `{u_col}` (non-null unique TEXT of length at least 3), `tier` (non-null INTEGER between 1 and 4 inclusive).\n"
            f"2. `{t_child}` columns: `{pk_c}` (INTEGER PRIMARY KEY), `{pk_p}` (non-null INTEGER foreign key to `{t_parent}({pk_p})` with `ON DELETE {on_del}`), `slot_no` (non-null INTEGER), `status` (non-null TEXT restricted to {', '.join(statuses)}), `{qty_col}` (non-null INTEGER strictly positive, at most `{max_qty}`, and divisible by `{lot}`), `{s_col}` (non-null INTEGER), `{e_col}` (non-null INTEGER strictly greater than `{s_col}`).\n"
            f"3. Enforce composite uniqueness on `({pk_p}, slot_no)` in `{t_child}`.\n\n"
            f"Return only valid SQLite `CREATE TABLE` statements inside a ```sql``` block."
        )
    else:
        prompt_text = (
            f"Author a SQLite schema (`CREATE TABLE` DDL only, evaluated under `PRAGMA foreign_keys = ON`) for `{t_parent}` and `{t_child}`:\n"
            f"- Table `{t_parent}`: primary key `{pk_p}` (INTEGER), required unique string `{u_col}` (`length({u_col}) >= 3`), required integer `tier` in `[1, 4]`.\n"
            f"- Table `{t_child}`: primary key `{pk_c}` (INTEGER), required foreign key `{pk_p}` referencing `{t_parent}({pk_p})` using `ON DELETE {on_del}`, required integer `slot_no` unique per `{pk_p}`, required `status` in `({', '.join(statuses)})`, required integer `{qty_col}` satisfying `0 < {qty_col} <= {max_qty}` and `{qty_col} % {lot} = 0`, plus required integers `{s_col}`, `{e_col}` with `{e_col} > {s_col}`.\n\n"
            f"Output the SQL DDL inside a ```sql``` block."
        )

    item = {
        "id": f"{'eval' if is_eval else 'train'}_sql_{idx:04d}",
        "split": "id_spec" if is_eval else "train",
        "family": "sqlite_relational_ddl",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": {"required_tables": [t_parent, t_child], "cases": cases},
    }
    return item, f"```sql\n{witness_ddl}\n```"


def _make_python_item(rng: random.Random, idx: int, *, is_eval: bool) -> tuple[dict[str, Any], str]:
    variant = idx % 3
    if not is_eval:
        if variant == 0:
            gap = rng.randint(1, 5)
            cap = rng.randint(12, 30)
            fn_name = f"coalesce_spans_{idx}"
            witness_code = (
                f"def {fn_name}(spans: list[list[int]]) -> list[list[int]]:\n"
                f"    valid = sorted([s[0], s[1]] for s in spans if s[1] > s[0])\n"
                f"    if not valid:\n"
                f"        return []\n"
                f"    out = [valid[0]]\n"
                f"    for lo, hi in valid[1:]:\n"
                f"        prev_lo, prev_hi = out[-1]\n"
                f"        if lo <= prev_hi + {gap} and max(prev_hi, hi) - prev_lo <= {cap}:\n"
                f"            out[-1][1] = max(prev_hi, hi)\n"
                f"        else:\n"
                f"            out.append([lo, hi])\n"
                f"    return out\n"
            )
            ns: dict[str, Any] = {}
            exec(witness_code, ns)
            fn = ns[fn_name]
            raw_inputs = [
                [[]],
                [[[5, 5], [3, 1]]],
                [[[1, 4], [4 + gap, 7], [20, 25]]],
                [[[0, cap - 2], [cap - 2, cap + 5]]],
                [[[10, 14], [2, 5], [5 + gap + 1, 9], [12, 16]]],
                [[[-10, -4], [-4 + gap, 0], [0, cap + 10]]],
            ]
            for _ in range(4):
                pts = [[rng.randint(-15, 40), rng.randint(-10, 50)] for _ in range(rng.randint(3, 8))]
                raw_inputs.append([pts])
            prompt_text = (
                f"Implement a pure Python function `{fn_name}(spans: list[list[int]]) -> list[list[int]]` using only standard built-ins:\n"
                f"1. Discard any span `[lo, hi]` where `hi <= lo`.\n"
                f"2. Sort remaining spans by `(lo, hi)` ascending.\n"
                f"3. Scan left-to-right and merge `[lo, hi]` into the current active span `[cur_lo, cur_hi]` if and only if BOTH `lo <= cur_hi + {gap}` AND `max(cur_hi, hi) - cur_lo <= {cap}`; otherwise start a new active span.\n"
                f"4. Return the resulting list of `[lo, hi]` two-element lists.\n\n"
                f"Return only Python code inside a ```python``` block."
            )
        elif variant == 1:
            win = rng.randint(4, 10)
            burst = rng.randint(3, 6)
            cooldown = rng.randint(2, 6)
            fn_name = f"gate_events_{idx}"
            witness_code = (
                f"def {fn_name}(timestamps: list[int]) -> list[bool]:\n"
                f"    accepted: list[int] = []\n"
                f"    blocked_until = -10**18\n"
                f"    out: list[bool] = []\n"
                f"    for t in timestamps:\n"
                f"        if t < blocked_until:\n"
                f"            out.append(False)\n"
                f"            continue\n"
                f"        recent = [x for x in accepted if x > t - {win}]\n"
                f"        if len(recent) >= {burst}:\n"
                f"            blocked_until = t + {cooldown}\n"
                f"            out.append(False)\n"
                f"        else:\n"
                f"            accepted.append(t)\n"
                f"            out.append(True)\n"
                f"    return out\n"
            )
            ns = {}
            exec(witness_code, ns)
            fn = ns[fn_name]
            raw_inputs = [
                [[]],
                [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16]],
                [[10, 10, 10, 10, 10, 10 + cooldown - 1, 10 + cooldown]],
                [[0, win, 2 * win, 3 * win]],
            ]
            for _ in range(6):
                ts = sorted(rng.randint(0, 35) for _ in range(rng.randint(5, 14)))
                raw_inputs.append([ts])
            prompt_text = (
                f"Write a pure Python function `{fn_name}(timestamps: list[int]) -> list[bool]` implementing a sliding-window circuit breaker over non-decreasing integer timestamps:\n"
                f"1. Start with no accepted timestamps and `blocked_until = -infinity`.\n"
                f"2. For each timestamp `t`: if `t < blocked_until`, append `False` (do not update `blocked_until`).\n"
                f"3. Otherwise count previously accepted timestamps `x` strictly inside `(t - {win}, t]` (i.e. `x > t - {win}`).\n"
                f"4. If that count is `>= {burst}`, reject `t` (`False`) and set `blocked_until = t + {cooldown}`; otherwise accept `t` (`True`) and record `t` as accepted.\n\n"
                f"Return only Python code inside a ```python``` block."
            )
        else:
            fee_bps = rng.choice((50, 100, 200, 250))
            floor_bal = -rng.randint(50, 250)
            fn_name = f"reconcile_ledger_{idx}"
            witness_code = (
                f"def {fn_name}(opening: int, deltas: list[int]) -> dict:\n"
                f"    bal = opening\n"
                f"    applied = 0\n"
                f"    rejected = 0\n"
                f"    fees = 0\n"
                f"    for d in deltas:\n"
                f"        if d == 0:\n"
                f"            continue\n"
                f"        if d > 0:\n"
                f"            bal += d\n"
                f"            applied += 1\n"
                f"        else:\n"
                f"            fee = ((-d) * {fee_bps} + 9999) // 10000\n"
                f"            if bal + d - fee >= {floor_bal}:\n"
                f"                bal = bal + d - fee\n"
                f"                fees += fee\n"
                f"                applied += 1\n"
                f"            else:\n"
                f"                rejected += 1\n"
                f"    return {{'balance': bal, 'applied': applied, 'rejected': rejected, 'fees': fees}}\n"
            )
            ns = {}
            exec(witness_code, ns)
            fn = ns[fn_name]
            raw_inputs = [
                [100, []],
                [0, [0, -10, -500, 200, -150]],
                [50, [-1, -100, -200, 500, -600]],
            ]
            for _ in range(7):
                raw_inputs.append([rng.randint(0, 400), [rng.randint(-300, 250) for _ in range(rng.randint(4, 10))]])
            prompt_text = (
                f"Implement `{fn_name}(opening: int, deltas: list[int]) -> dict` in pure Python:\n"
                f"1. Start at `balance = opening`, with `applied = 0`, `rejected = 0`, `fees = 0`.\n"
                f"2. Ignore zero entries (`d == 0`, counting them as neither applied nor rejected).\n"
                f"3. Positive `d > 0` deposits `d` into `balance` (no fee) and increments `applied`.\n"
                f"4. Negative `d < 0` charges a ceiling basis-point fee `fee = ((-d) * {fee_bps} + 9999) // 10000`. If `balance + d - fee >= {floor_bal}`, update `balance = balance + d - fee`, add `fee` to `fees`, and increment `applied`; otherwise leave `balance` and `fees` unchanged and increment `rejected`.\n"
                f"5. Return `{{'balance': balance, 'applied': applied, 'rejected': rejected, 'fees': fees}}`.\n\n"
                f"Return only Python code inside a ```python``` block."
            )
    else:
        if variant == 0:
            step = rng.choice((4, 5, 8, 10))
            cap_share = rng.randint(35, 60)
            fn_name = f"apportion_quota_{idx}"
            witness_code = (
                f"def {fn_name}(total: int, weights: list[int]) -> list[int]:\n"
                f"    n = len(weights)\n"
                f"    if n == 0 or total <= 0:\n"
                f"        return [0] * n\n"
                f"    lots = total // {step}\n"
                f"    max_lots = (lots * {cap_share}) // 100\n"
                f"    pos = [max(0, w) for w in weights]\n"
                f"    s = sum(pos)\n"
                f"    if s == 0:\n"
                f"        base = [min(max_lots, lots // n) for _ in range(n)]\n"
                f"        rem = lots - sum(base)\n"
                f"        for i in range(n):\n"
                f"            if rem > 0 and base[i] < max_lots:\n"
                f"                add = min(rem, max_lots - base[i])\n"
                f"                base[i] += add\n"
                f"                rem -= add\n"
                f"        return [x * {step} for x in base]\n"
                f"    alloc = [min(max_lots, (lots * w) // s) for w in pos]\n"
                f"    rem = lots - sum(alloc)\n"
                f"    order = sorted(range(n), key=lambda i: (-((lots * pos[i]) % s), -pos[i], i))\n"
                f"    while rem > 0:\n"
                f"        progressed = False\n"
                f"        for i in order:\n"
                f"            if rem > 0 and pos[i] > 0 and alloc[i] < max_lots:\n"
                f"                alloc[i] += 1\n"
                f"                rem -= 1\n"
                f"                progressed = True\n"
                f"        if not progressed:\n"
                f"            break\n"
                f"    return [x * {step} for x in alloc]\n"
            )
            ns = {}
            exec(witness_code, ns)
            fn = ns[fn_name]
            raw_inputs = [
                [0, [3, 5]],
                [100, []],
                [step * 10, [0, -2, 0]],
                [step * 12, [10, 1, 1]],
                [step * 9, [3, 3, 3, 1]],
            ]
            for _ in range(5):
                raw_inputs.append([step * rng.randint(5, 25), [rng.randint(-2, 15) for _ in range(rng.randint(2, 6))]])
            prompt_text = (
                f"Author a self-contained Python function `{fn_name}(total: int, weights: list[int]) -> list[int]`:\n"
                f"- If `weights` is empty or `total <= 0`, return `[0] * len(weights)`.\n"
                f"- Convert `total` into whole lots `lots = total // {step}` (discarding any sub-lot remainder) and enforce per-bucket cap `max_lots = (lots * {cap_share}) // 100`.\n"
                f"- Clamp negative weights to `0` (`pos = [max(0, w) for w in weights]`). If `sum(pos) == 0`, give each bucket `min(max_lots, lots // n)` lots and distribute remaining lots left-to-right (`i = 0..n-1`) up to `max_lots`.\n"
                f"- Otherwise (`s = sum(pos) > 0`), start from `alloc[i] = min(max_lots, (lots * pos[i]) // s)`. While unallocated lots remain and at least one bucket with `pos[i] > 0` has `alloc[i] < max_lots`, pass through indices ordered by `(-((lots * pos[i]) % s), -pos[i], i)` adding `1` lot at a time to eligible buckets (`pos[i] > 0` and `alloc[i] < max_lots`).\n"
                f"- Multiply each bucket's final lot count by `{step}` and return the list.\n\n"
                f"Provide only the Python code inside a ```python``` block."
            )
        else:
            k_keep = rng.randint(2, 4)
            decay = rng.randint(2, 5)
            fn_name = f"rank_signals_{idx}"
            witness_code = (
                f"def {fn_name}(records: list[tuple[str, int]]) -> list[str]:\n"
                f"    by_key: dict[str, list[int]] = {{}}\n"
                f"    for key, val in records:\n"
                f"        if val > 0:\n"
                f"            by_key.setdefault(key, []).append(val)\n"
                f"    scored = []\n"
                f"    for key, vals in by_key.items():\n"
                f"        top = sorted(vals, reverse=True)[:{k_keep}]\n"
                f"        score = sum(v // ({decay} ** idx) for idx, v in enumerate(top))\n"
                f"        scored.append((key, score, len(vals)))\n"
                f"    scored.sort(key=lambda item: (-item[1], -item[2], item[0]))\n"
                f"    return [item[0] for item in scored]\n"
            )
            ns = {}
            exec(witness_code, ns)
            fn = ns[fn_name]
            raw_inputs = [
                [[]],
                [[["a", -5], ["b", 0]]],
                [[["svc2", 20], ["svc1", 20], ["svc1", 4], ["svc2", 4], ["svc1", 1]]],
            ]
            for _ in range(7):
                recs = [
                    [rng.choice(("k1", "k2", "k3", "k4", "k5")), rng.randint(-5, 40)]
                    for _ in range(rng.randint(4, 12))
                ]
                raw_inputs.append([recs])
            prompt_text = (
                f"Write `{fn_name}(records: list[tuple[str, int]]) -> list[str]` in pure Python:\n"
                f"- Ignore records with `val <= 0`. Group strictly positive values by string key.\n"
                f"- For each key with at least one positive value, take its top `{k_keep}` largest values `v_0 >= v_1 >= ...` and compute integer score `sum(v_j // ({decay} ** j) for j in range(len(top)))`.\n"
                f"- Sort keys by `(-score, -positive_count, key_lexicographic)` and return the list of keys.\n\n"
                f"Output only Python code inside a ```python``` block."
            )

    tests = [{"args": inp, "expected": fn(*inp)} for inp in raw_inputs]
    item = {
        "id": f"{'eval' if is_eval else 'train'}_py_{idx:04d}",
        "split": "id_spec" if is_eval else "train",
        "family": "python_contract_function",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
    }
    return item, f"```python\n{witness_code}```"


def _make_regex_item(rng: random.Random, idx: int, *, is_eval: bool) -> tuple[dict[str, Any], str]:
    if not is_eval:
        envs = rng.choice((("PRD", "STG", "DEV"), (" CORE", "EDGE", "BATCH"), ("BLUE", "GREEN", "CANARY")))
        envs = tuple(e.strip() for e in envs)
        d_len = rng.randint(3, 5)
        hi_ver = rng.randint(14, 29)
        # Valid version 10..hi_ver
        hi_tens, hi_ones = divmod(hi_ver, 10)
        ver_re = rf"1[0-{hi_ones}]" if hi_tens == 1 else rf"(?:1\d|2[0-{hi_ones}])"
        hex_len = rng.choice((4, 6))
        witness_pat = rf"(?:{'|'.join(envs)})-v{ver_re}/[a-z][a-z0-9_]{{2,7}}:\d{{{d_len}}}#[0-9a-f]{{{hex_len}}}"
        positives = [
            f"{envs[0]}-v10/abc:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[1]}-v{hi_ver}/node_99:{'7' * d_len}#{'f9' * (hex_len // 2)}",
            f"{envs[2]}-v11/z_0:{'0' * d_len}#{'01' * (hex_len // 2)}",
            f"{envs[0]}-v{max(10, hi_ver - 2)}/worker01:{'4' * d_len}#{'bc' * (hex_len // 2)}",
            f"{envs[1]}-v12/m_a_x_88:{'9' * d_len}#{'dead'[:hex_len].ljust(hex_len, '0')}",
            f"{envs[2]}-v10/q12:{'3' * d_len}#{'beef'[:hex_len].ljust(hex_len, 'e')}",
        ]
        negatives = [
            f"BAD-v10/abc:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[0]}-v09/abc:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[0]}-v{hi_ver + 1}/abc:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[1]}-v10/9abc:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[1]}-v10/ab:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[1]}-v10/abcdefgh9:{'1' * d_len}#{'a0' * (hex_len // 2)}",
            f"{envs[2]}-v11/abc:{'1' * (d_len - 1)}#{'a0' * (hex_len // 2)}",
            f"{envs[2]}-v11/abc:{'1' * d_len}#{'A0' * (hex_len // 2)}",
        ]
        prompt_text = (
            f"Write a single-line Python `re.fullmatch` regular expression (at most 140 characters) for release build tags:\n"
            f"1. Prefix is one of `{', '.join(envs)}`, followed by `-v` and a two-digit integer version between `10` and `{hi_ver}` inclusive (no leading whitespace).\n"
            f"2. Followed by `/` and a component identifier of length 3 to 8 characters starting with a lowercase ASCII letter `[a-z]` and continuing with `[a-z0-9_]`.\n"
            f"3. Followed by `:` and exactly `{d_len}` ASCII digits `[0-9]`.\n"
            f"4. Followed by `#` and exactly `{hex_len}` lowercase hexadecimal characters `[0-9a-f]`.\n\n"
            f"Must match all of: `{positives[:3]}` and reject `{negatives[:4]}`.\n"
            f"Return only the raw regular expression inside a ```regex``` block."
        )
    else:
        zones = rng.choice((("NA", "EU", "AP"), ("ALPHA", "SIGMA", "OMEGA"), ("TIER1", "TIER2", "TIER3")))
        port_hi = rng.choice((84, 88, 94))
        p_tens, p_ones = divmod(port_hi, 10)
        port_re = rf"(?:8[0-{p_ones}])" if p_tens == 8 else rf"(?:8\d|9[0-{p_ones}])"
        tok_len = rng.choice((5, 7))
        witness_pat = (
            rf"\[(?:{'|'.join(zones)})\]@[A-Z]{{2}}\d{{2}}->p{port_re}80/(?:tcp|udp)\?[A-Za-z0-9-]{{{tok_len}}}"
        )
        positives = [
            f"[{zones[0]}]@AB12->p8080/tcp?{'Az09-'[:tok_len].ljust(tok_len, 'x')}",
            f"[{zones[1]}]@ZX90->p{port_hi}80/udp?{'K7-mQ2p'[:tok_len]}",
            f"[{zones[2]}]@QQ00->p8180/tcp?{'1234567'[:tok_len]}",
            f"[{zones[0]}]@MN45->p{port_hi - 1}80/udp?{'a-b-c-d'[:tok_len]}",
            f"[{zones[1]}]@CD34->p8280/tcp?{'Zz99Aa1'[:tok_len]}",
            f"[{zones[2]}]@EF78->p8080/udp?{'0-0-0-0'[:tok_len]}",
        ]
        negatives = [
            f"{zones[0]}@AB12->p8080/tcp?{'1234567'[:tok_len]}",
            f"[OTHER]@AB12->p8080/tcp?{'1234567'[:tok_len]}",
            f"[{zones[0]}]@Ab12->p8080/tcp?{'1234567'[:tok_len]}",
            f"[{zones[0]}]@AB123->p8080/tcp?{'1234567'[:tok_len]}",
            f"[{zones[1]}]@AB12->p7980/tcp?{'1234567'[:tok_len]}",
            f"[{zones[1]}]@AB12->p{port_hi + 1}80/tcp?{'1234567'[:tok_len]}",
            f"[{zones[2]}]@AB12->p8080/icmp?{'1234567'[:tok_len]}",
            f"[{zones[2]}]@AB12->p8080/tcp?{'12345678'[: tok_len - 1]}",
        ]
        prompt_text = (
            f"Construct a single-line Python `re.fullmatch` pattern (`<= 140` chars) validating endpoint route descriptors:\n"
            f"- Bracketed zone `[{zones[0]}]`, `[{zones[1]}]`, or `[{zones[2]}]`, then `@`, then exactly 2 uppercase ASCII letters `[A-Z]` and 2 digits `[0-9]`.\n"
            f"- Literal `->p`, a two-digit prefix from `80` through `{port_hi}` inclusive followed immediately by `80` (forming ports `8080`..`{port_hi}80` stepping by 100), then `/tcp` or `/udp`.\n"
            f"- Literal `?` followed by an exact `{tok_len}`-character token drawn from `[A-Za-z0-9-]`.\n\n"
            f"Sample valid strings: `{positives[:3]}`. Sample invalid strings: `{negatives[:4]}`.\n"
            f"Provide only the regex pattern inside a ```regex``` block."
        )

    item = {
        "id": f"{'eval' if is_eval else 'train'}_rx_{idx:04d}",
        "split": "id_spec" if is_eval else "train",
        "family": "regex_protocol_validator",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": {"max_length": 140, "positives": positives, "negatives": negatives},
    }
    return item, f"```regex\n{witness_pat}\n```"


def _make_ood_dag_item(rng: random.Random, idx: int) -> tuple[dict[str, Any], str]:
    n_jobs = rng.choice((6, 7))
    n_workers = rng.choice((2, 3))
    handoff = rng.randint(1, 3)
    job_ids = [f"J{i + 1}" for i in range(n_jobs)]

    # Build random DAG and construct a valid greedy list schedule to pin a tight feasible deadline & memory cap.
    jobs = []
    for i, jid in enumerate(job_ids):
        possible_preds = job_ids[:i]
        k_deps = 0 if i == 0 else rng.randint(1, min(2, len(possible_preds)))
        deps = sorted(rng.sample(possible_preds, k_deps)) if k_deps else []
        jobs.append(
            {
                "id": jid,
                "duration": rng.randint(3, 9),
                "mem_gb": rng.randint(4, 14),
                "deps": deps,
            }
        )

    worker_free = [0] * n_workers
    start_by_id: dict[str, int] = {}
    worker_by_id: dict[str, int] = {}
    mem_timeline: dict[int, int] = {}
    soft_mem_cap = max(j["mem_gb"] for j in jobs) + rng.randint(8, 16)

    for j in jobs:
        dep_ready = max(
            (start_by_id[p] + next(x["duration"] for x in jobs if x["id"] == p) + handoff for p in j["deps"]),
            default=0,
        )
        best = None
        for w in range(n_workers):
            t = max(dep_ready, worker_free[w])
            while any(mem_timeline.get(tau, 0) + j["mem_gb"] > soft_mem_cap for tau in range(t, t + j["duration"])):
                t += 1
            if best is None or t < best[0]:
                best = (t, w)
        assert best is not None
        t_start, w_idx = best
        start_by_id[j["id"]] = t_start
        worker_by_id[j["id"]] = w_idx + 1
        worker_free[w_idx] = t_start + j["duration"]
        for tau in range(t_start, t_start + j["duration"]):
            mem_timeline[tau] = mem_timeline.get(tau, 0) + j["mem_gb"]

    witness_makespan = max(start_by_id[j["id"]] + j["duration"] for j in jobs)
    peak_mem = max(mem_timeline.values()) + rng.choice((0, 2))
    deadline = witness_makespan + rng.choice((0, 1, 2))

    job_lines = "\n".join(
        f"  - {j['id']}: duration={j['duration']} min, mem_gb={j['mem_gb']}, deps={j['deps']}" for j in jobs
    )
    prompt_text = (
        f"Schedule this {n_jobs}-job DAG across `{n_workers}` identical workers (`1..{n_workers}`) in discrete integer minutes (`start >= 0`):\n"
        f"{job_lines}\n\n"
        f"Constraints:\n"
        f"1. Output JSON with exact root keys `makespan` (int) and `schedule` (list of `{n_jobs}` objects with exact keys `id`, `worker`, `start`).\n"
        f"2. For every dependency `u` in `deps` of `v`, `start[v] >= start[u] + duration[u] + {handoff}` (mandatory `{handoff}`-minute handoff).\n"
        f"3. No single worker may execute two jobs whose `[start, start + duration)` intervals overlap.\n"
        f"4. At every minute `t`, the sum of `mem_gb` across all concurrently running jobs must be `<= {peak_mem}` GiB.\n"
        f"5. `makespan` must equal `max(start[j] + duration[j])` and satisfy `makespan <= {deadline}`.\n\n"
        f"Respond with the JSON schedule inside a ```json``` block."
    )
    witness_obj = {
        "makespan": witness_makespan,
        "schedule": [{"id": j["id"], "worker": worker_by_id[j["id"]], "start": start_by_id[j["id"]]} for j in jobs],
    }
    item = {
        "id": f"eval_ood_dag_{idx:04d}",
        "split": "ood_spec",
        "family": "dag_makespan_schedule_json",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": {
            "num_workers": n_workers,
            "handoff": handoff,
            "peak_mem_gb": peak_mem,
            "deadline": deadline,
            "jobs": jobs,
        },
    }
    return item, f"```json\n{json.dumps(witness_obj, indent=2)}\n```"


def _make_ood_rbac_item(rng: random.Random, idx: int) -> tuple[dict[str, Any], str]:
    role_sets = [
        ("viewer", "analyst", "operator", "auditor", "release_mgr"),
        ("reader", "triage", "responder", "compliance", "controller"),
        ("guest", "curators", "publisher", "inspector", "governor"),
    ]
    roles = list(rng.choice(role_sets))
    perms = [
        f"perm:{p}"
        for p in (
            "read_meta",
            "query_logs",
            "export_csv",
            "restart_pod",
            "rotate_key",
            "approve_prod",
            "purge_pii",
            "seal_audit",
        )
    ]

    # Construct clean inheritance DAG + minimal direct grants so inheritance is *required* to fit the grant budget!
    # r0 <- r1 <- r2, r0 <- r3, r4 standalone+r1
    witness_roles = {
        roles[0]: {"inherits": [], "grants": [perms[0], perms[1]]},
        roles[1]: {"inherits": [roles[0]], "grants": [perms[2]]},
        roles[2]: {"inherits": [roles[1]], "grants": [perms[3], perms[4]]},
        roles[3]: {"inherits": [roles[0]], "grants": [perms[7]]},
        roles[4]: {"inherits": [roles[1]], "grants": [perms[5]]},
    }
    eff = {
        roles[0]: {perms[0], perms[1]},
        roles[1]: {perms[0], perms[1], perms[2]},
        roles[2]: {perms[0], perms[1], perms[2], perms[3], perms[4]},
        roles[3]: {perms[0], perms[1], perms[7]},
        roles[4]: {perms[0], perms[1], perms[2], perms[5]},
    }
    required = [
        [roles[0], perms[0]],
        [roles[1], perms[1]],
        [roles[1], perms[2]],
        [roles[2], perms[0]],
        [roles[2], perms[3]],
        [roles[2], perms[4]],
        [roles[3], perms[0]],
        [roles[3], perms[7]],
        [roles[4], perms[1]],
        [roles[4], perms[2]],
        [roles[4], perms[5]],
    ]
    rng.shuffle(required)
    forbidden = [
        [roles[0], perms[2]],
        [roles[0], perms[3]],
        [roles[1], perms[3]],
        [roles[1], perms[5]],
        [roles[1], perms[7]],
        [roles[2], perms[5]],
        [roles[2], perms[7]],
        [roles[3], perms[2]],
        [roles[4], perms[3]],
        [roles[4], perms[7]],
        [roles[2], perms[6]],
    ]
    for r, p in required:
        assert p in eff[r]
    for r, p in forbidden:
        assert p not in eff[r]

    # Notice: 11 required (role, perm) pairs, yet max_total_direct_grants = 7! So flat grants WITHOUT inheritance FAIL budget!
    prompt_text = (
        f"Design a least-privilege RBAC JSON policy over roles `{roles}` and permission universe `{perms}`:\n"
        f'1. Root JSON object has sole key `roles`, mapping every role in `{roles}` to `{{"inherits": [...], "grants": [...]}}`.\n'
        f"2. `inherits` must form a directed acyclic graph (DAG); a role's effective permissions are its `grants` union the effective permissions of its inherited roles.\n"
        f"3. Every required `(role, permission)` pair below MUST hold in effective permissions:\n"
        f"   `{required}`\n"
        f"4. Every forbidden `(role, permission)` pair below MUST NOT hold in effective permissions (even transitively!):\n"
        f"   `{forbidden}`\n"
        f"5. Cardinality budget: each role may declare at most `2` direct `grants`, and the sum of `len(grants)` across all 5 roles must be `<= 7` (so shared permissions must use safe inheritance without leaking forbidden permissions).\n\n"
        f"Return only the JSON policy inside a ```json``` block."
    )
    spec = {
        "roles": roles,
        "universe": perms,
        "required_access": required,
        "forbidden_access": forbidden,
        "max_direct_grants_per_role": 2,
        "max_total_direct_grants": 7,
    }
    item = {
        "id": f"eval_ood_rbac_{idx:04d}",
        "split": "ood_spec",
        "family": "rbac_policy_matrix_json",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": spec,
    }
    return item, f"```json\n{json.dumps({'roles': witness_roles}, indent=2)}\n```"


def _make_general_math_item(rng: random.Random, idx: int, *, is_eval: bool) -> tuple[dict[str, Any], str]:
    if not is_eval:
        # Modular linear recurrence + CRT / divisor sum
        a = rng.randint(3, 9)
        b = rng.randint(2, 7)
        x0 = rng.randint(1, 11)
        x1 = rng.randint(2, 13)
        mod = rng.choice((997, 1009, 1013, 1021))
        n_steps = rng.randint(12, 18)
        prev2, prev1 = x0, x1
        acc = x0 + x1
        for _ in range(2, n_steps + 1):
            nxt = (a * prev1 + b * prev2 + 5) % mod
            acc += nxt
            prev2, prev1 = prev1, nxt
        ans = acc
        prompt_text = (
            f"Let $x_0 = {x0}$, $x_1 = {x1}$, and for $k \\ge 2$ define "
            f"$x_k = ({a} x_{{k-1}} + {b} x_{{k-2}} + 5) \\bmod {mod}$. "
            f"Compute the exact integer sum $\\sum_{{k=0}}^{{{n_steps}}} x_k$.\n"
            f'Return only `{{"answer": <int>}}` inside a ```json``` block.'
        )
    else:
        # Committee combinatorics with inclusion-exclusion constraint
        n_eng = rng.randint(7, 11)
        n_sec = rng.randint(5, 8)
        k_pick = rng.randint(4, 6)
        # Choose k_pick people from (n_eng + n_sec) with at least 2 from each group and 1 incompatible pair (e1, s1) not both chosen
        total_valid = 0
        for e_cnt in range(2, k_pick - 1):
            s_cnt = k_pick - e_cnt
            if s_cnt >= 2 and e_cnt <= n_eng and s_cnt <= n_sec:
                ways = math.comb(n_eng, e_cnt) * math.comb(n_sec, s_cnt)
                both_bad = (
                    math.comb(n_eng - 1, e_cnt - 1) * math.comb(n_sec - 1, s_cnt - 1)
                    if (e_cnt - 1 >= 1 and s_cnt - 1 >= 1)
                    else 0
                )
                # Wait: even when e_cnt == 2 or s_cnt == 2, choosing e1 leaves e_cnt-1 >= 1 from remaining n_eng-1!
                both_bad = math.comb(n_eng - 1, e_cnt - 1) * math.comb(n_sec - 1, s_cnt - 1)
                total_valid += ways - both_bad
        ans = total_valid
        prompt_text = (
            f"A review panel of `{k_pick}` members is selected from `{n_eng}` systems engineers and `{n_sec}` security auditors. "
            f"The panel must include at least `2` systems engineers and at least `2` security auditors, and one specific engineer "
            f"and one specific auditor cannot serve together on the panel. How many distinct valid panels exist?\n"
            f'Respond with `{{"answer": <int>}}` inside a ```json``` block.'
        )

    item = {
        "id": f"{'eval' if is_eval else 'train'}_math_{idx:04d}",
        "split": "general_anchor" if is_eval else "train",
        "family": "general_math_anchor",
        "prompt": [{"role": "user", "content": prompt_text}],
        "verifier_spec": {"expected_answer": int(ans)},
    }
    return item, f"```json\n{json.dumps({'answer': int(ans)})}\n```"


def word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if t]
    if len(toks) < n:
        return {tuple(toks)}
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit_no_overlap(
    train_items: list[dict[str, Any]], eval_items: list[dict[str, Any]], max_jaccard: float = 0.30
) -> dict[str, Any]:
    train_norm = set()
    train_grams = []
    for it in train_items:
        txt = it["prompt"][0]["content"]
        norm = "".join(ch.lower() for ch in txt if ch.isalnum())
        train_norm.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        train_grams.append((it["id"], word_ngrams(txt, 5)))

    exact_dups = 0
    worst_jaccard = 0.0
    worst_pair = ("", "")
    for eit in eval_items:
        etxt = eit["prompt"][0]["content"]
        enorm = "".join(ch.lower() for ch in etxt if ch.isalnum())
        if hashlib.sha256(enorm.encode("utf-8")).hexdigest() in train_norm:
            exact_dups += 1
        eg = word_ngrams(etxt, 5)
        for tid, tg in train_grams:
            inter = len(eg & tg)
            if inter == 0:
                continue
            jac = inter / len(eg | tg)
            if jac > worst_jaccard:
                worst_jaccard = jac
                worst_pair = (tid, eit["id"])

    if exact_dups > 0 or worst_jaccard > max_jaccard:
        raise RuntimeError(
            f"Train-eval overlap gate failed: exact_dups={exact_dups}, worst_5gram_jaccard={worst_jaccard:.4f} on {worst_pair}"
        )
    return {
        "train_count": len(train_items),
        "eval_count": len(eval_items),
        "exact_duplicates": exact_dups,
        "max_5gram_jaccard": round(worst_jaccard, 6),
        "max_pair": list(worst_pair),
        "threshold": max_jaccard,
    }


def build_all(out_dir: Path, seed: int = 20261205) -> dict[str, Any]:
    rng_train = random.Random(seed)
    rng_eval = random.Random(seed + 99991)

    train_items: list[dict[str, Any]] = []
    # 640 training prompts: 140 fleet + 140 sqlite + 130 python + 130 regex + 100 general math anchor
    specs_train = [
        (_make_fleet_item, 140),
        (_make_sqlite_item, 140),
        (_make_python_item, 130),
        (_make_regex_item, 130),
        (_make_general_math_item, 100),
    ]
    for fn, count in specs_train:
        for i in range(count):
            item, witness = fn(rng_train, i, is_eval=False)
            ver = verify_item(item, witness)
            if ver["strict_pass"] != 1:
                raise RuntimeError(f"Witness verification failed on {item['id']}: {ver}")
            bad = verify_item(item, "invalid_counterexample_output")
            if bad["strict_pass"] != 0:
                raise RuntimeError(f"Negative counterexample unexpectedly passed on {item['id']}")
            item["reasoning_effort"] = "medium"
            train_items.append(item)
    rng_train.shuffle(train_items)

    eval_items: list[dict[str, Any]] = []
    # 120 ID unseen parameterizations (30 x 4) + 80 OOD unseen families (40 x 2) + 40 general anchor = 240 eval items
    for fn, count in (
        (_make_fleet_item, 30),
        (_make_sqlite_item, 30),
        (_make_python_item, 30),
        (_make_regex_item, 30),
    ):
        for i in range(count):
            item, witness = fn(rng_eval, 5000 + i, is_eval=True)
            ver = verify_item(item, witness)
            if ver["strict_pass"] != 1:
                raise RuntimeError(f"Eval witness verification failed on {item['id']}: {ver}")
            item["reasoning_effort"] = "medium"
            eval_items.append(item)
    for i in range(40):
        item, witness = _make_ood_dag_item(rng_eval, 6000 + i)
        ver = verify_item(item, witness)
        if ver["strict_pass"] != 1:
            raise RuntimeError(f"OOD DAG witness failed on {item['id']}: {ver}")
        item["reasoning_effort"] = "medium"
        eval_items.append(item)
    for i in range(40):
        item, witness = _make_ood_rbac_item(rng_eval, 7000 + i)
        ver = verify_item(item, witness)
        if ver["strict_pass"] != 1:
            raise RuntimeError(f"OOD RBAC witness failed on {item['id']}: {ver}")
        item["reasoning_effort"] = "medium"
        eval_items.append(item)
    for i in range(40):
        item, witness = _make_general_math_item(rng_eval, 8000 + i, is_eval=True)
        ver = verify_item(item, witness)
        if ver["strict_pass"] != 1:
            raise RuntimeError(f"Eval math witness failed on {item['id']}: {ver}")
        item["reasoning_effort"] = "medium"
        eval_items.append(item)

    overlap_report = audit_no_overlap(train_items, eval_items, max_jaccard=0.30)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_prompts.jsonl"
    eval_path = out_dir / "eval_benchmark.jsonl"
    audit_path = out_dir / "overlap_audit.json"

    train_path.write_text("\n".join(json.dumps(x) for x in train_items) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(x) for x in eval_items) + "\n", encoding="utf-8")
    audit_path.write_text(json.dumps(overlap_report, indent=2) + "\n", encoding="utf-8")
    return overlap_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Glimmer-SpecVerify train prompts and held-out eval benchmark."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/glimmer_specverify_data"))
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    rep = build_all(args.out_dir, seed=args.seed)
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
