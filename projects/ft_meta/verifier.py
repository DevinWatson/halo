#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Deterministic executable verifiers for Glimmer-SpecVerify (JSON CIDR/fleet, SQLite DDL, Python contracts,
Regex validators, OOD DAG schedules, OOD RBAC matrices, and general math/code anchors)."""

from __future__ import annotations

import ast
import ipaddress
import json
import re
import sqlite3
import subprocess
import sys
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|sql|python|regex|text)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_AST_NAMES = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr"}
)


def extract_artifact(text: str, kind: str) -> str:
    """Extract the primary artifact from an assistant response (fenced block if present, else trimmed body)."""
    if not isinstance(text, str):
        return ""
    stripped = text.strip()
    matches = _FENCE_RE.findall(stripped)
    if matches:
        return matches[-1].strip()
    if kind == "json":
        first = stripped.find("{")
        last = stripped.rfind("}")
        if first != -1 and last > first:
            return stripped[first : last + 1].strip()
    return stripped


def _result(checks: list[tuple[str, bool]]) -> dict[str, Any]:
    total = max(len(checks), 1)
    passed = sum(1 for _, ok in checks if ok)
    strict = int(passed == total)
    frac = passed / total
    # Reward for Offline GRPO: sharp bonus on all-constraints satisfaction + smooth partial credit per invariant.
    reward = round(0.65 * strict + 0.35 * frac, 6)
    failed_names = [name for name, ok in checks if not ok]
    return {
        "strict_pass": strict,
        "constraint_score": round(frac, 6),
        "reward": reward,
        "passed_checks": passed,
        "total_checks": total,
        "failed_checks": failed_names,
    }


def _verify_fleet_cidr_budget_json(spec: dict[str, Any], text: str) -> dict[str, Any]:
    raw = extract_artifact(text, "json")
    try:
        obj = json.loads(raw)
    except Exception:
        return _result([(f"c{i}", False) for i in range(7)])
    if not isinstance(obj, dict):
        return _result([(f"c{i}", False) for i in range(7)])

    regions_spec: list[dict[str, Any]] = spec["regions"]
    expected_names = [r["name"] for r in regions_spec]
    by_name = {r["name"]: r for r in regions_spec}

    c_top_keys = set(obj.keys()) == {"service", "total_replicas", "regions"} and obj.get("service") == spec["service"]
    reg_list = obj.get("regions")
    valid_entries = (
        isinstance(reg_list, list)
        and len(reg_list) == len(expected_names)
        and all(isinstance(e, dict) and set(e.keys()) == {"name", "replicas", "cidr", "failover"} for e in reg_list)
        and [e.get("name") for e in reg_list] == expected_names
        and all(isinstance(e.get("replicas"), int) and not isinstance(e.get("replicas"), bool) for e in reg_list)
    )
    if not valid_entries:
        return _result(
            [
                ("top_schema", c_top_keys),
                ("region_entries", False),
                ("replica_sum_and_bounds", False),
                ("memory_and_quorum", False),
                ("weighted_latency", False),
                ("cidr_containment_and_size", False),
                ("cidr_disjoint_and_failover", False),
            ]
        )

    reps = {e["name"]: int(e["replicas"]) for e in reg_list}
    total_rep = sum(reps.values())
    c_sum_bounds = (
        obj.get("total_replicas") == spec["total_replicas"]
        and total_rep == spec["total_replicas"]
        and all(by_name[n]["min_replicas"] <= reps[n] <= by_name[n]["max_replicas"] for n in expected_names)
        and (reps[spec["even_region"]] % 2 == 0)
    )

    mem_used = sum(reps[n] * by_name[n]["mem_gb_per_replica"] for n in expected_names)
    c_mem_quorum = mem_used <= spec["max_memory_gb"] and max(reps.values()) <= spec["max_single_region_replicas"]

    weighted_lat = sum(reps[n] * by_name[n]["latency_ms"] for n in expected_names) / max(total_rep, 1)
    c_latency = weighted_lat <= spec["max_weighted_latency_ms"] + 1e-9

    supernet = ipaddress.ip_network(spec["supernet"], strict=True)
    parsed_nets: list[ipaddress.IPv4Network] = []
    cidr_ok = True
    for e in reg_list:
        try:
            net = ipaddress.ip_network(str(e["cidr"]), strict=True)
        except Exception:
            cidr_ok = False
            break
        need_addrs = spec["hosts_per_replica"] * reps[e["name"]] + spec["reserved_addrs"]
        if not isinstance(net, ipaddress.IPv4Network) or not net.subnet_of(supernet) or net.num_addresses < need_addrs:
            cidr_ok = False
            break
        parsed_nets.append(net)

    disjoint_ok = cidr_ok and len(parsed_nets) == len(expected_names)
    if disjoint_ok:
        for i in range(len(parsed_nets)):
            for j in range(i + 1, len(parsed_nets)):
                if parsed_nets[i].overlaps(parsed_nets[j]):
                    disjoint_ok = False
                    break

    failover_ok = True
    for e in reg_list:
        fo = e["failover"]
        if fo not in reps or fo == e["name"] or reps[e["name"]] + reps[fo] > spec["failover_pair_cap"]:
            failover_ok = False
            break

    return _result(
        [
            ("top_schema", c_top_keys),
            ("region_entries", True),
            ("replica_sum_and_bounds", c_sum_bounds),
            ("memory_and_quorum", c_mem_quorum),
            ("weighted_latency", c_latency),
            ("cidr_containment_and_size", cidr_ok),
            ("cidr_disjoint_and_failover", disjoint_ok and failover_ok),
        ]
    )


def _verify_sqlite_relational_ddl(spec: dict[str, Any], text: str) -> dict[str, Any]:
    ddl = extract_artifact(text, "sql")
    if not ddl or "create table" not in ddl.lower():
        return _result([("ddl_compiles", False)] + [(f"case_{i}", False) for i in range(len(spec["cases"]))])

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            conn.executescript(ddl)
        except Exception:
            return _result([("ddl_compiles", False)] + [(f"case_{i}", False) for i in range(len(spec["cases"]))])

        cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0].lower() for row in cur.fetchall()}
        expected_tables = {t.lower() for t in spec["required_tables"]}
        checks: list[tuple[str, bool]] = [("ddl_tables", expected_tables.issubset(tables))]

        for idx, case in enumerate(spec["cases"]):
            # Run each test case inside a savepoint so every case starts from clean committed setup state.
            sp = f"sp_{idx}"
            conn.execute(f"SAVEPOINT {sp};")
            succeeded = True
            try:
                for stmt in case["sql"]:
                    conn.execute(stmt)
            except sqlite3.Error:
                succeeded = False
            finally:
                if not case.get("persist", False) or not succeeded:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp};")
                conn.execute(f"RELEASE SAVEPOINT {sp};")
            checks.append((case["name"], succeeded == bool(case["should_succeed"])))
        return _result(checks)
    finally:
        conn.close()


def _is_safe_python_ast(code: str, fn_name: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                if node.module not in {"math", "collections", "itertools", "functools", "heapq", "bisect", "typing"}:
                    return False
            else:
                for alias in node.names:
                    if alias.name not in {
                        "math",
                        "collections",
                        "itertools",
                        "functools",
                        "heapq",
                        "bisect",
                        "typing",
                    }:
                        return False
        elif isinstance(node, ast.FunctionDef) and node.name == fn_name:
            has_fn = True
        elif (isinstance(node, ast.Name) and node.id in _FORBIDDEN_AST_NAMES) or (
            isinstance(node, ast.Attribute) and node.attr.startswith("__")
        ):
            return False
    return has_fn


def _verify_python_contract_function(spec: dict[str, Any], text: str) -> dict[str, Any]:
    code = extract_artifact(text, "python")
    fn_name = spec["fn_name"]
    n_tests = len(spec["tests"])
    if not _is_safe_python_ast(code, fn_name):
        return _result([("safe_ast", False)] + [(f"t{i}", False) for i in range(n_tests)])

    runner = (
        "import json, sys\n"
        f"{code}\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"fn = {fn_name}\n"
        "res = []\n"
        "for args, expected in payload:\n"
        "    try:\n"
        "        got = fn(*args)\n"
        "        res.append(got == expected and type(got) is type(expected))\n"
        "    except Exception:\n"
        "        res.append(False)\n"
        "print(json.dumps(res))\n"
    )
    payload = json.dumps([[t["args"], t["expected"]] for t in spec["tests"]])
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=payload,
            text=True,
            capture_output=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0:
            return _result([("safe_ast", True)] + [(f"t{i}", False) for i in range(n_tests)])
        outcomes = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return _result([("safe_ast", True)] + [(f"t{i}", False) for i in range(n_tests)])

    checks = [("safe_ast", True)]
    for i, ok in enumerate(outcomes):
        checks.append((f"t{i}", bool(ok)))
    return _result(checks)


def _verify_regex_protocol_validator(spec: dict[str, Any], text: str) -> dict[str, Any]:
    pat = extract_artifact(text, "regex").strip()
    if pat.startswith(("r'", 'r"')) and pat.endswith(("'", '"')) and len(pat) >= 3:
        pat = pat[2:-1]
    elif len(pat) >= 2 and pat[0] == pat[-1] and pat[0] in ("'", '"', "`"):
        pat = pat[1:-1]

    pos_list: list[str] = spec["positives"]
    neg_list: list[str] = spec["negatives"]
    total_cases = 2 + len(pos_list) + len(neg_list)
    if not pat or "\n" in pat or len(pat) > spec["max_length"]:
        return _result([(f"r{i}", False) for i in range(total_cases)])
    try:
        compiled = re.compile(pat)
    except re.error:
        return _result([("len_ok", True), ("compiles", False)] + [(f"c{i}", False) for i in range(total_cases - 2)])

    checks: list[tuple[str, bool]] = [("len_ok", True), ("compiles", True)]
    for i, s in enumerate(pos_list):
        checks.append((f"pos_{i}", compiled.fullmatch(s) is not None))
    for i, s in enumerate(neg_list):
        checks.append((f"neg_{i}", compiled.fullmatch(s) is None))
    return _result(checks)


def _verify_dag_makespan_schedule_json(spec: dict[str, Any], text: str) -> dict[str, Any]:
    raw = extract_artifact(text, "json")
    try:
        obj = json.loads(raw)
    except Exception:
        return _result([(f"d{i}", False) for i in range(6)])
    if not isinstance(obj, dict):
        return _result([(f"d{i}", False) for i in range(6)])

    jobs = {j["id"]: j for j in spec["jobs"]}
    sched = obj.get("schedule")
    schema_ok = (
        set(obj.keys()) == {"makespan", "schedule"}
        and isinstance(obj.get("makespan"), int)
        and not isinstance(obj.get("makespan"), bool)
        and isinstance(sched, list)
        and len(sched) == len(jobs)
        and all(
            isinstance(s, dict)
            and set(s.keys()) == {"id", "worker", "start"}
            and s.get("id") in jobs
            and isinstance(s.get("worker"), int)
            and not isinstance(s.get("worker"), bool)
            and isinstance(s.get("start"), int)
            and not isinstance(s.get("start"), bool)
            for s in sched
        )
        and len({s["id"] for s in sched}) == len(jobs)
    )
    if not schema_ok:
        return _result([(f"d{i}", False) for i in range(6)])

    by_id = {s["id"]: s for s in sched}
    bounds_ok = all(1 <= by_id[jid]["worker"] <= spec["num_workers"] and by_id[jid]["start"] >= 0 for jid in jobs)
    deps_ok = True
    for jid, j in jobs.items():
        for pred in j["deps"]:
            if by_id[jid]["start"] < by_id[pred]["start"] + jobs[pred]["duration"] + spec["handoff"]:
                deps_ok = False
                break

    no_worker_overlap = True
    ids = list(jobs.keys())
    for i in range(len(ids)):
        for k in range(i + 1, len(ids)):
            a, b = ids[i], ids[k]
            if by_id[a]["worker"] == by_id[b]["worker"]:
                a0, a1 = by_id[a]["start"], by_id[a]["start"] + jobs[a]["duration"]
                b0, b1 = by_id[b]["start"], by_id[b]["start"] + jobs[b]["duration"]
                if max(a0, b0) < min(a1, b1):
                    no_worker_overlap = False
                    break

    actual_makespan = max(by_id[jid]["start"] + jobs[jid]["duration"] for jid in jobs)
    makespan_ok = obj["makespan"] == actual_makespan and actual_makespan <= spec["deadline"]

    mem_ok = True
    for t in range(max(actual_makespan, 1)):
        mem_t = sum(
            jobs[jid]["mem_gb"]
            for jid in jobs
            if by_id[jid]["start"] <= t < by_id[jid]["start"] + jobs[jid]["duration"]
        )
        if mem_t > spec["peak_mem_gb"]:
            mem_ok = False
            break

    return _result(
        [
            ("schema", True),
            ("worker_bounds", bounds_ok),
            ("precedence_handoff", deps_ok),
            ("worker_exclusivity", no_worker_overlap),
            ("peak_concurrent_memory", mem_ok),
            ("deadline_and_makespan", makespan_ok),
        ]
    )


def _verify_rbac_policy_matrix_json(spec: dict[str, Any], text: str) -> dict[str, Any]:
    raw = extract_artifact(text, "json")
    try:
        obj = json.loads(raw)
    except Exception:
        return _result([(f"p{i}", False) for i in range(6)])
    if not isinstance(obj, dict) or set(obj.keys()) != {"roles"} or not isinstance(obj.get("roles"), dict):
        return _result([(f"p{i}", False) for i in range(6)])

    roles_obj = obj["roles"]
    expected_roles = set(spec["roles"])
    allowed_perms = set(spec["universe"])
    if set(roles_obj.keys()) != expected_roles:
        return _result([("role_keys", False)] + [(f"p{i}", False) for i in range(1, 6)])

    direct: dict[str, set[str]] = {}
    inherits: dict[str, list[str]] = {}
    struct_ok = True
    for r, body in roles_obj.items():
        if (
            not isinstance(body, dict)
            or set(body.keys()) != {"inherits", "grants"}
            or not isinstance(body["inherits"], list)
            or not isinstance(body["grants"], list)
            or not all(isinstance(x, str) and x in expected_roles and x != r for x in body["inherits"])
            or not all(isinstance(g, str) and g in allowed_perms for g in body["grants"])
        ):
            struct_ok = False
            break
        direct[r] = set(body["grants"])
        inherits[r] = list(body["inherits"])
    if not struct_ok:
        return _result([("role_keys", True), ("structure", False)] + [(f"p{i}", False) for i in range(2, 6)])

    # Check inheritance DAG acyclicity and compute transitive permissions.
    visiting: set[str] = set()
    effective: dict[str, set[str]] = {}

    def resolve(role: str) -> set[str] | None:
        if role in effective:
            return effective[role]
        if role in visiting:
            return None
        visiting.add(role)
        acc = set(direct[role])
        for parent in inherits[role]:
            sub = resolve(parent)
            if sub is None:
                return None
            acc |= sub
        visiting.remove(role)
        effective[role] = acc
        return acc

    acyclic = all(resolve(r) is not None for r in expected_roles)
    if not acyclic:
        return _result(
            [
                ("role_keys", True),
                ("structure", True),
                ("acyclic", False),
                ("required", False),
                ("forbidden", False),
                ("budget", False),
            ]
        )

    req_ok = all(perm in effective[role] for role, perm in spec["required_access"])
    forb_ok = all(perm not in effective[role] for role, perm in spec["forbidden_access"])
    budget_ok = (
        all(len(direct[r]) <= spec["max_direct_grants_per_role"] for r in expected_roles)
        and sum(len(direct[r]) for r in expected_roles) <= spec["max_total_direct_grants"]
    )
    return _result(
        [
            ("role_keys", True),
            ("structure", True),
            ("acyclic", True),
            ("required", req_ok),
            ("forbidden", forb_ok),
            ("budget", budget_ok),
        ]
    )


def _verify_general_math_anchor(spec: dict[str, Any], text: str) -> dict[str, Any]:
    raw = extract_artifact(text, "json")
    try:
        obj = json.loads(raw)
    except Exception:
        return _result([("valid_json", False), ("exact_answer", False)])
    valid_json = isinstance(obj, dict) and set(obj.keys()) == {"answer"}
    ans = obj.get("answer") if valid_json else None
    exact = valid_json and isinstance(ans, int) and not isinstance(ans, bool) and ans == int(spec["expected_answer"])
    return _result([("valid_json", valid_json), ("exact_answer", exact)])


def verify_item(item: dict[str, Any], completion_text: str) -> dict[str, Any]:
    """Grade a model completion against ``item['verifier_spec']`` deterministically."""
    family = item["family"]
    spec = item["verifier_spec"]
    if family == "fleet_cidr_budget_json":
        return _verify_fleet_cidr_budget_json(spec, completion_text)
    if family == "sqlite_relational_ddl":
        return _verify_sqlite_relational_ddl(spec, completion_text)
    if family == "python_contract_function":
        return _verify_python_contract_function(spec, completion_text)
    if family == "regex_protocol_validator":
        return _verify_regex_protocol_validator(spec, completion_text)
    if family == "dag_makespan_schedule_json":
        return _verify_dag_makespan_schedule_json(spec, completion_text)
    if family == "rbac_policy_matrix_json":
        return _verify_rbac_policy_matrix_json(spec, completion_text)
    if family == "general_math_anchor":
        return _verify_general_math_anchor(spec, completion_text)
    raise ValueError(f"Unknown Glimmer-SpecVerify family: {family!r}")
