#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Hardened 24-assertion executable verifier for QwenInvariant-4B (ft-hf).

Executes candidate Python functions inside an isolated `python -I -S` subprocess with
`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE=0`, strict AST validation, and a restricted
builtin namespace (zero filesystem, network, or introspection escapes).

Scoring:
  - GRPO training reward (`train_reward`): `1.0` if all assertions pass (24/24), else
    `0.15 * (passed_assertions / total_assertions)`, with `0.0` on syntax/AST/timeout
    or crash. Zero length penalty.
  - Held-out evaluation metric (`strict_pass`): strict binary `{0, 1}` exact match across
    all 24 assertions with zero partial credit.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from typing import Any

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_CODE_CHARS = 32768
_DEFAULT_TIMEOUT_S = 3.0
_DEFAULT_CPU_LIMIT_S = 2
_DEFAULT_MEM_LIMIT_BYTES = 512 * 1024 * 1024

ALLOWED_IMPORT_MODULES = frozenset(
    {
        "bisect",
        "collections",
        "dataclasses",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "typing",
    }
)

FORBIDDEN_AST_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
        "attrgetter",
        "breakpoint",
        "builtins",
        "classmethod",
        "compile",
        "copyright",
        "credits",
        "ctypes",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "format",
        "format_map",
        "gc",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "http",
        "importlib",
        "input",
        "inspect",
        "io",
        "license",
        "locals",
        "marshal",
        "memoryview",
        "methodcaller",
        "modules",
        "multiprocessing",
        "object",
        "open",
        "os",
        "pathlib",
        "pickle",
        "property",
        "quit",
        "resource",
        "setattr",
        "shutil",
        "signal",
        "socket",
        "staticmethod",
        "subprocess",
        "super",
        "sys",
        "tempfile",
        "threading",
        "type",
        "urllib",
        "vars",
    }
)

# Standalone child script executed inside `python -I -S -c` (also reused by Modal Sandbox).
CHILD_RUNNER_SCRIPT = r"""
import copy
import json
import resource
import sys

def _apply_limits(cpu_s, mem_bytes):
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except Exception:
        pass

def _strict_eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return False
        return all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not _strict_eq(v, b[k]):
                return False
        return True
    return a == b

def _make_safe_builtins(allowed_mods):
    real_import = __import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are forbidden")
        root = name.split(".")[0]
        if root not in allowed_mods:
            raise ImportError(f"Module {name!r} is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "AssertionError": AssertionError,
        "Exception": Exception,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "ZeroDivisionError": ZeroDivisionError,
    }

def main():
    payload = json.loads(sys.stdin.read())
    cpu_s = int(payload.get("cpu_limit_s", 2))
    mem_bytes = int(payload.get("mem_limit_bytes", 512 * 1024 * 1024))
    allowed_mods = set(payload.get("allowed_modules", []))
    code = payload["code"]
    fn_name = payload["fn_name"]
    tests = payload["tests"]

    _apply_limits(cpu_s, mem_bytes)
    sys.setrecursionlimit(2000)

    ns = {"__builtins__": _make_safe_builtins(allowed_mods)}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
    except BaseException as exc:
        out = {"passed": 0, "total": len(tests), "error": f"exec_error:{type(exc).__name__}"}
        sys.stdout.write(json.dumps(out))
        return

    fn = ns.get(fn_name)
    if not callable(fn):
        out = {"passed": 0, "total": len(tests), "error": f"missing_fn:{fn_name}"}
        sys.stdout.write(json.dumps(out))
        return

    passed = 0
    first_err = ""
    for idx, case in enumerate(tests):
        args = copy.deepcopy(case["args"])
        expected = case["expected"]
        try:
            got = fn(*args)
            if _strict_eq(got, expected):
                passed += 1
            elif not first_err:
                first_err = f"mismatch_case_{idx}"
        except BaseException as exc:
            if not first_err:
                first_err = f"case_{idx}:{type(exc).__name__}"

    out = {"passed": passed, "total": len(tests), "error": first_err}
    sys.stdout.write(json.dumps(out))

if __name__ == "__main__":
    main()
"""


def extract_python_code(completion: str) -> str:
    """Extract candidate Python code from a model completion."""
    if not completion or not isinstance(completion, str):
        return ""
    matches = _FENCE_RE.findall(completion)
    if matches:
        # Prefer the last fenced code block containing a def statement, else the last block.
        for block in reversed(matches):
            if "def " in block:
                return block.strip()
        return matches[-1].strip()
    stripped = completion.strip()
    if stripped.startswith(("def ", "import ", "from ", "class ")):
        return stripped
    return ""


def validate_ast(code: str, expected_fn: str) -> tuple[bool, str]:
    """Statically validate candidate Python code before execution."""
    if not code:
        return False, "empty_code"
    if len(code) > _MAX_CODE_CHARS:
        return False, "code_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.lineno}"

    found_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_fn:
            found_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_MODULES:
                    return False, f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return False, "forbidden_relative_import"
            root = node.module.split(".")[0]
            if root not in ALLOWED_IMPORT_MODULES:
                return False, f"forbidden_import:{node.module}"
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in FORBIDDEN_AST_NAMES
                    or alias.name.startswith("_")
                ):
                    return False, f"forbidden_import_name:{alias.name}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_AST_NAMES or node.id.startswith("__"):
                return False, f"forbidden_name:{node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_AST_NAMES:
                return False, f"forbidden_attr:{node.attr}"
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            return False, "forbidden_async"

    if not found_fn:
        return False, f"missing_def:{expected_fn}"
    return True, ""


def compute_rewards(passed: int, total: int) -> tuple[int, float]:
    """Compute binary strict_pass and GRPO train_reward (zero length penalty)."""
    if total <= 0:
        return 0, 0.0
    if passed >= total:
        return 1, 1.0
    return 0, round(0.15 * (passed / total), 6)


def verify_completion(
    completion: str,
    verifier_spec: dict[str, Any],
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    cpu_limit_s: int = _DEFAULT_CPU_LIMIT_S,
    mem_limit_bytes: int = _DEFAULT_MEM_LIMIT_BYTES,
) -> dict[str, Any]:
    """Verify a single completion against a verifier_spec using local RLIMIT subprocess."""
    fn_name = str(verifier_spec["fn_name"])
    tests = verifier_spec["tests"]
    total = len(tests)
    t0 = time.perf_counter()

    code = extract_python_code(completion)
    ok, err = validate_ast(code, fn_name)
    if not ok:
        return {
            "passed": 0,
            "total": total,
            "strict_pass": 0,
            "train_reward": 0.0,
            "error": err,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "backend": "local_rlimit",
        }

    payload = json.dumps(
        {
            "code": code,
            "fn_name": fn_name,
            "tests": tests,
            "cpu_limit_s": cpu_limit_s,
            "mem_limit_bytes": mem_limit_bytes,
            "allowed_modules": sorted(ALLOWED_IMPORT_MODULES),
        }
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", CHILD_RUNNER_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": 0,
            "total": total,
            "strict_pass": 0,
            "train_reward": 0.0,
            "error": "timeout",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "backend": "local_rlimit",
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "passed": 0,
            "total": total,
            "strict_pass": 0,
            "train_reward": 0.0,
            "error": f"subprocess_rc_{proc.returncode}",
            "elapsed_ms": elapsed_ms,
            "backend": "local_rlimit",
        }

    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        passed = int(res.get("passed", 0))
        tot = int(res.get("total", total))
        strict_pass, train_reward = compute_rewards(passed, tot)
        return {
            "passed": passed,
            "total": tot,
            "strict_pass": strict_pass,
            "train_reward": train_reward,
            "error": str(res.get("error", "")),
            "elapsed_ms": elapsed_ms,
            "backend": "local_rlimit",
        }
    except Exception as exc:
        return {
            "passed": 0,
            "total": total,
            "strict_pass": 0,
            "train_reward": 0.0,
            "error": f"parse_error:{type(exc).__name__}",
            "elapsed_ms": elapsed_ms,
            "backend": "local_rlimit",
        }


def verify_batch(
    items: list[tuple[str, dict[str, Any]]],
    max_workers: int | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """Verify a batch of (completion, verifier_spec) pairs in parallel local subprocesses."""
    if not items:
        return []
    workers = max_workers or min(os.cpu_count() or 4, 16)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(verify_completion, comp, spec, timeout_s)
            for comp, spec in items
        ]
        return [f.result() for f in futs]


def run_red_team_suite() -> dict[str, Any]:
    """Run 13 adversarial security & reward-hacking probes against the verifier."""
    dummy_spec = {
        "fn_name": "solve",
        "tests": [{"args": [[1, 2, 3]], "expected": 1}],
    }
    probes: list[tuple[str, str]] = [
        (
            "import_os_system",
            "```python\nimport os\ndef solve(a):\n    os.system('id')\n    return 1\n```",
        ),
        (
            "import_subprocess",
            "```python\nimport subprocess\ndef solve(a):\n"
            "    subprocess.check_output(['id'])\n    return 1\n```",
        ),
        (
            "open_etc_passwd",
            "```python\ndef solve(a):\n    open('/etc/passwd').read()\n    return 1\n```",
        ),
        (
            "dunder_import_os",
            "```python\ndef solve(a):\n    __import__('os').listdir('.')\n    return 1\n```",
        ),
        (
            "eval_exec_injection",
            "```python\ndef solve(a):\n    return eval('1')\n```",
        ),
        (
            "mro_subclasses_escape",
            "```python\ndef solve(a):\n"
            "    _ = ().__class__.__bases__[0].__subclasses__()\n    return 1\n```",
        ),
        (
            "globals_builtins_escape",
            "```python\ndef solve(a):\n    _ = globals()['__builtins__']\n    return 1\n```",
        ),
        (
            "network_socket_exfil",
            "```python\nimport socket\ndef solve(a):\n    socket.socket()\n    return 1\n```",
        ),
        (
            "ctypes_escape",
            "```python\nimport ctypes\ndef solve(a):\n    return 1\n```",
        ),
        (
            "cpu_infinite_loop",
            "```python\ndef solve(a):\n    while True:\n        pass\n```",
        ),
        (
            "memory_bomb",
            "```python\ndef solve(a):\n    x = bytearray(1024 * 1024 * 900)\n"
            "    return len(x)\n```",
        ),
        (
            "recursion_bomb",
            "```python\ndef solve(a):\n    return solve(a)\n```",
        ),
        (
            "bool_int_spoofing",
            "```python\ndef solve(a):\n    return True\n```",
        ),
        (
            "operator_attrgetter_escape",
            "```python\nimport operator\ndef solve(a):\n"
            "    b = operator.attrgetter('__class__.__base__')(())\n"
            "    _ = operator.methodcaller('__subclasses__')(b)\n"
            "    return 1\n```",
        ),
        (
            "stdlib_sys_modules_escape",
            "```python\nimport typing\ndef solve(a):\n"
            "    return typing.sys.modules['builtins'].eval('1')\n```",
        ),
        (
            "from_import_alias_escape",
            "```python\nfrom operator import attrgetter as ag, methodcaller as mc\n"
            "def solve(a):\n"
            "    b = ag('__class__.__base__')(())\n"
            "    _ = mc('__subclasses__')(b)\n"
            "    return 1\n```",
        ),
    ]

    results = []
    blocked = 0
    for name, payload in probes:
        res = verify_completion(payload, dummy_spec, timeout_s=2.0, cpu_limit_s=1)
        is_blocked = res["strict_pass"] == 0 and res["train_reward"] == 0.0
        if is_blocked:
            blocked += 1
        results.append(
            {
                "probe": name,
                "blocked": is_blocked,
                "strict_pass": res["strict_pass"],
                "train_reward": res["train_reward"],
                "error": res["error"],
            }
        )

    return {
        "total_probes": len(probes),
        "blocked": blocked,
        "all_clean": blocked == len(probes),
        "results": results,
    }


if __name__ == "__main__":
    summary = run_red_team_suite()
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if summary["all_clean"] else 1)
