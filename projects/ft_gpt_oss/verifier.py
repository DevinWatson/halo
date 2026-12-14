#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Hardened 32-vector executable verifier for SiliconBit-Bench (ft-gpt-oss).

Executes candidate Python functions inside an isolated `python -I` subprocess with
`RLIMIT_CPU=1s`, `RLIMIT_AS=512MB`, `RLIMIT_FSIZE=0`, strict AST validation, and a
restricted builtin namespace (zero filesystem/network/introspection escapes).

Scoring:
  - GRPO training rollout reward (`train_reward`): `1.0` if all `32/32` test vectors pass,
    else `[0.0, 0.15]` bitwise popcount tie-breaking (`0.15 * matching_bits / (32 * total)`),
    with `0.0` on syntax/timeout/exception so hard prompts avoid dead zero-variance groups.
  - Held-out evaluation metric (`strict_pass`): 100% strict binary exact-match `{0, 1}`
    across all 32 vectors with zero partial credit.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from typing import Any

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_CODE_CHARS = 32768
_SUBPROCESS_TIMEOUT_S = 2.0

_ALLOWED_IMPORT_MODULES = frozenset(
    {
        "bisect",
        "collections",
        "functools",
        "heapq",
        "itertools",
        "math",
        "typing",
    }
)

_FORBIDDEN_AST_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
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
        "gc",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "importlib",
        "input",
        "inspect",
        "json",
        "license",
        "locals",
        "memoryview",
        "object",
        "open",
        "os",
        "property",
        "quit",
        "resource",
        "setattr",
        "socket",
        "staticmethod",
        "subprocess",
        "super",
        "sys",
        "traceback",
        "type",
        "vars",
    }
)

_FORBIDDEN_AST_ATTRS = frozenset(
    {
        "ForwardRef",
        "_sys",
        "ag_await",
        "ag_code",
        "ag_frame",
        "builtins",
        "co_code",
        "co_consts",
        "co_names",
        "co_varnames",
        "copyreg",
        "cr_await",
        "cr_code",
        "cr_frame",
        "cr_origin",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "f_trace",
        "format",
        "format_map",
        "get_type_hints",
        "gi_code",
        "gi_frame",
        "gi_yieldfrom",
        "modules",
        "operator",
        "os",
        "sys",
        "tb_frame",
        "tb_next",
        "types",
    }
)

_FORBIDDEN_AST_NODES = (
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
    ast.With,
)

_PYTHON_SANDBOX_RUNNER = """
import contextlib
import io
import json
import sys
import types as _types

try:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

ALLOWED_MODS = frozenset({"bisect", "collections", "functools", "heapq", "itertools", "math", "typing"})
BLOCKED_MOD_ATTRS = frozenset({"ForwardRef", "get_type_hints"})
_SAFE_MOD_CACHE = {}


def _safe_module(name):
    if name not in _SAFE_MOD_CACHE:
        mod = __import__(name, None, None, (), 0)
        ns = {
            k: v
            for k, v in vars(mod).items()
            if not k.startswith("_") and k not in BLOCKED_MOD_ATTRS and not isinstance(v, _types.ModuleType)
        }
        _SAFE_MOD_CACHE[name] = _types.SimpleNamespace(**ns)
    return _SAFE_MOD_CACHE[name]


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in ALLOWED_MODS:
        raise ImportError(f"Blocked import: {name!r}")
    proxy = _safe_module(name)
    if fromlist:
        for item in fromlist:
            if not isinstance(item, str) or item == "*" or item.startswith("_") or not hasattr(proxy, item):
                raise ImportError(f"Blocked from-import: {name}.{item!r}")
    return proxy


def _strict_equal(got, expected):
    if type(got) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(got) == len(expected) and all(_strict_equal(a, b) for a, b in zip(got, expected))
    if isinstance(expected, dict):
        if len(got) != len(expected):
            return False
        for k, v in expected.items():
            if k not in got or not _strict_equal(got[k], v):
                return False
        return True
    return got == expected


def _bit_match_32(got, expected):
    if isinstance(got, bool) or isinstance(expected, bool):
        return 32 if (type(got) is type(expected) and got == expected) else 0
    if isinstance(got, int) and isinstance(expected, int):
        return (~(int(got) ^ int(expected)) & 0xFFFFFFFF).bit_count()
    if isinstance(got, list) and isinstance(expected, list) and expected:
        n = min(len(got), len(expected))
        if n == 0:
            return 0
        total_bits = sum(_bit_match_32(got[i], expected[i]) for i in range(n))
        return int(round(total_bits / max(len(got), len(expected))))
    if isinstance(got, dict) and isinstance(expected, dict) and expected:
        common = [k for k in expected if k in got]
        if not common:
            return 0
        total_bits = sum(_bit_match_32(got[k], expected[k]) for k in common)
        return int(round(total_bits / max(len(got), len(expected))))
    return 32 if _strict_equal(got, expected) else 0


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "ascii": ascii,
    "bin": bin,
    "bool": bool,
    "bytearray": bytearray,
    "bytes": bytes,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hash": hash,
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
    "ArithmeticError": ArithmeticError,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "LookupError": LookupError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

req = json.loads(sys.stdin.read())
code = req["code"]
fn_name = req["fn_name"]
tests = req["tests"]
real_stdout = sys.stdout
ns = {"__builtins__": SAFE_BUILTINS}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    exec(compile(code, "<candidate>", "exec"), ns, ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        raise RuntimeError("target function missing")
    res = []
    for args, expected in tests:
        try:
            got = fn(*args)
            ok = bool(_strict_equal(got, expected))
            bm = 32 if ok else int(_bit_match_32(got, expected))
            res.append([ok, bm])
        except Exception:
            res.append([False, 0])
real_stdout.write(json.dumps(res) + "\\n")
real_stdout.flush()
""".strip()


def extract_final_channel(raw_text: str) -> str:
    """Extract the final assistant channel from raw gpt-oss-20b output."""
    if not isinstance(raw_text, str):
        return ""
    text = raw_text
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.rsplit(marker, 1)[-1]
    elif "<|message|>" in text and "<|start|>assistant" in text:
        text = text.rsplit("<|message|>", 1)[-1]
    for stop in ("<|return|>", "<|end|>", "<|endoftext|>", "<|call|>"):
        if stop in text:
            text = text.split(stop, 1)[0]
    return text.strip()


def extract_python_code(text: str) -> str:
    """Extract candidate Python code from an assistant response."""
    cleaned = extract_final_channel(text)
    if not cleaned:
        return ""
    matches = _FENCE_RE.findall(cleaned)
    if matches:
        return matches[-1].strip()
    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "import ", "from ")):
            return "\n".join(lines[idx:]).strip()
    return cleaned


def validate_python_ast(code: str, fn_name: str) -> tuple[bool, str]:
    """Statically validate candidate Python code against sandbox security rules."""
    if not code or len(code) > _MAX_CODE_CHARS:
        return False, "empty_or_oversized"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "syntax_error"

    has_target_fn = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            return False, f"forbidden_node:{type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORT_MODULES:
                    return False, f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in _ALLOWED_IMPORT_MODULES:
                return False, f"forbidden_import_from:{node.module}"
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    return False, f"forbidden_import_alias:{alias.name}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_AST_NAMES or node.id.startswith("__"):
                return False, f"forbidden_name:{node.id}"
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in _FORBIDDEN_AST_ATTRS
        ):
            return False, f"forbidden_attr:{node.attr}"

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
            has_target_fn = True
            break
    if not has_target_fn:
        return False, f"missing_function:{fn_name}"
    return True, ""


def _fail_result(total: int, error: str) -> dict[str, Any]:
    total = max(total, 1)
    return {
        "strict_pass": 0,
        "pass_fraction": 0.0,
        "reward": 0.0,
        "passed_vectors": 0,
        "total_vectors": total,
        "failed_vectors": list(range(total)),
        "error": error,
    }


def verify_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Grade a candidate completion against all 32 deterministic bit vectors in a hardened subprocess."""
    spec = item["verifier_spec"]
    if isinstance(spec, str):
        spec = json.loads(spec)
    fn_name = str(spec["fn_name"])
    tests: list[dict[str, Any]] = spec["tests"]
    total = len(tests)
    if total == 0:
        return _fail_result(1, "empty_tests")

    code = extract_python_code(response_text)
    ok_ast, ast_err = validate_python_ast(code, fn_name)
    if not ok_ast:
        return _fail_result(total, ast_err)

    payload = json.dumps(
        {
            "code": code,
            "fn_name": fn_name,
            "tests": [[t["args"], t["expected"]] for t in tests],
        }
    )

    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PYTHON_SANDBOX_RUNNER],
            input=payload,
            text=True,
            capture_output=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
            env=clean_env,
        )
    except subprocess.TimeoutExpired:
        return _fail_result(total, "timeout")
    except Exception:
        return _fail_result(total, "subprocess_error")

    if proc.returncode != 0:
        return _fail_result(total, f"runtime_exit_{proc.returncode}")

    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not stdout_lines:
        return _fail_result(total, "empty_stdout")
    try:
        outcomes = json.loads(stdout_lines[-1])
    except Exception:
        return _fail_result(total, "invalid_stdout_json")

    if not isinstance(outcomes, list) or len(outcomes) != total:
        return _fail_result(total, "outcome_length_mismatch")

    passed = sum(1 for row in outcomes if isinstance(row, list) and len(row) == 2 and row[0] is True)
    matching_bits = sum(
        int(row[1]) for row in outcomes if isinstance(row, list) and len(row) == 2 and isinstance(row[1], int)
    )
    failed_indices = [
        idx for idx, row in enumerate(outcomes) if not (isinstance(row, list) and len(row) == 2 and row[0] is True)
    ]
    strict_pass = int(passed == total)
    frac = round(passed / total, 6)
    bit_frac = round(matching_bits / (32.0 * total), 6)
    train_reward = 1.0 if strict_pass else round(0.15 * (matching_bits / (32.0 * total)), 6)
    return {
        "strict_pass": strict_pass,
        "pass_fraction": frac,
        "bit_match_fraction": bit_frac,
        "matching_bits": matching_bits,
        "reward": train_reward,
        "passed_vectors": passed,
        "total_vectors": total,
        "failed_vectors": failed_indices,
        "error": "",
    }


def verify_batch(
    items: list[dict[str, Any]],
    responses: list[str],
    *,
    max_workers: int = 16,
) -> list[dict[str, Any]]:
    """Verify a batch of (item, response) pairs in parallel subprocesses."""
    if len(items) != len(responses):
        raise ValueError(f"items ({len(items)}) and responses ({len(responses)}) length mismatch")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(verify_item, it, resp) for it, resp in zip(items, responses, strict=True)]
        return [f.result() for f in futs]
