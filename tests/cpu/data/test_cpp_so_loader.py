"""Unit tests for the SHA-256-cached sub-2-second C++ shared-object compilation loader."""

from __future__ import annotations

import concurrent.futures
import ctypes
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import pytest

from halo.data.pipeline import cpp_so_loader as loader

_CDLL_CPP_SRC = r"""
#include <cstdint>
#include <thread>
#include <vector>

extern "C" int64_t sum_squares_mt(int64_t n, int n_threads) {
    if (n <= 0) return 0;
    if (n_threads <= 1 || n < 64) {
        int64_t s = 0;
        for (int64_t i = 1; i <= n; ++i) s += i * i;
        return s;
    }
    std::vector<int64_t> partial((size_t)n_threads, 0);
    std::vector<std::thread> threads;
    threads.reserve((size_t)n_threads);
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            int64_t lo = (n * t) / n_threads + 1;
            int64_t hi = (n * (t + 1)) / n_threads;
            int64_t acc = 0;
            for (int64_t i = lo; i <= hi; ++i) acc += i * i;
            partial[(size_t)t] = acc;
        });
    }
    for (auto& th : threads) th.join();
    int64_t total = 0;
    for (int64_t v : partial) total += v;
    return total;
}
"""

_PYEXT_CPP_SRC = r"""
#include <Python.h>
#include <cstdint>

static PyObject* py_mul_add(PyObject* self, PyObject* args) {
    (void)self;
    long long a = 0, b = 0, c = 0;
    if (!PyArg_ParseTuple(args, "LLL", &a, &b, &c)) {
        return nullptr;
    }
    return PyLong_FromLongLong(a * b + c);
}

static PyMethodDef methods[] = {
    {"mul_add", py_mul_add, METH_VARARGS, "Compute a * b + c."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT,
    "_halo_test_pyext",
    nullptr,
    -1,
    methods,
};

PyMODINIT_FUNC PyInit__halo_test_pyext(void) {
    return PyModule_Create(&moddef);
}
"""


def test_cdll_cold_compile_under_2s_and_disk_cache_hit(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        t0 = time.perf_counter()
        lib = loader.load_cpp_cdll("test_sum_sq", _CDLL_CPP_SRC, cache_dir=cache_dir)
        cold_s = time.perf_counter() - t0
        assert lib is not None
        assert cold_s < 2.0, f"cold compile took {cold_s:.3f}s (expected < 2.0s)"

        fn = lib.sum_squares_mt
        fn.argtypes = [ctypes.c_int64, ctypes.c_int]
        fn.restype = ctypes.c_int64
        assert fn(100, 4) == 338350

        so_files = list(cache_dir.glob("test_sum_sq_*.so"))
        assert len(so_files) == 1

        # Clear in-process cache and verify warm disk-cache hit never invokes _run_compile.
        loader.clear_in_process_cache()
        with mock.patch.object(loader, "_run_compile", side_effect=AssertionError("should hit disk cache")):
            t1 = time.perf_counter()
            lib2 = loader.load_cpp_cdll("test_sum_sq", _CDLL_CPP_SRC, cache_dir=cache_dir)
            warm_s = time.perf_counter() - t1
        assert lib2 is not None
        assert warm_s < 0.25, f"warm disk load took {warm_s:.3f}s"
        fn2 = lib2.sum_squares_mt
        fn2.argtypes = [ctypes.c_int64, ctypes.c_int]
        fn2.restype = ctypes.c_int64
        assert fn2(10, 2) == 385


def test_pyext_module_cold_compile_and_cache(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        t0 = time.perf_counter()
        mod = loader.load_cpp_module("_halo_test_pyext", _PYEXT_CPP_SRC, cache_dir=cache_dir)
        cold_s = time.perf_counter() - t0
        assert mod is not None
        assert cold_s < 2.0, f"pyext cold compile took {cold_s:.3f}s (expected < 2.0s)"
        assert mod.mul_add(6, 7, 1) == 43

        # In-process cache hit returns the exact same module object.
        mod_same = loader.load_cpp_module("_halo_test_pyext", _PYEXT_CPP_SRC, cache_dir=cache_dir)
        assert mod_same is mod


def test_sha256_invalidation_on_source_or_flag_change(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    src_a = 'extern "C" int get_val() { return 11; }\n'
    src_b = 'extern "C" int get_val() { return 29; }\n'
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        p_a = loader.compile_shared_object("val_ext", src_a, cache_dir=cache_dir)
        p_b = loader.compile_shared_object("val_ext", src_b, cache_dir=cache_dir)
        p_a_v2 = loader.compile_shared_object(
            "val_ext", src_a, extra_cflags=("-march=x86-64-v2",), cache_dir=cache_dir
        )
        assert p_a is not None and p_b is not None and p_a_v2 is not None
        assert p_a != p_b
        assert p_a != p_a_v2

        lib_a = loader.load_cpp_cdll("val_ext", src_a, cache_dir=cache_dir)
        lib_b = loader.load_cpp_cdll("val_ext", src_b, cache_dir=cache_dir)
        assert lib_a is not None and lib_b is not None
        lib_a.get_val.restype = ctypes.c_int
        lib_b.get_val.restype = ctypes.c_int
        assert lib_a.get_val() == 11
        assert lib_b.get_val() == 29


def test_graceful_fallback_when_compiler_absent(tmp_path: Path | None = None) -> None:
    loader.clear_in_process_cache()
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        with mock.patch.object(shutil, "which", return_value=None):
            assert loader.compile_shared_object("missing_gxx", _CDLL_CPP_SRC, cache_dir=cache_dir) is None
            assert loader.load_cpp_cdll("missing_gxx", _CDLL_CPP_SRC, cache_dir=cache_dir) is None
            assert loader.load_cpp_module("_halo_test_pyext", _PYEXT_CPP_SRC, cache_dir=cache_dir) is None


def test_graceful_fallback_on_compile_error_leaves_no_tmp_files(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    bad_src = "this is not valid C++ code $$$;"
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        assert loader.load_cpp_cdll("bad_ext", bad_src, cache_dir=cache_dir) is None
        assert list(cache_dir.glob("*.tmp.*")) == []
        assert list(cache_dir.glob("*.so")) == []


def test_resolve_cache_dir_honors_torch_extensions_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        with mock.patch.dict(os.environ, {"TORCH_EXTENSIONS_DIR": td}):
            resolved = loader.resolve_cache_dir()
        assert resolved == Path(td) / "halo_cpp_so"
        assert resolved.is_dir()


def test_concurrent_cold_compile_is_race_free(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    src = 'extern "C" int answer() { return 42; }\n'
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)

        def _worker() -> int:
            lib = loader.load_cpp_cdll("race_ext", src, cache_dir=cache_dir)
            assert lib is not None
            lib.answer.restype = ctypes.c_int
            return int(lib.answer())

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: _worker(), range(8)))
        assert results == [42] * 8
        assert len(list(cache_dir.glob("race_ext_*.so"))) == 1


def test_multi_tu_parallel_compile_and_link(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    tus = [
        ("tu_a", "int helper_a(int x) { return x * 3; }\n"),
        ("tu_b", "int helper_b(int x) { return x + 7; }\n"),
        (
            "tu_main",
            'int helper_a(int); int helper_b(int); extern "C" int combine_ab(int x) { return helper_a(x) + helper_b(x); }\n',
        ),
    ]
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(tmp_path) if tmp_path is not None else Path(td)
        t0 = time.perf_counter()
        lib = loader.load_cpp_cdll("multi_tu_ext", tus, cache_dir=cache_dir)
        cold_s = time.perf_counter() - t0
        assert lib is not None
        assert cold_s < 2.0, f"multi-TU cold compile took {cold_s:.3f}s"
        lib.combine_ab.argtypes = [ctypes.c_int]
        lib.combine_ab.restype = ctypes.c_int
        assert lib.combine_ab(5) == 27
        assert list(cache_dir.glob("*.o")) == []


def test_dep_files_full_sha256_invalidation(tmp_path: Path | None = None) -> None:
    if shutil.which("g++") is None:
        return
    loader.clear_in_process_cache()
    with tempfile.TemporaryDirectory() as td:
        base = Path(tmp_path) if tmp_path is not None else Path(td)
        inc_dir = base / "inc"
        inc_dir.mkdir(exist_ok=True)
        cache_dir = base / "cache"
        hdr = inc_dir / "const_val.hpp"
        pad = "// " + ("x" * 64) + "\n"
        hdr.write_text(pad + "static inline int hdr_val() { return 101; }\n", encoding="utf-8")
        src = '#include "const_val.hpp"\nextern "C" int get_hdr_val() { return hdr_val(); }\n'

        lib1 = loader.load_cpp_cdll(
            "dep_ext", src, extra_cflags=(f"-I{inc_dir}",), dep_files=(hdr,), cache_dir=cache_dir
        )
        assert lib1 is not None
        lib1.get_hdr_val.restype = ctypes.c_int
        assert lib1.get_hdr_val() == 101

        # Change bytes only at the end of the header (well past byte 16).
        hdr.write_text(pad + "static inline int hdr_val() { return 202; }\n", encoding="utf-8")
        lib2 = loader.load_cpp_cdll(
            "dep_ext", src, extra_cflags=(f"-I{inc_dir}",), dep_files=(hdr,), cache_dir=cache_dir
        )
        assert lib2 is not None
        lib2.get_hdr_val.restype = ctypes.c_int
        assert lib2.get_hdr_val() == 202
        assert len(list(cache_dir.glob("dep_ext_*.so"))) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
