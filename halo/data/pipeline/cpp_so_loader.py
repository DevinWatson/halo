"""Sub-2-second SHA-256-cached C/C++ shared-object compiler and loader with graceful fallback.

Compiles inline C++17 (or C) sources directly via ``g++ -O3 -march=x86-64-v3 -pthread -shared -fPIC`` into a
content-addressed cache under ``TORCH_EXTENSIONS_DIR`` (or ``/tmp``), bypassing slow build-system wrappers while
staying concurrency-safe (``fcntl.flock`` + atomic ``os.replace``) and portable (host ISA check + graceful ``None``
fallback when ``g++`` is absent or compilation fails).
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import hashlib
import importlib.util
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import types
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_X86_64_V3_FLAGS = frozenset({"avx2", "bmi1", "bmi2", "fma", "f16c", "movbe"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# Mutable module-level caches use lowercase names (see test_mutable_module_state_names.py).
_state_lock = threading.Lock()
_loaded_cdlls: dict[str, ctypes.CDLL | None] = {}
_loaded_modules: dict[str, types.ModuleType | None] = {}
_compiler_versions: dict[str, str] = {}
_warned_once: set[str] = set()
_x86_64_v3_cache: bool | None = None


def _warn_once(key: str, msg: str, *args: object) -> None:
    with _state_lock:
        if key in _warned_once:
            return
        _warned_once.add(key)
    logger.warning(msg, *args)


def clear_in_process_cache() -> None:
    """Clear in-process loaded library, module, compiler-version, and warning caches."""
    global _x86_64_v3_cache
    with _state_lock:
        _loaded_cdlls.clear()
        _loaded_modules.clear()
        _compiler_versions.clear()
        _warned_once.clear()
        _x86_64_v3_cache = None


def supports_x86_64_v3() -> bool:
    """Return ``True`` iff the host CPU is x86_64 and advertises the x86-64-v3 ISA flags."""
    global _x86_64_v3_cache
    if _x86_64_v3_cache is not None:
        return _x86_64_v3_cache
    supported = False
    if platform.machine().lower() in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("flags") and ":" in line:
                        flags = set(line.split(":", 1)[1].split())
                        supported = _X86_64_V3_FLAGS.issubset(flags)
                        break
        except OSError:
            supported = False
    _x86_64_v3_cache = supported
    return supported


def _torch_build_root_if_loaded() -> str | None:
    """Return PyTorch's default extension build root only if ``torch.utils.cpp_extension`` is already imported."""
    cpp_ext = sys.modules.get("torch.utils.cpp_extension")
    getter = getattr(cpp_ext, "get_default_build_root", None)
    if not callable(getter):
        return None
    try:
        root = getter()
    except Exception:
        return None
    return str(root) if root else None


def resolve_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> Path | None:
    """Return a writable cache directory, trying explicit arg, ``TORCH_EXTENSIONS_DIR``, torch root, then ``/tmp``."""
    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(Path(cache_dir))
    torch_env = os.environ.get("TORCH_EXTENSIONS_DIR")
    if torch_env:
        candidates.append(Path(torch_env) / "halo_cpp_so")
    torch_root = _torch_build_root_if_loaded()
    if torch_root:
        candidates.append(Path(torch_root) / "halo_cpp_so")
    uid_tag = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
    candidates.append(Path(tempfile.gettempdir()) / f"halo_cpp_so{uid_tag}")

    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            if os.access(path, os.W_OK | os.X_OK):
                return path
        except OSError:
            continue
    return None


def _compiler_version(compiler_path: str) -> str:
    with _state_lock:
        cached = _compiler_versions.get(compiler_path)
    if cached is not None:
        return cached
    version = ""
    try:
        proc = subprocess.run(
            [compiler_path, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5.0,
            check=False,
        )
        version = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else ""
    except (OSError, subprocess.SubprocessError):
        version = ""
    with _state_lock:
        _compiler_versions[compiler_path] = version
    return version


def _build_flags(
    *,
    language: str,
    extra_cflags: Sequence[str],
    include_python: bool,
) -> list[str]:
    extra = list(extra_cflags)
    flags = ["-O3"]
    if language == "c++" and not any(f.startswith("-std=") for f in extra):
        flags.append("-std=c++17")
    if supports_x86_64_v3() and not any(f.startswith("-march=") for f in extra):
        flags.append("-march=x86-64-v3")
    flags.extend(["-pthread", "-shared", "-fPIC"])
    if include_python:
        inc = sysconfig.get_path("include")
        if inc:
            flags.append(f"-I{inc}")
        plat_inc = sysconfig.get_path("platinclude")
        if plat_inc and plat_inc != inc:
            flags.append(f"-I{plat_inc}")
    flags.extend(extra)
    return flags


def _content_sha256(
    *,
    name: str,
    source: str,
    language: str,
    compiler_path: str,
    compiler_version: str,
    cflags: Sequence[str],
    ldflags: Sequence[str],
    include_python: bool,
    ext_suffix: str,
) -> str:
    h = hashlib.sha256()
    parts = [
        "pyext" if include_python else "cdll",
        name,
        language,
        platform.machine(),
        compiler_path,
        compiler_version,
        "\x1f".join(cflags),
        "\x1f".join(ldflags),
        ext_suffix,
    ]
    if include_python:
        parts.append(f"{sys.version_info.major}.{sys.version_info.minor}")
    h.update("\x00".join(parts).encode("utf-8"))
    h.update(b"\x00")
    h.update(source.encode("utf-8"))
    return h.hexdigest()


def _run_compile(
    compiler_path: str,
    cflags: Sequence[str],
    ldflags: Sequence[str],
    language: str,
    source_bytes: bytes,
    out_path: Path,
    timeout_s: float,
) -> subprocess.CompletedProcess[bytes]:
    cmd = [compiler_path, *cflags, "-x", language, "-", "-o", str(out_path), *ldflags]
    return subprocess.run(
        cmd,
        input=source_bytes,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )


def compile_shared_object(
    name: str,
    source: str,
    *,
    compiler: str = "g++",
    language: str = "c++",
    extra_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    include_python: bool = False,
    ext_suffix: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    timeout_s: float = 30.0,
    force_rebuild: bool = False,
) -> Path | None:
    """Compile ``source`` into a SHA-256 cached shared object, or return ``None`` if unavailable or failing."""
    compiler_path = shutil.which(compiler)
    if compiler_path is None:
        _warn_once(f"missing:{compiler}", "Compiler %r not found on PATH; falling back from %s.", compiler, name)
        return None

    root = resolve_cache_dir(cache_dir)
    if root is None:
        _warn_once("no_cache_dir", "No writable cache directory for compiled shared object %s; falling back.", name)
        return None

    suffix = ext_suffix or ((sysconfig.get_config_var("EXT_SUFFIX") or ".so") if include_python else ".so")
    cflags = _build_flags(language=language, extra_cflags=extra_cflags, include_python=include_python)
    ldflags = list(extra_ldflags)
    version = _compiler_version(compiler_path)
    digest = _content_sha256(
        name=name,
        source=source,
        language=language,
        compiler_path=compiler_path,
        compiler_version=version,
        cflags=cflags,
        ldflags=ldflags,
        include_python=include_python,
        ext_suffix=suffix,
    )
    safe_name = _SAFE_NAME_RE.sub("_", name).strip("._") or "ext"
    so_path = root / f"{safe_name}_{digest[:20]}{suffix}"

    if not force_rebuild and so_path.is_file():
        with contextlib.suppress(OSError):
            if so_path.stat().st_size > 0:
                return so_path

    lock_path = root / f"{safe_name}_{digest[:20]}.lock"
    tmp_path = root / f"{safe_name}_{digest[:20]}.tmp.{os.getpid()}.{threading.get_ident()}{suffix}"
    source_bytes = source.encode("utf-8")

    try:
        with open(lock_path, "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if not force_rebuild and so_path.is_file() and so_path.stat().st_size > 0:
                    return so_path

                proc = _run_compile(compiler_path, cflags, ldflags, language, source_bytes, tmp_path, timeout_s)
                if proc.returncode != 0 and "-march=x86-64-v3" in cflags:
                    stderr_text = proc.stderr.decode("utf-8", errors="replace")
                    if "x86-64-v3" in stderr_text:
                        fallback_flags = [f for f in cflags if f != "-march=x86-64-v3"]
                        fallback_flags.extend(["-mavx2", "-mbmi", "-mbmi2", "-mfma", "-mf16c"])
                        proc = _run_compile(
                            compiler_path, fallback_flags, ldflags, language, source_bytes, tmp_path, timeout_s
                        )

                if proc.returncode != 0:
                    err_tail = proc.stderr.decode("utf-8", errors="replace").strip()[-500:]
                    _warn_once(
                        f"compile:{digest[:20]}",
                        "Failed to compile %s with %s (rc=%d): %s",
                        name,
                        compiler_path,
                        proc.returncode,
                        err_tail,
                    )
                    return None

                os.replace(tmp_path, so_path)
                return so_path
            finally:
                with contextlib.suppress(OSError):
                    if tmp_path.exists():
                        tmp_path.unlink()
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    except (OSError, subprocess.SubprocessError) as exc:
        _warn_once(f"compile_exc:{name}", "Compilation error for %s (%s); falling back.", name, exc)
        return None


def load_cpp_cdll(
    name: str,
    source: str,
    *,
    compiler: str = "g++",
    language: str = "c++",
    extra_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    cache_dir: str | os.PathLike[str] | None = None,
    timeout_s: float = 30.0,
    force_reload: bool = False,
) -> ctypes.CDLL | None:
    """Compile (or reuse cached) shared object and load it via ``ctypes.CDLL``, or return ``None`` on fallback."""
    mem_key = hashlib.sha256(
        f"cdll\x00{name}\x00{compiler}\x00{language}\x00{extra_cflags}\x00{extra_ldflags}\x00{cache_dir}\x00{source}".encode()
    ).hexdigest()
    if not force_reload:
        with _state_lock:
            if mem_key in _loaded_cdlls:
                return _loaded_cdlls[mem_key]

    so_path = compile_shared_object(
        name,
        source,
        compiler=compiler,
        language=language,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        include_python=False,
        cache_dir=cache_dir,
        timeout_s=timeout_s,
        force_rebuild=force_reload,
    )
    lib: ctypes.CDLL | None = None
    if so_path is not None:
        try:
            lib = ctypes.CDLL(str(so_path))
        except OSError as exc:
            _warn_once(f"dlopen:{so_path.name}", "Failed to dlopen %s (%s); falling back.", so_path, exc)
            lib = None

    with _state_lock:
        _loaded_cdlls[mem_key] = lib
    return lib


def load_cpp_module(
    name: str,
    source: str,
    *,
    compiler: str = "g++",
    language: str = "c++",
    extra_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    cache_dir: str | os.PathLike[str] | None = None,
    timeout_s: float = 30.0,
    force_reload: bool = False,
) -> types.ModuleType | None:
    """Compile (or reuse cached) CPython C-API extension module and import it, or return ``None`` on fallback."""
    mem_key = hashlib.sha256(
        f"pyext\x00{name}\x00{compiler}\x00{language}\x00{extra_cflags}\x00{extra_ldflags}\x00{cache_dir}\x00{source}".encode()
    ).hexdigest()
    if not force_reload:
        with _state_lock:
            if mem_key in _loaded_modules:
                return _loaded_modules[mem_key]

    so_path = compile_shared_object(
        name,
        source,
        compiler=compiler,
        language=language,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        include_python=True,
        cache_dir=cache_dir,
        timeout_s=timeout_s,
        force_rebuild=force_reload,
    )
    mod: types.ModuleType | None = None
    if so_path is not None:
        try:
            spec = importlib.util.spec_from_file_location(name, str(so_path))
            if spec is not None and spec.loader is not None:
                loaded = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loaded)
                mod = loaded
        except (OSError, ImportError) as exc:
            _warn_once(f"pyext:{so_path.name}", "Failed to import extension %s (%s); falling back.", so_path, exc)
            mod = None

    with _state_lock:
        _loaded_modules[mem_key] = mod
    return mod
