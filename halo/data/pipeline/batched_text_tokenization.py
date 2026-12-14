"""Batched Arrow-native raw-text tokenization: encodes string columns straight to ``input_ids`` and shared-offset
``attention_mask`` Arrow arrays using our C++17 SIMD Tekken v15 engine, equivalence-verified ``gigatoken``, or the
Rust ``tokenizers`` batch encoder."""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

try:
    import awkward as ak
except ImportError:
    ak = None

from halo.data.pipeline.arrow_output_builder import (
    build_tokenized_dataset,
    pack_flat_u32_to_table,
    table_from_arrow_stream,
)
from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.pipeline.cpp_so_loader import load_cpp_cdll
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.runtime.ranks import get_global_rank, launcher_global_world_size

logger = logging.getLogger(__name__)

# Maximum UTF-8 bytes combined into one Arrow string slab for fallback encoders.
_MAX_SLAB_BYTES = 1 << 29

_TEKKEN_V15_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
_MAX_SPECIAL_PROBES = 8

_cpp_ext_lock = threading.Lock()
_cpp_ext_module: Any = False
_backend_logged = False


def _log_backend_once(encoder: str, packer: str, threads: int) -> None:
    """Log the active batched tokenization backend and row packer once per process."""
    global _backend_logged
    if _backend_logged:
        return
    _backend_logged = True
    logger.info(
        "Batched raw-text tokenization active: encoder=%s, packer=%s, threads=%d",
        encoder,
        packer,
        threads,
    )


class _HaloRawArrowChunk(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("data_nbytes", ctypes.c_size_t),
        ("offsets", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
        ("length", ctypes.c_int64),
        ("array_offset", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class _C11EngineHandle:
    """Owns a freestanding C11 ``HaloTekkenEngine*`` and frees it deterministically."""

    def __init__(self, ptr: int, destroy_fn: Any) -> None:
        self.ptr = ptr
        self._destroy_fn = destroy_fn

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", 0)
        if ptr:
            self.ptr = 0
            with contextlib.suppress(Exception):
                self._destroy_fn(ctypes.c_void_p(ptr))


class _CArrowStreamHandle:
    """Owns a raw C ``struct ArrowArrayStream`` buffer for zero-copy ``RecordBatchReader._import_from_c``."""

    def __init__(self, size: int, release_fn: Any) -> None:
        self._buf = ctypes.create_string_buffer(size)
        self.address = ctypes.addressof(self._buf)
        self._release_fn = release_fn

    def __del__(self) -> None:
        buf = getattr(self, "_buf", None)
        if buf is not None:
            with contextlib.suppress(Exception):
                self._release_fn(ctypes.c_void_p(self.address))


class _TekkenC11Ext:
    """``ctypes`` adapter over our freestanding C11 Tekken v15 + Arrow C-Stream shared library."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        lib.halo_tekken_arrow_stream_size.argtypes = []
        lib.halo_tekken_arrow_stream_size.restype = ctypes.c_size_t
        self._stream_size = int(lib.halo_tekken_arrow_stream_size())

        lib.halo_tekken_create_engine_from_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.halo_tekken_create_engine_from_json.restype = ctypes.c_void_p

        lib.halo_tekken_destroy_engine.argtypes = [ctypes.c_void_p]
        lib.halo_tekken_destroy_engine.restype = None

        lib.halo_tekken_encode_arrow_chunks_to_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_HaloRawArrowChunk),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
        ]
        lib.halo_tekken_encode_arrow_chunks_to_stream.restype = ctypes.c_int

        lib.halo_tekken_pack_flat_u32_to_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        lib.halo_tekken_pack_flat_u32_to_stream.restype = ctypes.c_int

        lib.halo_tekken_encode_parquet_snappy_to_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
        ]
        lib.halo_tekken_encode_parquet_snappy_to_stream.restype = ctypes.c_int

        lib.halo_tekken_read_parquet_snappy_string_column.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.halo_tekken_read_parquet_snappy_string_column.restype = ctypes.c_int

        lib.halo_tekken_release_arrow_stream.argtypes = [ctypes.c_void_p]
        lib.halo_tekken_release_arrow_stream.restype = None

    def create_engine_from_json(
        self,
        path: str,
        include_specials: bool = True,
        require_v15: bool = True,
        n_threads: int | None = None,
    ) -> tuple[_C11EngineHandle, int] | None:
        threads = (
            int(n_threads)
            if n_threads is not None
            else (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
        )
        vsz = ctypes.c_size_t(0)
        ptr = self._lib.halo_tekken_create_engine_from_json(
            os.fsencode(path),
            1 if include_specials else 0,
            1 if require_v15 else 0,
            max(1, threads),
            ctypes.byref(vsz),
        )
        if not ptr:
            return None
        return _C11EngineHandle(int(ptr), self._lib.halo_tekken_destroy_engine), int(vsz.value)

    def encode_arrow_chunks_to_stream(
        self,
        eng: _C11EngineHandle,
        chunks_meta: list[tuple[int, int, int, int, int, int, int]],
        sel_ptr: int,
        num_selected: int,
        cap: int,
        eos_id: int,
        add_eos: int,
        n_threads: int,
    ) -> tuple[_CArrowStreamHandle, int]:
        n_chunks = len(chunks_meta)
        arr_type = _HaloRawArrowChunk * n_chunks
        chunks_arr = arr_type(
            *(
                _HaloRawArrowChunk(d, nbytes, offs, val, length, arr_off, is_large, 0)
                for d, nbytes, offs, val, length, arr_off, is_large in chunks_meta
            )
        )
        kept = ctypes.c_int64(0)
        stream = _CArrowStreamHandle(self._stream_size, self._lib.halo_tekken_release_arrow_stream)
        rc = self._lib.halo_tekken_encode_arrow_chunks_to_stream(
            ctypes.c_void_p(eng.ptr),
            chunks_arr if n_chunks else None,
            n_chunks,
            ctypes.c_void_p(sel_ptr),
            int(num_selected),
            int(cap),
            int(eos_id),
            1 if add_eos else 0,
            int(n_threads),
            ctypes.byref(kept),
            ctypes.c_void_p(stream.address),
        )
        if rc != 0:
            raise RuntimeError(f"halo_tekken_encode_arrow_chunks_to_stream failed (rc={rc})")
        return stream, int(kept.value)

    def pack_flat_u32_to_stream(
        self,
        flat_u32: np.ndarray,
        counts_i64: np.ndarray,
        cap: int,
        eos_id: int,
        add_eos: int,
        n_threads: int,
        target_chunks: int,
    ) -> tuple[_CArrowStreamHandle, int]:
        flat_c = np.ascontiguousarray(flat_u32, dtype=np.uint32)
        counts_c = np.ascontiguousarray(counts_i64, dtype=np.int64)
        kept = ctypes.c_size_t(0)
        stream = _CArrowStreamHandle(self._stream_size, self._lib.halo_tekken_release_arrow_stream)
        rc = self._lib.halo_tekken_pack_flat_u32_to_stream(
            ctypes.c_void_p(int(flat_c.ctypes.data)),
            ctypes.c_void_p(int(counts_c.ctypes.data)),
            len(counts_c),
            int(cap),
            int(eos_id),
            1 if add_eos else 0,
            max(1, int(n_threads)),
            max(1, int(target_chunks)),
            ctypes.byref(kept),
            ctypes.c_void_p(stream.address),
        )
        if rc != 0:
            raise RuntimeError(f"halo_tekken_pack_flat_u32_to_stream failed (rc={rc})")
        return stream, int(kept.value)

    def encode_parquet_snappy_to_stream(
        self,
        eng: _C11EngineHandle,
        path: str,
        rg_offsets: list[int],
        rg_comp_sizes: list[int],
        nullable: bool,
        cap: int,
        eos_id: int,
        add_eos: int,
        n_threads: int,
    ) -> tuple[_CArrowStreamHandle, int] | None:
        n_rgs = len(rg_offsets)
        if n_rgs == 0 or n_rgs != len(rg_comp_sizes):
            return None
        offs_arr = (ctypes.c_int64 * n_rgs)(*(int(x) for x in rg_offsets))
        sizes_arr = (ctypes.c_int64 * n_rgs)(*(int(x) for x in rg_comp_sizes))
        kept = ctypes.c_int64(0)
        stream = _CArrowStreamHandle(self._stream_size, self._lib.halo_tekken_release_arrow_stream)
        rc = self._lib.halo_tekken_encode_parquet_snappy_to_stream(
            ctypes.c_void_p(eng.ptr),
            os.fsencode(path),
            offs_arr,
            sizes_arr,
            n_rgs,
            1 if nullable else 0,
            int(cap),
            int(eos_id),
            1 if add_eos else 0,
            max(1, int(n_threads)),
            ctypes.byref(kept),
            ctypes.c_void_p(stream.address),
        )
        if rc != 0:
            return None
        return stream, int(kept.value)

    def read_parquet_snappy_string_column(
        self,
        path: str,
        col_name: str,
        start_off: int,
        comp_sz: int,
        nullable: bool,
        n_threads: int,
    ) -> _CArrowStreamHandle | None:
        stream = _CArrowStreamHandle(self._stream_size, self._lib.halo_tekken_release_arrow_stream)
        rc = self._lib.halo_tekken_read_parquet_snappy_string_column(
            os.fsencode(path),
            col_name.encode("utf-8"),
            int(start_off),
            int(comp_sz),
            1 if nullable else 0,
            int(n_threads),
            ctypes.c_void_p(stream.address),
        )
        if rc != 0:
            return None
        return stream


def _load_tekken_cpp_ext() -> _TekkenC11Ext | None:
    """Compile once (parallel freestanding C11 TUs, SHA-256 cached) and load via ``ctypes``, or ``None``."""
    global _cpp_ext_module
    if _cpp_ext_module is not False:
        return _cpp_ext_module
    with _cpp_ext_lock:
        if _cpp_ext_module is not False:
            return _cpp_ext_module
        c_dir = Path(__file__).resolve().parent / "_tekken_c"
        tu_specs = (
            ("tu_init.c", ("-O0",)),
            ("tu_unicode.c", ("-O0",)),
            ("tu_pretok.c", ("-O0",)),
            ("tu_encode_arrow.c", ("-O0",)),
            ("tu_encode_pq.c", ("-O0",)),
            ("tu_encode_pq_hot.c", ("-O1",)),
            ("tu_bpe_short.c", ("-O1",)),
            ("tu_bpe_long.c", ("-O0",)),
            ("tu_parquet.c", ("-O0",)),
            ("tu_arrow.c", ("-O0",)),
            ("tekken_vocab_json.c", ("-O0",)),
            ("tu_pq_snappy.c", ("-O1",)),
            ("tu_pq_core.c", ("-O0",)),
            ("parquet_l2_stream.c", ("-O0",)),
            ("tu_pq_str.c", ("-O0",)),
        )
        tu_paths = [(c_dir / name, flg) for name, flg in tu_specs]
        if not all(p.is_file() for p, _ in tu_paths):
            _cpp_ext_module = None
            return None
        headers = sorted(c_dir.glob("*.h"))
        tus = [(p.stem, p.read_text(encoding="utf-8"), flg) for p, flg in tu_paths]
        lib = load_cpp_cdll(
            "_halo_tekken_c11",
            tus,
            compiler="gcc",
            language="c",
            extra_cflags=("-O1", "-std=c11", "-g0", "-fno-asynchronous-unwind-tables", "-fno-ident", f"-I{c_dir}"),
            dep_files=headers,
        )
        _cpp_ext_module = _TekkenC11Ext(lib) if lib is not None else None
        return _cpp_ext_module


def _extract_token_str(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        content = val.get("content")
        return content if isinstance(content, str) else None
    return None


def _resolve_special_ids_from_json(tok_file: Path, names: tuple[str | None, ...]) -> dict[str, int]:
    """Read only the ``added_tokens`` prefix of ``tokenizer.json`` to map special token strings to integer IDs."""
    wanted = {n for n in names if n}
    if not wanted:
        return {}
    prefix_limit = 512 << 10
    with tok_file.open("rb") as fh:
        raw = fh.read(prefix_limit)
        if b'"normalizer"' not in raw and len(raw) == prefix_limit:
            raw += fh.read()
    at_pos = raw.find(b'"added_tokens"')
    if at_pos < 0:
        return {}
    arr_start = raw.find(b"[", at_pos)
    if arr_start < 0:
        return {}
    model_pos = raw.find(b'"normalizer"', arr_start)
    slice_end = model_pos if model_pos > arr_start else min(len(raw), arr_start + (1 << 20))
    chunk = raw[arr_start:slice_end]
    # Fast path: scan only for the requested special tokens (~0.1ms vs ~10ms full JSON decode of 1k entries).
    out: dict[str, int] = {}
    for tok in wanted:
        needle = f'"content": {json.dumps(tok)}'.encode()
        pos = chunk.find(needle)
        if pos < 0:
            needle = f'"content":{json.dumps(tok)}'.encode()
            pos = chunk.find(needle)
        if pos >= 0:
            win_start = max(0, pos - 64)
            id_pos = chunk.rfind(b'"id"', win_start, pos)
            if id_pos >= 0:
                colon = chunk.find(b":", id_pos + 4, pos)
                if colon >= 0:
                    j = colon + 1
                    while j < pos and chunk[j] in (32, 9, 10, 13):
                        j += 1
                    k = j
                    while k < pos and 48 <= chunk[k] <= 57:
                        k += 1
                    if k > j:
                        out[tok] = int(chunk[j:k])
    if len(out) == len(wanted):
        return out
    try:
        entries, _ = json.JSONDecoder().raw_decode(chunk.decode("utf-8"))
    except Exception:
        return out
    for entry in entries:
        content = entry.get("content")
        tid = entry.get("id")
        if isinstance(content, str) and content in wanted and isinstance(tid, int):
            out[content] = tid
    return out


class _LazyTekkenTokenizer:
    """Lightweight Tekken v15 tokenizer proxy for single-process raw-text runs; materializes HF tokenizer on demand."""

    def __init__(
        self,
        *,
        config: PreprocessingConfig,
        ext: Any,
        engine: Any,
        vocab_size: int,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
    ) -> None:
        self._config = config
        self._halo_tekken_cpp_pair = (ext, engine)
        self._vocab_size = vocab_size
        self.name_or_path = config.model_name_or_path
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token if pad_token is not None else eos_token
        self.pad_token_id = pad_token_id if pad_token_id is not None else eos_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self._materialized: Any = None

    def _ensure_hf(self) -> Any:
        if self._materialized is None:
            tok = AutoTokenizer.from_pretrained(
                self._config.model_name_or_path, trust_remote_code=self._config.trust_remote_code
            )
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._materialized = tok
        return self._materialized

    def __len__(self) -> int:
        return self._vocab_size

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ensure_hf()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ensure_hf(), name)


def try_load_lazy_tekken_tokenizer(config: PreprocessingConfig) -> Any | None:
    """Return a fast C++17 ``_LazyTekkenTokenizer`` for local Tekken v15 raw-text configs, or ``None``."""
    if (
        config.mode != "text"
        or config.train_on_completions_only
        or launcher_global_world_size() > 1
        or config.eos_token
        or config.bos_token
        or config.pad_token
        or config.chat_template
    ):
        return None
    tok_dir = Path(config.model_name_or_path)
    tok_file = tok_dir / "tokenizer.json"
    cfg_file = tok_dir / "tokenizer_config.json"
    if not (tok_file.is_file() and cfg_file.is_file()):
        return None
    ext = _load_tekken_cpp_ext()
    if ext is None:
        return None
    built = ext.create_engine_from_json(str(tok_file), True, True)
    if built is None:
        return None
    eng, vocab_size = built
    try:
        tok_cfg = json.loads(cfg_file.read_bytes())
    except Exception:
        return None
    eos_tok = _extract_token_str(tok_cfg.get("eos_token"))
    pad_tok = _extract_token_str(tok_cfg.get("pad_token"))
    bos_tok = _extract_token_str(tok_cfg.get("bos_token"))
    id_map = _resolve_special_ids_from_json(tok_file, (eos_tok, pad_tok, bos_tok))
    eos_id = id_map.get(eos_tok) if eos_tok else None
    pad_id = id_map.get(pad_tok) if pad_tok else None
    bos_id = id_map.get(bos_tok) if bos_tok else None
    if eos_tok and eos_id is None:
        return None
    return _LazyTekkenTokenizer(
        config=config,
        ext=ext,
        engine=eng,
        vocab_size=int(vocab_size),
        eos_token=eos_tok,
        eos_token_id=eos_id,
        pad_token=pad_tok,
        pad_token_id=pad_id,
        bos_token=bos_tok,
        bos_token_id=bos_id,
    )


def _clamp_process_threads_to_affinity() -> int:
    """Hold every live thread of this process to the calling thread's CPU affinity and return the allowed CPU count."""
    if not hasattr(os, "sched_getaffinity"):
        return os.cpu_count() or 1
    allowed = os.sched_getaffinity(0)
    with contextlib.suppress(OSError):
        for entry in os.scandir("/proc/self/task"):
            with contextlib.suppress(OSError, ValueError):
                tid = int(entry.name)
                if os.sched_getaffinity(tid) != allowed:
                    os.sched_setaffinity(tid, allowed)
    return max(1, len(allowed))


def _text_probes(tokenizer: Any) -> list[str]:
    probes = list(_PROBE_TEXTS)
    specials = [tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str)]
    if specials:
        probes.append(" text between ".join(specials[:_MAX_SPECIAL_PROBES]))
    return probes


def _extract_arrow_chunks_meta(col: pa.ChunkedArray) -> list[tuple[int, int, int, int, int, int, int]]:
    """Return raw ``(data_ptr, data_nbytes, offs_ptr, val_ptr, length, offset, is_large)`` tuples for ``col``."""
    is_large = 1 if pa.types.is_large_string(col.type) else 0
    meta: list[tuple[int, int, int, int, int, int, int]] = []
    for chunk in col.chunks:
        bufs = chunk.buffers()
        val_buf = bufs[0]
        offs_buf = bufs[1]
        data_buf = bufs[2]
        meta.append(
            (
                data_buf.address if data_buf is not None else 0,
                data_buf.size if data_buf is not None else 0,
                offs_buf.address if offs_buf is not None else 0,
                val_buf.address if val_buf is not None else 0,
                len(chunk),
                chunk.offset,
                is_large,
            )
        )
    return meta


def _resolve_verified_tekken_cpp(raw_tokenizer: Any, config: PreprocessingConfig) -> tuple[Any, Any] | None:
    """Return ``(ext, engine_capsule)`` when ``raw_tokenizer`` matches our C++17 Tekken v15 engine on probes."""
    if config.eos_token or config.bos_token or config.pad_token:
        return None
    tok_dir = str(getattr(raw_tokenizer, "name_or_path", ""))
    if not tok_dir:
        return None
    tok_file = Path(tok_dir) / "tokenizer.json"
    if not tok_file.is_file():
        return None
    ext = _load_tekken_cpp_ext()
    if ext is None:
        return None
    built = ext.create_engine_from_json(str(tok_file), True, True)
    if built is None:
        return None
    eng, _vocab_size = built
    probes = _text_probes(raw_tokenizer)
    expected = [raw_tokenizer(text, add_special_tokens=False)["input_ids"] for text in probes]
    probe_col = pa.chunked_array([pa.array(probes, type=pa.string())])
    stream_cap, _ = ext.encode_arrow_chunks_to_stream(
        eng,
        _extract_arrow_chunks_meta(probe_col),
        0,
        -1,
        -1,
        0,
        0,
        1,
    )
    actual = table_from_arrow_stream(stream_cap).column("input_ids").to_pylist()
    if actual != expected:
        return None
    return ext, eng


def _resolve_verified_gigatoken(raw_tokenizer: Any, config: PreprocessingConfig) -> Any:
    """Return a probe-verified ``gigatoken.Tokenizer`` for ``raw_tokenizer``, or ``None`` if unavailable or divergent."""
    gt_mod = tb.gigatoken
    if gt_mod is None or ak is None or getattr(gt_mod, "gigatoken_rs", None) is None:
        return None
    probes = _text_probes(raw_tokenizer)
    expected = [raw_tokenizer(text, add_special_tokens=False)["input_ids"] for text in probes]

    candidates: list[Any] = []
    if not (config.eos_token or config.bos_token or config.pad_token):
        tok_file = Path(str(getattr(raw_tokenizer, "name_or_path", ""))) / "tokenizer.json"
        if tok_file.is_file():
            candidates.append(tok_file)
    candidates.append(raw_tokenizer)

    for source in candidates:
        try:
            gt_tok = gt_mod.Tokenizer(source)
            if all(gt_tok.encode(text).tolist() == exp for text, exp in zip(probes, expected, strict=True)):
                return gt_tok
        except Exception:
            continue
    return None


def _iter_string_slabs(col: pa.ChunkedArray) -> list[pa.Array]:
    """Combine Arrow string chunks into contiguous slabs under ``_MAX_SLAB_BYTES``."""
    if col.num_chunks == 0:
        return []
    if col.num_chunks == 1:
        return [col.chunk(0)]
    slabs: list[pa.Array] = []
    pending: list[pa.Array] = []
    pending_bytes = 0
    for chunk in col.chunks:
        nbytes = chunk.nbytes
        if pending and pending_bytes + nbytes > _MAX_SLAB_BYTES:
            slabs.append(pa.chunked_array(pending).combine_chunks())
            pending = []
            pending_bytes = 0
        pending.append(chunk)
        pending_bytes += nbytes
    if pending:
        slabs.append(pa.chunked_array(pending).combine_chunks() if len(pending) > 1 else pending[0])
    return slabs


def _arrow_strings_to_ak(slab: pa.Array) -> Any:
    """Zero-copy non-nullable awkward string array from a null-free Arrow string or large_string array."""
    arr = ak.from_arrow(slab)
    layout = arr.layout
    if type(layout).__name__ == "UnmaskedArray":
        return ak.Array(layout.content)
    if getattr(layout, "is_option", False):
        return ak.drop_none(arr)
    return arr


def _encode_slab_hf_fast(backend: Any, slab: pa.Array, parallel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fallback batch encoder using HuggingFace ``tokenizers.Tokenizer.encode_batch_fast``."""
    texts = slab.to_pylist()
    prev = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if parallel else "false"
    try:
        encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
    finally:
        if prev is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev
    counts = np.fromiter((len(e.ids) for e in encodings), dtype=np.int64, count=len(encodings))
    total = int(counts.sum())
    flat = np.empty(total, dtype=np.uint32)
    pos = 0
    for enc in encodings:
        ids = enc.ids
        n = len(ids)
        if n:
            flat[pos : pos + n] = ids
            pos += n
    return flat, counts


def _try_encode_lazy_parquet_fused(
    dataset: Dataset,
    text_field: str,
    ext: Any,
    eng: Any,
    *,
    cap: int,
    eos_id: int | None,
    add_eos: bool,
    effective_threads: int,
) -> tuple[pa.Table, int] | None:
    """L2-hot zero-pass fused Parquet SNAPPY -> Tekken -> Arrow C Stream without materializing raw text."""
    if getattr(dataset, "_parquet_materialized", True) or getattr(dataset, "_indices", None) is not None:
        return None
    pq_path = getattr(dataset, "_parquet_path", None)
    fuse_fn = getattr(ext, "encode_parquet_snappy_to_stream", None)
    if not pq_path or not callable(fuse_fn):
        return None
    md = getattr(dataset, "_parquet_metadata", None)
    schema = getattr(dataset, "_parquet_schema", None)
    if md is None or schema is None:
        pf = pq.ParquetFile(pq_path, memory_map=True)
        md = pf.metadata
        schema = pf.schema_arrow
    if md.num_row_groups <= 0:
        return None
    col_idx = schema.get_field_index(text_field)
    if col_idx < 0:
        return None
    field = schema.field(col_idx)
    if not pa.types.is_string(field.type):
        return None
    rg_offsets: list[int] = []
    rg_comp_sizes: list[int] = []
    for rg_i in range(md.num_row_groups):
        col_meta = md.row_group(rg_i).column(col_idx)
        if col_meta.compression != "SNAPPY":
            return None
        start_off = col_meta.dictionary_page_offset if col_meta.has_dictionary_page else col_meta.data_page_offset
        rg_offsets.append(int(start_off))
        rg_comp_sizes.append(int(col_meta.total_compressed_size))
    res = fuse_fn(
        eng,
        pq_path,
        rg_offsets,
        rg_comp_sizes,
        bool(field.nullable),
        int(cap),
        int(eos_id or 0),
        1 if add_eos else 0,
        int(effective_threads),
    )
    if res is None:
        return None
    stream_obj, kept = res
    return table_from_arrow_stream(stream_obj), int(kept)


def tokenize_text_dataset_batched(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset | None:
    """Fast single-process raw-text tokenization into Arrow; returns ``None`` when the caller needs the row-map path."""
    if config.mode != "text" or config.train_on_completions_only or launcher_global_world_size() > 1:
        return None
    original_len = len(dataset)
    if original_len == 0 or config.text_field not in dataset.column_names:
        return None

    if type(tokenizer) is GigatokenTokenizerProxy:
        if getattr(tb.gigatoken, "gigatoken_rs", None) is None:
            return None
        raw_tokenizer = object.__getattribute__(tokenizer, "_wrapped")
    else:
        raw_tokenizer = tokenizer

    # Check column type without materializing a lazy Parquet dataset.
    lazy_schema = (
        getattr(dataset, "_parquet_schema", None) if not getattr(dataset, "_parquet_materialized", True) else None
    )
    if lazy_schema is not None:
        field_idx = lazy_schema.get_field_index(config.text_field)
        if field_idx < 0:
            return None
        col_type = lazy_schema.field(field_idx).type
        if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type)):
            return None

    allowed_cpus = _clamp_process_threads_to_affinity()
    effective_threads = min(resolve_map_num_proc(config.num_proc), allowed_cpus)
    parallel = effective_threads > 1

    operation_name = f"map operation (tokenizing {split_name})"
    rank = get_global_rank()
    logger.info(f"[{operation_name}] Main (rank {rank})...")

    eos_id = raw_tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else -1

    # Fast path 1: Unified zero-copy C11 SIMD Tekken v15 engine.
    tekken_pair = getattr(raw_tokenizer, "_halo_tekken_cpp_pair", None)
    if tekken_pair is None:
        tekken_pair = _resolve_verified_tekken_cpp(raw_tokenizer, config)

    table: pa.Table
    kept_total = 0

    fused_res = (
        _try_encode_lazy_parquet_fused(
            dataset,
            config.text_field,
            tekken_pair[0],
            tekken_pair[1],
            cap=cap,
            eos_id=eos_id,
            add_eos=add_eos,
            effective_threads=effective_threads,
        )
        if tekken_pair is not None
        else None
    )
    if fused_res is not None:
        _log_backend_once("tekken_c11_simd_l2_parquet", "arrow_c_stream", effective_threads)
        table, kept_total = fused_res
    else:
        # Direct Arrow column handle (zero copy even when dataset._indices is set).
        sel_indices_arr: np.ndarray | None = None
        if getattr(dataset, "_indices", None) is None:
            col = dataset.data.column(config.text_field)
        else:
            col = dataset.data.column(config.text_field)
            sel_indices_arr = np.ascontiguousarray(
                dataset._indices.column(0).to_numpy(zero_copy_only=False), dtype=np.int64
            )
        if isinstance(col, pa.Array):
            col = pa.chunked_array([col])
        if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
            return None

        if tekken_pair is not None:
            ext, eng = tekken_pair
            _log_backend_once("tekken_c11_simd", "arrow_c_stream", effective_threads)
            chunks_meta = _extract_arrow_chunks_meta(col)
            sel_ptr = int(sel_indices_arr.ctypes.data) if sel_indices_arr is not None else 0
            num_sel = len(sel_indices_arr) if sel_indices_arr is not None else -1
            stream_cap, kept_total = ext.encode_arrow_chunks_to_stream(
                eng,
                chunks_meta,
                sel_ptr,
                num_sel,
                int(cap),
                int(eos_id or 0),
                1 if add_eos else 0,
                int(effective_threads),
            )
            table = table_from_arrow_stream(stream_cap)
        else:
            backend = getattr(raw_tokenizer, "backend_tokenizer", None)
            if backend is None or not callable(getattr(backend, "encode_batch_fast", None)):
                return None
            if sel_indices_arr is not None:
                col = dataset.with_format("arrow")[config.text_field]
                if isinstance(col, pa.Array):
                    col = pa.chunked_array([col])
            if col.null_count == 0 and pc.min(pc.binary_length(col)).as_py() > 0:
                non_empty = col
            else:
                valid_mask = pc.and_kleene(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
                non_empty = pc.filter(col, valid_mask)

            gt_tok = _resolve_verified_gigatoken(raw_tokenizer, config)
            cpp_ext = _load_tekken_cpp_ext()
            encoder_name = "gigatoken" if (gt_tok is not None and ak is not None) else "hf_encode_batch_fast"
            packer_name = "arrow_c_stream" if cpp_ext is not None else "pyarrow_fallback"
            _log_backend_once(encoder_name, packer_name, effective_threads)

            tables: list[pa.Table] = []
            for slab in _iter_string_slabs(non_empty):
                if len(slab) == 0:
                    continue
                if gt_tok is not None and ak is not None:
                    try:
                        encoded_ak = gt_tok.encode_batch(
                            _arrow_strings_to_ak(slab.cast(pa.large_string())), parallel=parallel
                        )
                    except TypeError:
                        encoded_ak = gt_tok.encode_batch(slab.to_pylist(), parallel=parallel)
                    flat_u32 = np.asarray(ak.flatten(encoded_ak), dtype=np.uint32)
                    counts_i64 = np.asarray(ak.num(encoded_ak), dtype=np.int64)
                else:
                    flat_u32, counts_i64 = _encode_slab_hf_fast(backend, slab, parallel)
                slab_table, n_kept = pack_flat_u32_to_table(
                    flat_u32,
                    counts_i64,
                    cap=cap,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    n_threads=effective_threads,
                    cpp_ext=cpp_ext,
                )
                if n_kept > 0:
                    tables.append(slab_table)
                    kept_total += n_kept
            table = (
                pa.concat_tables(tables)
                if len(tables) > 1
                else (
                    tables[0]
                    if tables
                    else pack_flat_u32_to_table(
                        np.empty(0, dtype=np.uint32),
                        np.empty(0, dtype=np.int64),
                        cap=cap,
                        eos_id=eos_id,
                        add_eos=add_eos,
                        n_threads=1,
                    )[0]
                )
            )

    logger.info(f"[{operation_name}] Main (rank {rank}) completed")

    if original_len > 0 and kept_total == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    report_rejected_rows(
        original_len, kept_total, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    )

    key_raw = (
        f"batched_text_{rank_stable_dataset_id(dataset)}_{getattr(raw_tokenizer, 'name_or_path', '')}_"
        f"{len(raw_tokenizer)}_{eos_id}_{config.max_length}_{config.append_eos}_{config.pack_sequences}_{split_name}"
    )
    return build_tokenized_dataset(table, key_raw=key_raw, stamp_fn=stamp_cache_key)
