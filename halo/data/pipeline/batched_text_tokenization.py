"""Batched Arrow-native raw-text tokenization: encodes string columns straight to flat ``input_ids`` and shared-offset
``attention_mask`` Arrow arrays, using equivalence-verified ``gigatoken`` (when installed and matching) or the fast
Rust ``tokenizers`` batch encoder."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable

try:
    import awkward as ak
except ImportError:
    ak = None

from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.runtime.ranks import get_global_rank, launcher_global_world_size

logger = logging.getLogger(__name__)

# Maximum UTF-8 bytes combined into one Arrow string slab (stays well below the 2 GiB int32 string offset limit).
_MAX_SLAB_BYTES = 1 << 29

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
_MAX_SPECIAL_PROBES = 8

_PACK_C_SRC = r"""
#include <omp.h>
#include <stdint.h>
#include <string.h>

void pack_token_rows(
    const uint32_t* __restrict__ src,
    const int64_t* __restrict__ in_offs,
    const int64_t* __restrict__ row_indices,
    const int64_t* __restrict__ out_offs,
    int64_t n_kept,
    int64_t cap,
    int32_t eos_id,
    int add_eos,
    int n_threads,
    int32_t* __restrict__ dst_ids,
    int8_t* __restrict__ dst_mask
) {
    if (n_threads > 1) {
        omp_set_num_threads(n_threads);
    }
    #pragma omp parallel for if(n_threads > 1 && n_kept >= 256) schedule(static, 1024)
    for (int64_t i = 0; i < n_kept; ++i) {
        int64_t r = row_indices ? row_indices[i] : i;
        int64_t s = in_offs[r];
        int64_t len = in_offs[r + 1] - s;
        if (cap >= 0 && len > cap) {
            len = cap;
        }
        int64_t d = out_offs[i];
        if (len > 0) {
            memcpy(dst_ids + d, src + s, (size_t)len * sizeof(int32_t));
        }
        if (add_eos) {
            dst_ids[d + len] = eos_id;
        }
        int64_t total_row = len + (add_eos ? 1 : 0);
        if (total_row > 0) {
            memset(dst_mask + d, 1, (size_t)total_row);
        }
    }
}
"""

_pack_lock = threading.Lock()
_pack_fn: Any = False


def _get_pack_fn() -> Any:
    """Compile and cache the tiny C/OpenMP row packer once per process, or ``None`` if ``gcc`` is unavailable."""
    global _pack_fn
    if _pack_fn is not False:
        return _pack_fn
    with _pack_lock:
        if _pack_fn is not False:
            return _pack_fn
        fd, so_path = tempfile.mkstemp(suffix=".so", prefix="halo_tok_pack_")
        os.close(fd)
        try:
            subprocess.run(
                ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", "-x", "c", "-", "-o", so_path],
                input=_PACK_C_SRC.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            lib = ctypes.CDLL(so_path)
            fn = lib.pack_token_rows
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = None
            _pack_fn = fn
        except (OSError, subprocess.SubprocessError):
            _pack_fn = None
        finally:
            with contextlib.suppress(OSError):
                os.unlink(so_path)
        return _pack_fn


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


def _pack_flat_slab(
    flat_u32: np.ndarray,
    counts_i64: np.ndarray,
    *,
    cap: int,
    eos_id: int | None,
    add_eos: bool,
    n_threads: int,
) -> tuple[pa.Array, pa.Array, int]:
    """Assemble ``(input_ids, attention_mask, kept_rows)`` Arrow arrays from flat ``uint32`` ids and row lengths."""
    n_rows = len(counts_i64)
    in_offs = np.empty(n_rows + 1, dtype=np.int64)
    in_offs[0] = 0
    np.cumsum(counts_i64, out=in_offs[1:])

    eff_lens = np.minimum(counts_i64, max(0, cap)) if cap >= 0 else counts_i64
    out_lens = eff_lens + 1 if add_eos else eff_lens

    row_indices: np.ndarray | None = None
    if not add_eos and not bool(out_lens.all()):
        row_indices = np.flatnonzero(out_lens > 0).astype(np.int64, copy=False)
        out_lens = out_lens[row_indices]

    n_kept = len(out_lens)
    if n_kept == 0:
        empty_offs = pa.array(np.zeros(1, dtype=np.int32))
        return (
            pa.ListArray.from_arrays(empty_offs, pa.array(np.empty(0, dtype=np.int32))),
            pa.ListArray.from_arrays(empty_offs, pa.array(np.empty(0, dtype=np.int8))),
            0,
        )

    out_offs = np.empty(n_kept + 1, dtype=np.int64)
    out_offs[0] = 0
    np.cumsum(out_lens, out=out_offs[1:])
    total_tokens = int(out_offs[-1])

    # Zero-copy fast path when neither EOS nor truncation nor empty-row filtering changes the flat token buffer.
    if not add_eos and row_indices is None and total_tokens == len(flat_u32):
        dst_ids = flat_u32.view(np.int32)
        dst_mask = np.ones(total_tokens, dtype=np.int8)
    else:
        dst_ids = np.empty(total_tokens, dtype=np.int32)
        dst_mask = np.empty(total_tokens, dtype=np.int8)
        pack_fn = _get_pack_fn()
        if pack_fn is not None:
            pack_fn(
                flat_u32.ctypes.data_as(ctypes.c_void_p),
                in_offs.ctypes.data_as(ctypes.c_void_p),
                0 if row_indices is None else row_indices.ctypes.data_as(ctypes.c_void_p),
                out_offs.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int64(n_kept),
                ctypes.c_int64(cap),
                ctypes.c_int32(int(eos_id or 0)),
                ctypes.c_int(1 if add_eos else 0),
                ctypes.c_int(max(1, n_threads)),
                dst_ids.ctypes.data_as(ctypes.c_void_p),
                dst_mask.ctypes.data_as(ctypes.c_void_p),
            )
        else:
            dst_mask.fill(1)
            for i in range(n_kept):
                r = int(row_indices[i]) if row_indices is not None else i
                s = int(in_offs[r])
                ln = int(eff_lens[r])
                d = int(out_offs[i])
                if ln > 0:
                    dst_ids[d : d + ln] = flat_u32[s : s + ln].view(np.int32)
                if add_eos:
                    dst_ids[d + ln] = int(eos_id or 0)

    if total_tokens < (1 << 31):
        pa_offs = pa.array(out_offs.astype(np.int32, copy=False))
        list_cls = pa.ListArray
    else:
        pa_offs = pa.array(out_offs)
        list_cls = pa.LargeListArray
    return (
        list_cls.from_arrays(pa_offs, pa.array(dst_ids)),
        list_cls.from_arrays(pa_offs, pa.array(dst_mask)),
        n_kept,
    )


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

    backend = getattr(raw_tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "encode_batch_fast", None)):
        return None

    col = (
        dataset.data.column(config.text_field)
        if getattr(dataset, "_indices", None) is None
        else dataset.with_format("arrow")[config.text_field]
    )
    if isinstance(col, pa.Array):
        col = pa.chunked_array([col])
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None

    allowed_cpus = _clamp_process_threads_to_affinity()
    effective_threads = min(resolve_map_num_proc(config.num_proc), allowed_cpus)
    parallel = effective_threads > 1

    operation_name = f"map operation (tokenizing {split_name})"
    rank = get_global_rank()
    logger.info(f"[{operation_name}] Main (rank {rank})...")

    if col.null_count == 0 and pc.min(pc.binary_length(col)).as_py() > 0:
        non_empty = col
    else:
        valid_mask = pc.and_kleene(pc.is_valid(col), pc.greater(pc.binary_length(col), 0))
        non_empty = pc.filter(col, valid_mask)

    gt_tok = _resolve_verified_gigatoken(raw_tokenizer, config)
    eos_id = raw_tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else -1

    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    kept_total = 0

    for slab in _iter_string_slabs(non_empty):
        if len(slab) == 0:
            continue
        if gt_tok is not None and ak is not None:
            try:
                encoded_ak = gt_tok.encode_batch(_arrow_strings_to_ak(slab), parallel=parallel)
            except TypeError:
                encoded_ak = gt_tok.encode_batch(slab.to_pylist(), parallel=parallel)
            flat_u32 = np.asarray(ak.flatten(encoded_ak), dtype=np.uint32)
            counts_i64 = np.asarray(ak.num(encoded_ak), dtype=np.int64)
        else:
            flat_u32, counts_i64 = _encode_slab_hf_fast(backend, slab, parallel)
        ids_arr, mask_arr, n_kept = _pack_flat_slab(
            flat_u32,
            counts_i64,
            cap=cap,
            eos_id=eos_id,
            add_eos=add_eos,
            n_threads=effective_threads,
        )
        if n_kept > 0:
            id_chunks.append(ids_arr)
            mask_chunks.append(mask_arr)
            kept_total += n_kept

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

    table = pa.Table.from_arrays(
        [pa.chunked_array(id_chunks), pa.chunked_array(mask_chunks)],
        names=["input_ids", "attention_mask"],
    )
    tokenized = Dataset(InMemoryTable(table))
    key_raw = (
        f"batched_text_{rank_stable_dataset_id(dataset)}_{getattr(raw_tokenizer, 'name_or_path', '')}_"
        f"{len(raw_tokenizer)}_{eos_id}_{config.max_length}_{config.append_eos}_{config.pack_sequences}_{split_name}"
    )
    stamp_cache_key(tokenized, f"cache-{hashlib.md5(key_raw.encode()).hexdigest()}.arrow")
    return tokenized
