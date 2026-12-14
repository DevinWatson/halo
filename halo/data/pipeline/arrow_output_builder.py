"""Zero-copy Arrow C Stream Interface & fast ``datasets.Dataset`` output builder for batched text tokenization."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetInfo, Features, Sequence, Value
from datasets.table import InMemoryTable

_TOKENIZED_FEATURES_INT32 = Features(
    {"input_ids": Sequence(Value("int32")), "attention_mask": Sequence(Value("int8"))}
)
_TOKENIZED_INFO_INT32 = DatasetInfo(features=_TOKENIZED_FEATURES_INT32)
_DEFAULT_TARGET_CHUNKS = 64

_LAZY_PARQUET_SAFE_ATTRS = frozenset(
    {
        "_parquet_path",
        "_parquet_loader",
        "_parquet_num_rows",
        "_parquet_schema",
        "_parquet_metadata",
        "_parquet_column_names",
        "_parquet_materialized",
        "_parquet_features",
        "_materialize",
        "_fingerprint",
        "_indices",
        "_data_files",
        "_info",
        "_halo_cache_key",
        "__class__",
        "__dict__",
        "__len__",
        "__repr__",
        "__getitem__",
        "__iter__",
        "__getstate__",
        "num_rows",
        "column_names",
        "features",
        "info",
        "cache_files",
    }
)


def table_from_arrow_stream(stream_handle: Any) -> pa.Table:
    """Import an ``ArrowArrayStream`` (ctypes handle, raw C address, or PyCapsule) into a ``pa.Table`` zero-copy."""
    if hasattr(stream_handle, "address"):
        return pa.RecordBatchReader._import_from_c(int(stream_handle.address)).read_all()
    if isinstance(stream_handle, int):
        return pa.RecordBatchReader._import_from_c(stream_handle).read_all()
    return pa.RecordBatchReader._import_from_c_capsule(stream_handle).read_all()


def _build_table_from_flat_pyarrow(
    flat_i32: np.ndarray,
    offsets_i64: np.ndarray,
    *,
    target_chunks: int = _DEFAULT_TARGET_CHUNKS,
) -> pa.Table:
    """Pure-PyArrow zero-copy fallback: slices ``flat_i32`` into chunks sharing one small ``attention_mask`` buffer."""
    n_kept = len(offsets_i64) - 1
    if n_kept <= 0:
        empty_offs = pa.array(np.zeros(1, dtype=np.int32))
        return pa.Table.from_arrays(
            [
                pa.ListArray.from_arrays(empty_offs, pa.array(np.empty(0, dtype=np.int32))),
                pa.ListArray.from_arrays(empty_offs, pa.array(np.empty(0, dtype=np.int8))),
            ],
            names=["input_ids", "attention_mask"],
        )

    total_tokens = int(offsets_i64[-1] - offsets_i64[0])
    n_chunks = target_chunks if (target_chunks > 1 and total_tokens > (4 << 20) and n_kept >= target_chunks) else 1
    rows_per_chunk = (n_kept + n_chunks - 1) // n_chunks

    chunk_specs: list[tuple[int, int, int, int]] = []
    max_chunk_tokens = 0
    for r0 in range(0, n_kept, rows_per_chunk):
        r1 = min(n_kept, r0 + rows_per_chunk)
        base = int(offsets_i64[r0])
        nt = int(offsets_i64[r1] - base)
        chunk_specs.append((r0, r1, base, nt))
        if nt > max_chunk_tokens:
            max_chunk_tokens = nt

    pa_ones = pa.array(np.ones(max_chunk_tokens, dtype=np.int8))
    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for r0, r1, base, nt in chunk_specs:
        rel_offs = offsets_i64[r0 : r1 + 1] - base
        if nt < (1 << 31):
            pa_offs = pa.array(rel_offs.astype(np.int32, copy=False))
            list_cls = pa.ListArray
        else:
            pa_offs = pa.array(rel_offs)
            list_cls = pa.LargeListArray
        id_chunks.append(list_cls.from_arrays(pa_offs, pa.array(flat_i32[base : base + nt])))
        mask_chunks.append(list_cls.from_arrays(pa_offs, pa_ones.slice(0, nt)))

    return pa.Table.from_arrays(
        [pa.chunked_array(id_chunks), pa.chunked_array(mask_chunks)],
        names=["input_ids", "attention_mask"],
    )


def pack_flat_u32_to_table(
    flat_u32: np.ndarray,
    counts_i64: np.ndarray,
    *,
    cap: int,
    eos_id: int | None,
    add_eos: bool,
    n_threads: int,
    cpp_ext: Any = None,
    target_chunks: int = _DEFAULT_TARGET_CHUNKS,
) -> tuple[pa.Table, int]:
    """Pack flat ``uint32`` token IDs and ``int64`` per-row counts into ``(pa.Table, n_kept)``."""
    n_rows = len(counts_i64)
    if n_rows == 0:
        return _build_table_from_flat_pyarrow(np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int64)), 0

    flat_c = np.ascontiguousarray(flat_u32, dtype=np.uint32)
    counts_c = np.ascontiguousarray(counts_i64, dtype=np.int64)

    if not add_eos and bool(counts_c.all()) and (cap < 0 or int(counts_c.max()) <= cap):
        offs = np.empty(n_rows + 1, dtype=np.int64)
        offs[0] = 0
        np.cumsum(counts_c, out=offs[1:])
        return _build_table_from_flat_pyarrow(flat_c.view(np.int32), offs, target_chunks=target_chunks), n_rows

    if cpp_ext is not None:
        stream_cap, n_kept = cpp_ext.pack_flat_u32_to_stream(
            flat_c,
            counts_c,
            int(cap),
            int(eos_id or 0),
            1 if add_eos else 0,
            max(1, int(n_threads)),
            int(target_chunks),
        )
        return table_from_arrow_stream(stream_cap), int(n_kept)

    in_offs = np.empty(n_rows + 1, dtype=np.int64)
    in_offs[0] = 0
    np.cumsum(counts_c, out=in_offs[1:])
    eff_lens = np.minimum(counts_c, max(0, cap)) if cap >= 0 else counts_c
    out_lens = eff_lens + 1 if add_eos else eff_lens
    row_indices = None if (add_eos or bool(out_lens.all())) else np.flatnonzero(out_lens > 0)
    if row_indices is not None:
        out_lens = out_lens[row_indices]
    n_kept = len(out_lens)
    if n_kept == 0:
        return _build_table_from_flat_pyarrow(np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int64)), 0

    out_offs = np.empty(n_kept + 1, dtype=np.int64)
    out_offs[0] = 0
    np.cumsum(out_lens, out=out_offs[1:])
    dst_ids = np.empty(int(out_offs[-1]), dtype=np.int32)
    for i in range(n_kept):
        r = int(row_indices[i]) if row_indices is not None else i
        s = int(in_offs[r])
        ln = int(eff_lens[r])
        d = int(out_offs[i])
        if ln > 0:
            dst_ids[d : d + ln] = flat_c[s : s + ln].view(np.int32)
        if add_eos:
            dst_ids[d + ln] = int(eos_id or 0)
    return _build_table_from_flat_pyarrow(dst_ids, out_offs, target_chunks=target_chunks), n_kept


def build_tokenized_dataset(
    table: pa.Table,
    *,
    key_raw: str,
    stamp_fn: Any = None,
) -> Dataset:
    """Wrap a tokenized ``(input_ids, attention_mask)`` ``pa.Table`` into a ``datasets.Dataset`` in <1 ms."""
    md5_hex = hashlib.md5(key_raw.encode()).hexdigest()
    fingerprint = md5_hex[:16]
    info = _TOKENIZED_INFO_INT32 if table.schema == _TOKENIZED_INFO_INT32.features.arrow_schema else None
    tokenized = Dataset(InMemoryTable(table), info=info, fingerprint=fingerprint)
    if stamp_fn is not None:
        stamp_fn(tokenized, f"cache-{md5_hex}.arrow")
    return tokenized


def fast_dataset_from_parquet_table(table: pa.Table, path: str) -> Dataset:
    """Wrap a freshly read local Parquet ``pa.Table`` into a ``datasets.Dataset`` without full-table hashing."""
    st = os.stat(path)
    key = (
        f"parquet:{os.path.abspath(path)}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:"
        f"{st.st_ctime_ns}:{table.num_rows}:{','.join(table.column_names)}"
    )
    fingerprint = hashlib.md5(key.encode()).hexdigest()[:16]
    return Dataset(InMemoryTable(table), fingerprint=fingerprint)


class _LazyParquetDataset(Dataset):
    """Lazy local-Parquet ``Dataset``: reads only the footer on load and materializes Arrow on demand.

    Raw-text tokenization can consume ``_parquet_path`` directly through the L2-hot fused Snappy->Tekken
    streaming pipeline without allocating or touching an intermediate uncompressed Arrow string table.
    """

    def __init__(self, path: str, loader_fn: Callable[[str], pa.Table]) -> None:
        st = os.stat(path)
        pf = pq.ParquetFile(path, memory_map=True)
        schema = pf.schema_arrow
        metadata = pf.metadata
        num_rows = int(metadata.num_rows)
        col_names = list(schema.names)
        key = (
            f"parquet:{os.path.abspath(path)}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:"
            f"{st.st_ctime_ns}:{num_rows}:{','.join(col_names)}"
        )
        fingerprint = hashlib.md5(key.encode()).hexdigest()[:16]
        object.__setattr__(self, "_parquet_path", path)
        object.__setattr__(self, "_parquet_loader", loader_fn)
        object.__setattr__(self, "_parquet_num_rows", num_rows)
        object.__setattr__(self, "_parquet_schema", schema)
        object.__setattr__(self, "_parquet_metadata", metadata)
        object.__setattr__(self, "_parquet_column_names", col_names)
        object.__setattr__(self, "_parquet_materialized", False)
        object.__setattr__(self, "_parquet_features", None)
        object.__setattr__(self, "_fingerprint", fingerprint)
        object.__setattr__(self, "_indices", None)
        object.__setattr__(self, "_data_files", [])
        object.__setattr__(self, "_info", None)

    def _materialize(self) -> None:
        if object.__getattribute__(self, "_parquet_materialized"):
            return
        path = object.__getattribute__(self, "_parquet_path")
        loader = object.__getattribute__(self, "_parquet_loader")
        fp = object.__getattribute__(self, "_fingerprint")
        info = object.__getattribute__(self, "_info")
        table = loader(path)
        object.__setattr__(self, "_parquet_materialized", True)
        for attr in (
            "_parquet_path",
            "_parquet_loader",
            "_parquet_num_rows",
            "_parquet_schema",
            "_parquet_metadata",
            "_parquet_column_names",
            "_parquet_materialized",
            "_parquet_features",
        ):
            self.__dict__.pop(attr, None)
        object.__setattr__(self, "__class__", Dataset)
        Dataset.__init__(self, InMemoryTable(table), info=info, fingerprint=fp)

    def __getattribute__(self, name: str) -> Any:
        if name not in _LAZY_PARQUET_SAFE_ATTRS and not object.__getattribute__(self, "_parquet_materialized"):
            object.__getattribute__(self, "_materialize")()
        return object.__getattribute__(self, name)

    def __len__(self) -> int:
        if not object.__getattribute__(self, "_parquet_materialized"):
            return object.__getattribute__(self, "_parquet_num_rows")
        return super().__len__()

    @property
    def num_rows(self) -> int:
        if not object.__getattribute__(self, "_parquet_materialized"):
            return object.__getattribute__(self, "_parquet_num_rows")
        return super().num_rows

    @property
    def column_names(self) -> list[str]:
        if not object.__getattribute__(self, "_parquet_materialized"):
            return list(object.__getattribute__(self, "_parquet_column_names"))
        return super().column_names

    @property
    def features(self) -> Features:
        if not object.__getattribute__(self, "_parquet_materialized"):
            feats = object.__getattribute__(self, "_parquet_features")
            if feats is None:
                feats = Features.from_arrow_schema(object.__getattribute__(self, "_parquet_schema"))
                object.__setattr__(self, "_parquet_features", feats)
            return feats
        return super().features

    @property
    def info(self) -> DatasetInfo:
        if not object.__getattribute__(self, "_parquet_materialized"):
            info = object.__getattribute__(self, "_info")
            if info is None:
                info = DatasetInfo(features=self.features)
                object.__setattr__(self, "_info", info)
            return info
        return super().info

    @property
    def cache_files(self) -> list[dict[str, Any]]:
        if not object.__getattribute__(self, "_parquet_materialized"):
            return []
        return super().cache_files

    def __getitem__(self, key: Any) -> Any:
        self._materialize()
        return Dataset.__getitem__(self, key)

    def __iter__(self) -> Any:
        self._materialize()
        return Dataset.__iter__(self)

    def __getstate__(self) -> Any:
        self._materialize()
        return Dataset.__getstate__(self)

    def __reduce_ex__(self, protocol: Any) -> Any:
        self._materialize()
        return Dataset.__reduce_ex__(self, protocol)

    def __repr__(self) -> str:
        if not object.__getattribute__(self, "_parquet_materialized"):
            return f"Dataset({{\n    features: {self.column_names},\n    num_rows: {len(self)}\n}})"
        return super().__repr__()


def lazy_dataset_from_parquet_file(path: str, loader_fn: Callable[[str], pa.Table]) -> Dataset:
    """Return a lazy ``Dataset`` backed by local Parquet ``path``, materializing on demand via ``loader_fn``."""
    return _LazyParquetDataset(path, loader_fn)
