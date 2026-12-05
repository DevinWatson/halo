"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
import sys
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.modeling_flash_attention_utils as flash_utils
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.integrations.flash_attention import flash_attention_forward as _stock_fa_forward

from halo.kernels.nemotron_sm90_ptx_ssd import (
    _is_plain_bf16_linear,
    _resolve_norm_ngroups,
    _sm90_ready,
    _wgmma_sm90_ready,
    prewarm_sm90_ext,
    sm90_fused_mamba2_core,
    sm90_fused_nemotron_mlp,
    sm90_mamba2_ssd,
    sm90_relu2,
    sm90_replay_fa3,
    sm90_replay_linear,
    sm90_rmsnorm_gated,
)
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


def _sm90_ssd_aligned(*tensors: torch.Tensor) -> bool:
    """Whether the state-space kernels can read these tensors: they take 8 bf16 values in one 16-byte access, so the
    last dimension must be a multiple of 8 and contiguous, every other stride a multiple of 8 elements, and the base
    pointer 16-byte aligned. Anything else takes Halo's own scan."""
    return all(
        (t.shape[-1] & 7) == 0
        and t.stride(-1) == 1
        and all((stride & 7) == 0 for stride in t.stride()[:-1])
        and (t.data_ptr() & 15) == 0
        for t in tensors
    )


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16.
    On Hopper BF16 with chunk_size in (64, 128), head_dim <= 64, state_size <= 128, routes directly through
    our zero-spill 88-HGMMA raw PTX Mamba-2 SSD kernel (handles packed documents via seq_idx natively)."""
    if (
        hidden_states.dtype == torch.bfloat16
        and B.dtype == torch.bfloat16
        and C.dtype == torch.bfloat16
        and hidden_states.shape[-1] <= 64
        and B.shape[-1] == 128
        and chunk_size in (64, 128)
        and _wgmma_sm90_ready(hidden_states)
        and _sm90_ssd_aligned(hidden_states, B, C)
    ):
        return sm90_mamba2_ssd(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            D=D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            seq_idx=seq_idx,
        )
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if (
            nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
            and cache is None
            and (
                attention_mask is None
                or (attention_mask.ndim == 2 and attention_mask.shape == hidden_states.shape[:2])
            )
            and kwargs.get("cache_params") is None
            and kwargs.get("past_key_values") is None
            and not kwargs.get("use_cache", False)
            and hidden_states.dtype == torch.bfloat16
            and _wgmma_sm90_ready(hidden_states)
        ):
            cfg = getattr(self, "_sm90_cfg", None)
            if cfg is None:
                d_in = int(getattr(self, "intermediate_size", getattr(self, "d_inner", 0)) or self.norm.weight.numel())
                c_dim = int(getattr(self, "conv_dim", 0) or self.conv1d.weight.shape[0])
                nh = int(getattr(self, "num_heads", 0) or self.A_log.numel())
                hd, ng = int(getattr(self, "head_dim", 0) or (d_in // nh)), int(getattr(self, "n_groups", 0))
                ss, cs = int(getattr(self, "ssm_state_size", 0)), int(getattr(self, "chunk_size", 128))
                n_ng = _resolve_norm_ngroups(self.norm, d_in, ng) if d_in > 0 and ng > 0 else 1
                ok = (
                    getattr(self, "activation", "silu") in ("silu", "swish")
                    and int(self.conv1d.weight.shape[-1]) == 4
                    and hd <= 64
                    and ss == 128
                    and (hd & 7) == 0
                    and (ss & 7) == 0
                    and cs in (64, 128)
                    and ng > 0
                    and (c_dim & 7) == 0
                    and ((d_in | nh) & 3) == 0
                    and d_in == nh * hd
                    and d_in // n_ng == 512
                    and c_dim == d_in + 2 * ng * ss
                )
                if ok:
                    eps = float(getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-5)))
                    nbg = bool(getattr(self.norm, "norm_before_gate", False))
                    dlim = tuple(getattr(self, "time_step_limit", (0.0, float("inf"))))
                    cfg = (d_in, c_dim, nh, hd, ng, n_ng, ss, cs, float(dlim[0]), float(dlim[1]), eps, nbg, True, True)
                else:
                    cfg = False
                self._sm90_cfg = cfg
            if cfg:
                inp = (
                    nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
                    if attention_mask is not None
                    else hidden_states
                )
                scope = active_recompute_scope()
                use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
                is_rec = bool(scope is not None and scope.is_recompute)
                if use_slot and _is_plain_bf16_linear(self.in_proj):
                    proj = sm90_replay_linear(inp, self.in_proj.weight, scope.slot(self, "mamba_in_proj"), is_rec)
                else:
                    proj = self.in_proj(inp)
                if proj.shape[-1] == cfg[0] + cfg[1] + cfg[2]:
                    core_slot = scope.slot(self, "mamba_core") if use_slot else None
                    core_out = sm90_fused_mamba2_core(
                        proj,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        self.A_log,
                        self.D,
                        getattr(self, "dt_bias", None),
                        self.norm.weight,
                        kwargs.get("seq_idx"),
                        cfg,
                        attention_mask,
                        core_slot,
                        is_rec,
                    )
                    if use_slot and _is_plain_bf16_linear(self.out_proj):
                        return sm90_replay_linear(
                            core_out, self.out_proj.weight, scope.slot(self, "mamba_out_proj"), is_rec
                        )
                    return self.out_proj(core_out)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_rmsnorm_gated() -> None:
    norm_cls = getattr(nemotron_modeling, "NemotronHRMSNormGated", None)
    if norm_cls is None or getattr(norm_cls, "_halo_sm90_ptx_patched", False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        if (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim in (2, 3)
            and (hidden_states.shape[-1] & 7) == 0
            and _sm90_ready(hidden_states)
        ):
            ng = _resolve_norm_ngroups(self, hidden_states.shape[-1], 1)
            if hidden_states.shape[-1] // ng == 512:
                eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5)))
                nbg = bool(getattr(self, "norm_before_gate", False))
                return sm90_rmsnorm_gated(hidden_states, gate, self.weight, eps=eps, ngroups=ng, norm_before_gate=nbg)
        return original_forward(self, hidden_states, gate=gate)

    patch_layer_forward(norm_cls, forward)
    norm_cls._halo_sm90_ptx_patched = True


def _patch_nemotron_mlp() -> None:
    mlp_cls = getattr(nemotron_modeling, "NemotronHMLP", None)
    if mlp_cls is None or getattr(mlp_cls, "_halo_sm90_ptx_patched", False):
        return
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.dtype == torch.bfloat16
            and hasattr(self, "up_proj")
            and hasattr(self, "down_proj")
            and type(getattr(self, "act_fn", None)).__name__ == "ReLUSquaredActivation"
            and _sm90_ready(x)
        ):
            if (
                _is_plain_bf16_linear(self.up_proj)
                and _is_plain_bf16_linear(self.down_proj)
                and (self.up_proj.out_features & 7) == 0
            ):
                scope = active_recompute_scope()
                use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
                slot = scope.slot(self, "nemotron_mlp") if use_slot else None
                return sm90_fused_nemotron_mlp(
                    x, self.up_proj.weight, self.down_proj.weight, slot, bool(scope is not None and scope.is_recompute)
                )
            return self.down_proj(sm90_relu2(self.up_proj(x)))
        return original_forward(self, x)

    patch_layer_forward(mlp_cls, forward)
    mlp_cls._halo_sm90_ptx_patched = True


_FA3_OPS = None


def _load_fa3_ops():
    global _FA3_OPS
    if _FA3_OPS is not None:
        return _FA3_OPS if _FA3_OPS is not False else None
    try:
        (flash_fn, _, _, pad_fn, unpad_fn), _ = flash_utils.lazy_import_flash_attention("flash_attention_3")
        fa3_mod = sys.modules.get(flash_fn.__module__)
        fa3_fwd = getattr(fa3_mod, "_flash_attn_forward", None)
        fa3_bwd = getattr(fa3_mod, "_flash_attn_backward", None)
        if fa3_fwd is None or fa3_bwd is None:
            _FA3_OPS = False
            return None
        _FA3_OPS = (fa3_fwd, fa3_bwd, pad_fn, unpad_fn, bool(flash_utils.flash_attn_supports_top_left_mask()))
        return _FA3_OPS
    except (ImportError, AttributeError, RuntimeError):
        _FA3_OPS = False
        return None


def _patch_nemotron_attention() -> None:
    attn_cls = getattr(nemotron_modeling, "NemotronHAttention", None)
    if attn_cls is None or getattr(attn_cls, "_halo_sm90_ptx_patched", False):
        return
    original_forward = attn_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor, attention_mask=None, cache=None, **kwargs):
        scope = active_recompute_scope()
        use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
        if (
            use_slot
            and cache is None
            and kwargs.get("past_key_values") is None
            and kwargs.get("cache_params") is None
            and not kwargs.get("use_cache", False)
            and hidden_states.dtype == torch.bfloat16
            and _wgmma_sm90_ready(hidden_states)
        ):
            is_rec = scope.is_recompute
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_raw = (
                sm90_replay_linear(hidden_states, self.q_proj.weight, scope.slot(self, "attn_q"), is_rec)
                if _is_plain_bf16_linear(self.q_proj)
                else self.q_proj(hidden_states)
            )
            k_raw = (
                sm90_replay_linear(hidden_states, self.k_proj.weight, scope.slot(self, "attn_k"), is_rec)
                if _is_plain_bf16_linear(self.k_proj)
                else self.k_proj(hidden_states)
            )
            v_raw = (
                sm90_replay_linear(hidden_states, self.v_proj.weight, scope.slot(self, "attn_v"), is_rec)
                if _is_plain_bf16_linear(self.v_proj)
                else self.v_proj(hidden_states)
            )
            q_bshd = q_raw.view(hidden_shape)
            k_bshd = k_raw.view(hidden_shape)
            v_bshd = v_raw.view(hidden_shape)
            attention_interface = nemotron_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, nemotron_modeling.eager_attention_forward
            )
            fa3_ops = (
                _load_fa3_ops()
                if (
                    self.config._attn_implementation == "flash_attention_3"
                    and attention_interface is _stock_fa_forward
                    and not kwargs.get("output_attentions", False)
                    and kwargs.get("sliding_window") is None
                    and kwargs.get("softcap") is None
                    and kwargs.get("s_aux") is None
                    and kwargs.get("block_table") is None
                    and kwargs.get("k_cache") is None
                    and kwargs.get("v_cache") is None
                    and not (self.training and self.attention_dropout > 0.0)
                    and (attention_mask is None or attention_mask.ndim == 2)
                    and q_bshd.dtype == torch.bfloat16
                    and k_bshd.dtype == torch.bfloat16
                    and v_bshd.dtype == torch.bfloat16
                )
                else None
            )
            if fa3_ops is not None:
                fa3_fwd, fa3_bwd, pad_fn, unpad_fn, top_left = fa3_ops
                bsz, seq_len = q_bshd.shape[0], q_bshd.shape[1]
                is_c = kwargs.get("is_causal")
                causal = (self.is_causal if is_c is None else bool(is_c)) and not (top_left and seq_len == 1)
                det = (
                    bool(kwargs["deterministic"])
                    if kwargs.get("deterministic") is not None
                    else bool(flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled())
                )
                fa3_slot = scope.slot(self, "attn_fa3")
                cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
                mq, mk = kwargs.get("max_length_q"), kwargs.get("max_length_k")
                if attention_mask is not None:
                    qu, ku, vu, idx_q, (cu_q, cu_k), (mq, mk) = flash_utils._upad_input(
                        q_bshd, k_bshd, v_bshd, attention_mask, seq_len, unpad_fn
                    )
                    if cu_q.dtype != torch.int32:
                        cu_q = cu_q.to(torch.int32)
                    cu_k = cu_q if cu_k is cu_q else (cu_k.to(torch.int32) if cu_k.dtype != torch.int32 else cu_k)
                    mq_i = int(mq)
                    mk_i = mq_i if mk is mq else int(mk)
                    ou = sm90_replay_fa3(
                        qu,
                        ku,
                        vu,
                        cu_q,
                        cu_k,
                        mq_i,
                        mk_i,
                        self.scaling,
                        causal,
                        det,
                        fa3_slot,
                        is_rec,
                        fa3_fwd,
                        fa3_bwd,
                    )
                    attn_output = pad_fn(ou, idx_q, bsz, seq_len)
                elif cu_q is not None and cu_k is not None and mq is not None and mk is not None:
                    qu = q_bshd.reshape(-1, q_bshd.size(-2), q_bshd.size(-1))
                    ku = k_bshd.reshape(-1, k_bshd.size(-2), k_bshd.size(-1))
                    vu = v_bshd.reshape(-1, v_bshd.size(-2), v_bshd.size(-1))
                    if cu_q.dtype != torch.int32:
                        cu_q = cu_q.to(torch.int32)
                    cu_k = cu_q if cu_k is cu_q else (cu_k.to(torch.int32) if cu_k.dtype != torch.int32 else cu_k)
                    mq_i = int(mq)
                    mk_i = mq_i if mk is mq else int(mk)
                    ou = sm90_replay_fa3(
                        qu,
                        ku,
                        vu,
                        cu_q,
                        cu_k,
                        mq_i,
                        mk_i,
                        self.scaling,
                        causal,
                        det,
                        fa3_slot,
                        is_rec,
                        fa3_fwd,
                        fa3_bwd,
                    )
                    attn_output = ou.view(bsz, seq_len, -1, self.head_dim)
                elif flash_utils._is_packed_sequence(kwargs.get("position_ids"), bsz):
                    qu, ku, vu, (cu_q, cu_k), (mq, mk) = flash_utils._prepare_from_posids(
                        q_bshd, k_bshd, v_bshd, kwargs["position_ids"]
                    )
                    mq_i = int(mq)
                    mk_i = mq_i if mk is mq else int(mk)
                    ou = sm90_replay_fa3(
                        qu,
                        ku,
                        vu,
                        cu_q,
                        cu_k,
                        mq_i,
                        mk_i,
                        self.scaling,
                        causal,
                        det,
                        fa3_slot,
                        is_rec,
                        fa3_fwd,
                        fa3_bwd,
                    )
                    attn_output = ou.view(bsz, seq_len, -1, self.head_dim)
                else:
                    attn_output = sm90_replay_fa3(
                        q_bshd,
                        k_bshd,
                        v_bshd,
                        None,
                        None,
                        None,
                        None,
                        self.scaling,
                        causal,
                        det,
                        fa3_slot,
                        is_rec,
                        fa3_fwd,
                        fa3_bwd,
                    )
                attn_weights = None
            else:
                attn_output, attn_weights = attention_interface(
                    self,
                    q_bshd.transpose(1, 2),
                    k_bshd.transpose(1, 2),
                    v_bshd.transpose(1, 2),
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    **kwargs,
                )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = (
                sm90_replay_linear(attn_output, self.o_proj.weight, scope.slot(self, "attn_o"), is_rec)
                if _is_plain_bf16_linear(self.o_proj)
                else self.o_proj(attn_output)
            )
            return attn_output, attn_weights
        return original_forward(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

    patch_layer_forward(attn_cls, forward)
    attn_cls._halo_sm90_ptx_patched = True


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _warm_sm90_extension(model: nn.Module) -> None:
    """Loads the SM90+ extension when a CUDA ``model`` holds a Mamba mixer, so it never compiles mid-run."""
    if any(p.is_cuda for p in model.parameters()) and any(
        isinstance(module, nemotron_modeling.NemotronHMamba2Mixer) for module in model.modules()
    ):
        prewarm_sm90_ext()


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_rmsnorm_gated()
    _patch_nemotron_mlp()
    _patch_nemotron_attention()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(_warm_sm90_extension)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
