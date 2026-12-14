"""Meta Muse Glimmer Hopper sm_90a optimizations: SMEM-cached centered/weightless RMSNorms & fused post-norm+residual+
pre-norm, register-cached QK-norm+RoPE+V, direct Hopper FA3, fused gated-attn+o_proj, packed frozen-base + packed lora_A
projections with 1-launch rank-16 LoRA-B epilogues, fused GateUp+LoRA-B+SwiGLU+Down recompute, and softcap FLCE."""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
except ImportError:
    muse_modeling = None

from halo.kernels.muse_sm90_ptx import (
    get_muse_ptx_module,
    is_hopper_cuda,
    muse_gate_sigmoid_mul,
    muse_packed_swiglu,
    muse_post_norm_res_pre_norm,
    muse_qknorm_rope_bshd,
    muse_rmsnorm,
    muse_softcap_flce,
    scaled_mm,
    tuning,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import (
    active_recompute_scope,
    install_recompute_scopes,
    patch_layer_forward,
    rescope_on_reenable,
)
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_fa3_funcs: tuple[Any, Any, Any, Any] | None = None
_fa3_checked: bool = False
_patches_applied: bool = False
_PACKED_ATTRS = ("_muse_packed_qkvg", "_muse_packed_gu", "_muse_packed_a_qkvg", "_muse_packed_a_gu")
_replay_headroom_bytes: dict[int, int] = {}
_step_headroom_bytes: dict[int, int] = {}
_replay_live_bytes: dict[int, int] = {}
_gc_skip_count: dict[int, int] = {}
_logged_budget: dict[int, tuple[int, int]] = {}

_GIB = 1024**3
# Muse Glimmer 30B, hidden size 6656, bf16 LoRA run with gradient checkpointing on and chunked softcap FLCE.
# Peak allocated memory of the checkpointed step (zero replay, zero skipped layers) grows with the token count:
# 63.23 GiB at 8,192 tokens and 72.24 GiB at 16,384 tokens (head_peak_allocated_gib in
# artifacts/muse_glimmer_30b_sft_lora_1gpu_result.json), about 1.13 MiB per token.
_CKPT_STEP_BYTES_PER_TOKEN = int((72.24 - 63.23) * _GIB / (16384 - 8192))
# Per-token cost of keeping one layer's activations for replay and without checkpointing, and the backward reserve
# (a fixed part for the 1 GiB chunked-FLCE buffer and backward workspace on top of live free headroom, plus a multiple
# of one hidden-state tensor). Fitted by hand on one H100 80GB; they are not derived from the committed artifact.
_REPLAY_BYTES_PER_TOKEN_PER_LAYER = 132 * 1024
_NOGC_BYTES_PER_TOKEN_PER_LAYER = 240 * 1024
_BWD_RESERVE_FIXED_BYTES = int(3.0 * _GIB)
_BWD_RESERVE_HIDDEN_STATES = 46


def _live_headroom(device: torch.device) -> int:
    """Bytes this process can still allocate on ``device``: free device memory plus what its allocator holds unused."""
    return (
        torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    )


def _multi_rank() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def _step_fits(headroom: int, n_tokens: int) -> bool:
    """Whether the checkpointed step itself fits: below this, nothing is spent on speed."""
    return headroom >= 0 and n_tokens >= 0 and headroom >= n_tokens * _CKPT_STEP_BYTES_PER_TOKEN


def _backward_reserve(x_bytes: int) -> int:
    return _BWD_RESERVE_FIXED_BYTES + _BWD_RESERVE_HIDDEN_STATES * x_bytes


def _skippable_layers(headroom: int, n_tokens: int, num_layers: int, x_bytes: int) -> int:
    """How many leading layers can run without checkpointing while the rest still fit full replay."""
    if n_tokens <= 0 or num_layers <= 0 or not _step_fits(headroom, n_tokens):
        return 0
    avail = headroom - (max(0, num_layers - 1) * x_bytes + _backward_reserve(x_bytes))
    replay_per_layer = n_tokens * _REPLAY_BYTES_PER_TOKEN_PER_LAYER
    nogc_per_layer = n_tokens * _NOGC_BYTES_PER_TOKEN_PER_LAYER
    if avail <= num_layers * replay_per_layer:
        return 0
    return min(num_layers, (avail - num_layers * replay_per_layer) // (nogc_per_layer - replay_per_layer))


def _replay_slack(headroom: int, live: int, num_layers: int, k_skip: int, x_bytes: int) -> int:
    """Bytes left for another replay slot after the live ones, the remaining checkpoints and the backward reserve."""
    return headroom - (live + max(0, num_layers - 1 - k_skip) * x_bytes + _backward_reserve(x_bytes))


def _muse_should_skip_gc(layer: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Dynamic memory-budgeted selective GC skipping: upgrades layers to No-GC only when all remaining layers fit Replay."""
    layer_idx = getattr(layer, "_muse_layer_idx", -1)
    if not tuning["selective_gc"] or layer_idx < 0:
        return False
    hidden_states = args[0] if args else kwargs.get("hidden_states")
    if not (_is_plain_cuda_tensor(hidden_states) and is_hopper_cuda(hidden_states.device)):
        return False
    if _multi_rank():
        # Each rank reads its own free memory, and ranks that disagree on checkpointing would run different collectives.
        return False
    dev = hidden_states.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if layer_idx == 0:
        n_tokens = hidden_states.numel() // hidden_states.shape[-1]
        num_layers = getattr(layer, "_muse_num_layers", 52)
        headroom = _live_headroom(dev)
        _replay_headroom_bytes[idx] = _step_headroom_bytes[idx] = headroom
        x_bytes = hidden_states.numel() * hidden_states.element_size()
        k_skip = _skippable_layers(headroom, n_tokens, num_layers, x_bytes)
        _gc_skip_count[idx] = k_skip
        if _logged_budget.get(idx) != (n_tokens, k_skip) and is_global_main_process():
            _logged_budget[idx] = (n_tokens, k_skip)
            logger.info(
                "Muse Glimmer activation budget: %.1f GiB free for %d tokens (the checkpointed step needs %.1f GiB); "
                "%d of %d layers run without checkpointing.",
                headroom / _GIB,
                n_tokens,
                n_tokens * _CKPT_STEP_BYTES_PER_TOKEN / _GIB,
                k_skip,
                num_layers,
            )
    return layer_idx < _gc_skip_count.get(idx, 0)


class _ReplayLease:
    """Leak-proof O(1) pure-Python HBM lease for RecomputeScope replay slots (zero per-layer allocator mutex stalls)."""

    __slots__ = ("_idx", "_nbytes")

    def __init__(self, idx: int, nbytes: int) -> None:
        self._idx = idx
        self._nbytes = nbytes
        _replay_live_bytes[idx] = _replay_live_bytes.get(idx, 0) + nbytes

    def release(self) -> None:
        nb = self._nbytes
        if nb:
            self._nbytes = 0
            rem = _replay_live_bytes.get(self._idx, 0) - nb
            _replay_live_bytes[self._idx] = rem if rem > 0 else 0

    def __del__(self) -> None:
        self.release()


def _replay_light_bytes_per_layer(x_bytes: int) -> int:
    """Light-tier replay bytes per layer (qkvg + fa3 + o_proj + MLP out/h_gu/h_d ≈ 4x one hidden-state tensor)."""
    return 4 * x_bytes


def _acquire_replay_lease(
    x_2d: torch.Tensor,
    need_bytes: int,
    layer_idx: int,
    num_layers: int,
    *,
    reserve_bytes: int = 0,
) -> _ReplayLease | None:
    """HBM headroom gate: reads free memory at the first layer of a step and at the first checkpointed layer, not per
    layer, and hands out no slot when the checkpointed step alone would not fit.

    ``reserve_bytes`` keeps headroom untouched for higher-priority (lighter) replay slots in subsequent layers.
    """
    if not tuning["recompute_replay"] or layer_idx < 0:
        return None
    dev = x_2d.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    live = _replay_live_bytes.get(idx, 0)
    k_skip = _gc_skip_count.get(idx, 0)
    if live == 0 and (layer_idx == k_skip or layer_idx == 0 or idx not in _replay_headroom_bytes):
        _replay_headroom_bytes[idx] = _live_headroom(dev)
        if layer_idx == 0 or idx not in _step_headroom_bytes:
            _step_headroom_bytes[idx] = _replay_headroom_bytes[idx]
    if not _step_fits(_step_headroom_bytes[idx], x_2d.shape[0]):
        return None
    x_bytes = x_2d.numel() * x_2d.element_size()
    rem = _replay_slack(_replay_headroom_bytes[idx], live, num_layers, k_skip, x_bytes)
    if rem < need_bytes + reserve_bytes:
        return None
    return _ReplayLease(idx, need_bytes)


def _get_replay_arg(mod: nn.Module, name: str) -> tuple[dict[str, Any], bool, int, int] | None:
    scope = active_recompute_scope()
    if scope is None or not (scope.grad_enabled and mod.training):
        return None
    return (
        scope.slot(mod, name),
        scope.is_recompute,
        getattr(mod, "_muse_layer_idx", -1),
        getattr(mod, "_muse_num_layers", 52),
    )


def _get_rng_state(dev: torch.device) -> torch.Tensor:
    return torch.cuda.get_rng_state(dev) if dev.type == "cuda" else torch.get_rng_state()


def _set_rng_state(state: torch.Tensor, dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.set_rng_state(state, dev)
    else:
        torch.set_rng_state(state)


def _fused_dropout(x: torch.Tensor, keep_prob: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda:
        return torch._fused_dropout(x, keep_prob)
    return torch.native_dropout(x, 1.0 - keep_prob, True)


def _dropout_with_mask(x: torch.Tensor, p: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _fused_dropout(x, 1.0 - p)


def _regen_dropout(like: torch.Tensor, keep_prob: float, rng_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = like.device
    saved = _get_rng_state(dev)
    try:
        _set_rng_state(rng_state, dev)
        return _fused_dropout(like, keep_prob)
    finally:
        _set_rng_state(saved, dev)


def _regen_dropout_mask(like: torch.Tensor, keep_prob: float, rng_state: torch.Tensor) -> torch.Tensor:
    return _regen_dropout(like, keep_prob, rng_state)[1]


def _get_fa3_funcs() -> tuple[Any, Any, Any, Any] | None:
    """Resolve ``(flash_attn_func, flash_attn_varlen_func, _flash_attn_forward, _flash_attn_backward)`` once."""
    global _fa3_funcs, _fa3_checked
    if _fa3_checked:
        return _fa3_funcs
    _fa3_checked = True
    try:
        dense_fn = flash_kernel("flash_attention_3", varlen=False)
        varlen_fn = flash_kernel("flash_attention_3", varlen=True)
        fa3_mod = sys.modules.get(dense_fn.__module__)
        fa3_fwd = getattr(fa3_mod, "_flash_attn_forward", None) if fa3_mod is not None else None
        fa3_bwd = getattr(fa3_mod, "_flash_attn_backward", None) if fa3_mod is not None else None
        _fa3_funcs = (dense_fn, varlen_fn, fa3_fwd, fa3_bwd)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        _fa3_funcs = None
    return _fa3_funcs


def _is_plain_cuda_tensor(tensor: torch.Tensor | None) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and not hasattr(tensor, "_local_tensor")
        and type(tensor) in (torch.Tensor, nn.Parameter)
    )


def _extract_single_lora(linear: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Extract ``(W_base, A, B, scale, dropout_p)`` for an active single-adapter frozen-base PEFT LoRA linear."""
    if not (hasattr(linear, "base_layer") and hasattr(linear, "lora_A") and hasattr(linear, "lora_B")):
        return None
    if getattr(linear, "disable_adapters", False) or getattr(linear, "merged", False):
        return None
    active = getattr(linear, "active_adapters", None)
    if not active or len(active) != 1 or active[0] not in linear.lora_A or active[0] not in linear.lora_B:
        return None
    adapter = active[0]
    if getattr(linear, "use_dora", {}).get(adapter, False) or getattr(linear, "lora_magnitude_vector", None):
        return None
    base, lora_a, lora_b = linear.base_layer, linear.lora_A[adapter], linear.lora_B[adapter]
    if not (isinstance(base, nn.Linear) and isinstance(lora_a, nn.Linear) and isinstance(lora_b, nn.Linear)):
        return None
    if base.bias is not None or lora_a.bias is not None or lora_b.bias is not None:
        return None
    wb, wa, wb_l = base.weight, lora_a.weight, lora_b.weight
    if wb.requires_grad or not (
        _is_plain_cuda_tensor(wb) and _is_plain_cuda_tensor(wa) and _is_plain_cuda_tensor(wb_l)
    ):
        return None
    if wa.dtype != wb.dtype or wb_l.dtype != wb.dtype:
        return None
    drops = getattr(linear, "lora_dropout", None)
    drop_mod = drops[adapter] if (drops is not None and adapter in drops) else None
    drop_p = float(getattr(drop_mod, "p", 0.0)) if isinstance(drop_mod, nn.Dropout) else 0.0
    return wb, wa, wb_l, float(linear.scaling[adapter]), drop_p


def _resolve_packed_a(a_pack: torch.Tensor | None, a_list: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return zero-copy packed ``lora_A`` if all slice pointers still match ``a_pack``, else fallback to ``torch.cat``."""
    if len(a_list) == 1:
        return a_list[0]
    if a_pack is not None and tuning["packed_lora_a"]:
        base_ptr, row_bytes, r_off = a_pack.data_ptr(), a_pack.stride(0) * a_pack.element_size(), 0
        ok = True
        for a in a_list:
            if (
                a.data_ptr() != base_ptr + r_off * row_bytes
                or a.shape[1] != a_pack.shape[1]
                or a.dtype != a_pack.dtype
            ):
                ok = False
                break
            r_off += a.shape[0]
        if ok and r_off == a_pack.shape[0]:
            return a_pack
    return torch.cat(a_list, dim=0)


def _apply_lora_drop(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    return F.dropout(x, p=p, training=True) if (training and p > 0.0) else x


class _PackedFrozenLoRAFn(torch.autograd.Function):
    """Fused frozen-base + packed ``lora_A`` multi-projection LoRA linear (mixed LoRA, frozen, per-adapter dropout, RecomputeScope replay)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        x_lora: torch.Tensor,
        w_pack: torch.Tensor,
        a_pack: torch.Tensor | None,
        lora_specs: tuple[tuple[int, int, float] | tuple[int, int, float, float], ...],
        replay: tuple[dict[str, Any], bool, int, int] | None,
        *ab: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        same_x = x_lora is x
        xl_2d = x_2d if same_x else x_lora.reshape(-1, x_lora.shape[-1]).contiguous()
        a_list, b_list = ab[0::2], ab[1::2]
        ranks = tuple(a.shape[0] for a in a_list)
        specs = tuple((s[0], s[1], s[2], s[3] if len(s) > 3 else 0.0) for s in lora_specs)
        has_drop = any(s[3] > 0.0 for s in specs)
        rng_before: torch.Tensor | None = None
        if replay is not None and replay[1] and "y" in replay[0]:
            slot = replay[0]
            y, h_cat = slot.pop("y"), slot.pop("h_cat")
            rng_before = slot.pop("rng_before", None)
            rng_after = slot.pop("rng_after", None)
            if (lease := slot.pop("_lease", None)) is not None:
                lease.release()
            if rng_after is not None:
                _set_rng_state(rng_after, xl_2d.device)
        else:
            y = torch.mm(x_2d, w_pack.t())
            if has_drop:
                rng_before = _get_rng_state(xl_2d.device)
                h_cat = torch.empty((x_2d.shape[0], sum(ranks)), device=x_2d.device, dtype=x_2d.dtype)
                r_off = 0
                for (o_off, o_sz, sc, p_i), r_sz, a_w, b_w in zip(specs, ranks, a_list, b_list, strict=True):
                    h_i = h_cat[:, r_off : r_off + r_sz]
                    if p_i > 0.0:
                        x_dr, _ = _dropout_with_mask(xl_2d, p_i)
                        torch.mm(x_dr, a_w.t(), out=h_i)
                        del x_dr
                    else:
                        torch.mm(xl_2d, a_w.t(), out=h_i)
                    y[:, o_off : o_off + o_sz].addmm_(h_i, b_w.t(), beta=1.0, alpha=sc)
                    r_off += r_sz
            else:
                a_cat = _resolve_packed_a(a_pack, a_list)
                h_cat = torch.mm(xl_2d, a_cat.t())
                r_off = 0
                for (o_off, o_sz, sc, _), r_sz, b_w in zip(specs, ranks, b_list, strict=True):
                    y[:, o_off : o_off + o_sz].addmm_(h_cat[:, r_off : r_off + r_sz], b_w.t(), beta=1.0, alpha=sc)
                    r_off += r_sz
            if replay is not None and not replay[1]:
                need = (y.numel() + h_cat.numel()) * y.element_size()
                if (lease := _acquire_replay_lease(x_2d, need, replay[2], replay[3])) is not None:
                    rng_after = _get_rng_state(xl_2d.device) if has_drop else None
                    replay[0].update(
                        y=y.detach(),
                        h_cat=h_cat.detach(),
                        rng_before=rng_before,
                        rng_after=rng_after,
                        _lease=lease,
                    )
        ctx.save_for_backward(x_2d, None if same_x else xl_2d, w_pack, h_cat, *ab)
        ctx.a_pack, ctx.orig_shape, ctx.lora_specs, ctx.ranks = a_pack, x.shape, specs, ranks
        ctx.same_x, ctx.has_drop, ctx.rng_before = same_x, has_drop, rng_before
        return y.view(*x.shape[:-1], w_pack.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, xl_saved, w_pack, h_cat, *ab = ctx.saved_tensors
        xl_2d = x_2d if xl_saved is None else xl_saved
        a_list, b_list = ab[0::2], ab[1::2]
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        need_x, need_xl = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        dx_base = torch.mm(dy_2d, w_pack) if need_x else None
        db_list: list[torch.Tensor | None] = []
        need_any_a = False
        if len(ctx.lora_specs) == 1 and ctx.lora_specs[0][0] == 0 and ctx.lora_specs[0][1] == dy_2d.shape[1]:
            sc0 = ctx.lora_specs[0][2]
            need_any_a = bool(ctx.needs_input_grad[6])
            dh_cat = scaled_mm(dy_2d, b_list[0], sc0)
            db_list.append(scaled_mm(dy_2d.t(), h_cat, sc0) if ctx.needs_input_grad[7] else None)
        else:
            dh_cat = torch.empty((dy_2d.shape[0], sum(ctx.ranks)), device=dy_2d.device, dtype=dy_2d.dtype)
            r_off = 0
            for idx, ((o_off, o_sz, sc, _), r_sz, b_w) in enumerate(
                zip(ctx.lora_specs, ctx.ranks, b_list, strict=True)
            ):
                dy_i, h_i = dy_2d[:, o_off : o_off + o_sz], h_cat[:, r_off : r_off + r_sz]
                need_any_a = need_any_a or bool(ctx.needs_input_grad[6 + 2 * idx])
                dh_cat[:, r_off : r_off + r_sz].addmm_(dy_i, b_w, beta=0.0, alpha=sc)
                db_list.append(scaled_mm(dy_i.t(), h_i, sc) if ctx.needs_input_grad[6 + 2 * idx + 1] else None)
                r_off += r_sz
        dx_l = None
        grads_ab: list[torch.Tensor | None] = []
        if ctx.has_drop:
            need_dx_l = (ctx.same_x and dx_base is not None) or (not ctx.same_x and need_xl)
            if not ctx.same_x and need_xl:
                dx_l = torch.zeros_like(xl_2d)
            dx_lora_dst = dx_base if ctx.same_x else dx_l
            if need_dx_l or need_any_a:
                ext = get_muse_ptx_module() if xl_2d.is_cuda else None
                use_fused_add = (
                    ext is not None
                    and dx_lora_dst is not None
                    and dx_lora_dst.dtype in (torch.bfloat16, torch.float32)
                )
                saved_rng = _get_rng_state(xl_2d.device)
                try:
                    _set_rng_state(ctx.rng_before, xl_2d.device)
                    r_off = 0
                    for idx, ((_, _, _, p_i), r_sz, a_w) in enumerate(
                        zip(ctx.lora_specs, ctx.ranks, a_list, strict=True)
                    ):
                        dh_i = dh_cat[:, r_off : r_off + r_sz]
                        need_a_i = bool(ctx.needs_input_grad[6 + 2 * idx])
                        if p_i > 0.0:
                            x_dr, mask_i = _dropout_with_mask(xl_2d, p_i)
                            if dx_lora_dst is not None:
                                inv_k = 1.0 / (1.0 - p_i)
                                dx_i = torch.mm(dh_i, a_w)
                                if use_fused_add:
                                    ext.muse_add_masked_scale_inplace_cuda(dx_lora_dst, dx_i, mask_i, inv_k)
                                else:
                                    dx_lora_dst.add_(dx_i * mask_i.to(dx_i.dtype) * inv_k)
                                del dx_i
                            da_i = torch.mm(dh_i.t(), x_dr) if need_a_i else None
                            del x_dr, mask_i
                        else:
                            if dx_lora_dst is not None:
                                dx_lora_dst.addmm_(dh_i, a_w)
                            da_i = torch.mm(dh_i.t(), xl_2d) if need_a_i else None
                        grads_ab.append(da_i)
                        grads_ab.append(db_list[idx])
                        r_off += r_sz
                finally:
                    _set_rng_state(saved_rng, xl_2d.device)
            else:
                for idx in range(len(ctx.ranks)):
                    grads_ab.append(None)
                    grads_ab.append(db_list[idx])
            if dx_l is not None:
                dx_l = dx_l.view(ctx.orig_shape)
        else:
            a_cat = _resolve_packed_a(ctx.a_pack, a_list)
            if ctx.same_x:
                if dx_base is not None:
                    dx_base.addmm_(dh_cat, a_cat)
            elif need_xl:
                dx_l = torch.mm(dh_cat, a_cat).view(ctx.orig_shape)
            da_cat = torch.mm(dh_cat.t(), xl_2d) if need_any_a else None
            r_off = 0
            for idx, r_sz in enumerate(ctx.ranks):
                grads_ab.append(
                    da_cat[r_off : r_off + r_sz]
                    if (ctx.needs_input_grad[6 + 2 * idx] and da_cat is not None)
                    else None
                )
                grads_ab.append(db_list[idx])
                r_off += r_sz
        dx_out = dx_base.view(ctx.orig_shape) if dx_base is not None else None
        return dx_out, dx_l, None, None, None, None, *grads_ab


class _FusedGateMulOProjLoRAFn(torch.autograd.Function):
    """Fused strided ``attn * sigmoid(gate) -> frozen-base o_proj LoRA`` (dropout + zero-mask RecomputeScope replay)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn: torch.Tensor,
        gate: torch.Tensor,
        w_o: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
        drop_p: float = 0.0,
        replay: tuple[dict[str, Any], bool, int, int] | None = None,
    ) -> torch.Tensor:
        d = attn.shape[-1]
        a2 = attn.reshape(-1, d).contiguous()
        g2 = (
            gate.view(-1, d)
            if (gate.stride(-1) == 1 and (gate.ndim == 2 or gate.stride(0) == gate.shape[1] * gate.stride(1)))
            else gate.reshape(-1, d).contiguous()
        )
        use_rng_replay = drop_p > 0.0
        if replay is not None and replay[1] and "out" in replay[0]:
            slot = replay[0]
            out, h_lora = slot.pop("out"), slot.pop("h_lora")
            rng_before, rng_after = slot.pop("rng_before"), slot.pop("rng_after")
            if (lease := slot.pop("_lease", None)) is not None:
                lease.release()
            if rng_after is not None:
                torch.cuda.set_rng_state(rng_after, a2.device)
            mask = None
        else:
            h = get_muse_ptx_module().muse_gate_sigmoid_mul_fwd_cuda(a2, g2)
            out = torch.mm(h, w_o.t())
            rng_before = torch.cuda.get_rng_state(a2.device) if use_rng_replay else None
            if drop_p > 0.0:
                h_dr, mask_tmp = torch._fused_dropout(h, 1.0 - drop_p)
                mask = None if use_rng_replay else mask_tmp
                h_lora = torch.mm(h_dr, w_a.t())
                del h, h_dr, mask_tmp
            else:
                mask = None
                h_lora = torch.mm(h, w_a.t())
                del h
            out.addmm_(h_lora, w_b.t(), beta=1.0, alpha=scale)
            if replay is not None and not replay[1]:
                need = (out.numel() + h_lora.numel()) * out.element_size()
                if (lease := _acquire_replay_lease(out, need, replay[2], replay[3])) is not None:
                    rng_after = torch.cuda.get_rng_state(a2.device) if drop_p > 0.0 else None
                    replay[0].update(
                        out=out.detach(),
                        h_lora=h_lora.detach(),
                        rng_before=rng_before,
                        rng_after=rng_after,
                        _lease=lease,
                    )
        ctx.rng_before = rng_before
        ctx.save_for_backward(a2, g2, w_o, w_a, w_b, h_lora, mask)
        ctx.orig_shape, ctx.scale, ctx.drop_p = attn.shape, scale, drop_p
        return out.view(*attn.shape[:-1], w_o.shape[0])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        a2, g2, w_o, w_a, w_b, h_lora, mask = ctx.saved_tensors
        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()
        need_attn, need_gate = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        need_a, need_b = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[4])
        dh_lora = scaled_mm(dout_2d, w_b, ctx.scale)
        db = scaled_mm(dout_2d.t(), h_lora, ctx.scale) if need_b else None
        dh = torch.mm(dout_2d, w_o)
        if mask is None and ctx.rng_before is not None:
            mask = _regen_dropout_mask(a2, 1.0 - ctx.drop_p, ctx.rng_before)
        inv_k = (1.0 / (1.0 - ctx.drop_p)) if mask is not None else 1.0
        ext = get_muse_ptx_module()
        if mask is not None:
            ext.muse_add_masked_scale_inplace_cuda(dh, torch.mm(dh_lora, w_a), mask, inv_k)
        else:
            dh.addmm_(dh_lora, w_a)
        da_in, dg_in, h_rec = ext.muse_gate_sigmoid_mul_bwd_cuda(dh, a2, g2, need_a, mask, inv_k)
        da = torch.mm(dh_lora.t(), h_rec) if need_a else None
        da_o = da_in.view(ctx.orig_shape) if need_attn else None
        dg_o = dg_in.view(ctx.orig_shape) if need_gate else None
        return da_o, dg_o, None, da, db, None, None, None


def _swiglu_fwd(ext: Any, gu: torch.Tensor) -> torch.Tensor:
    if ext is not None and gu.is_cuda:
        return ext.muse_packed_swiglu_fwd_cuda(gu)
    m = gu.shape[1] >> 1
    return (F.silu(gu[:, :m].float()) * gu[:, m:].float()).to(gu.dtype)


def _swiglu_bwd(
    ext: Any, dh: torch.Tensor, gu: torch.Tensor, write_h: bool, mask: torch.Tensor | None, inv_k: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if ext is not None and gu.is_cuda:
        return ext.muse_packed_swiglu_bwd_cuda(dh, gu, write_h, mask, inv_k)
    m = gu.shape[1] >> 1
    g, u, df = gu[:, :m].float(), gu[:, m:].float(), dh.float()
    s = torch.sigmoid(g)
    silu = g * s
    dgu = torch.cat((df * u * s * (1.0 + g * (1.0 - s)), df * silu), dim=1).to(gu.dtype)
    if not write_h:
        return dgu, gu.new_empty(0)
    hf = silu * u
    if mask is not None:
        hf = hf * mask.float() * inv_k
    return dgu, hf.to(gu.dtype)


def _add_masked_scale_inplace(
    ext: Any, dst: torch.Tensor, src: torch.Tensor, mask: torch.Tensor, inv_k: float
) -> None:
    if ext is not None and dst.is_cuda:
        ext.muse_add_masked_scale_inplace_cuda(dst, src, mask, inv_k)
    else:
        dst.add_((src.float() * mask.float() * inv_k).to(dst.dtype))


class _FusedGateUpSwiGLUDownLoRAFn(torch.autograd.Function):
    """End-to-end fused Muse MLP: packed ``gate_up`` + independent LoRA dropout + ``SwiGLU`` + ``down_proj LoRA``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        a_gu_pack: torch.Tensor | None,
        w_down: torch.Tensor,
        scales: tuple[float, float, float],
        drops: tuple[float, float, float],
        replay: tuple[dict[str, Any], bool, int, int] | None,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        a_d: torch.Tensor,
        b_d: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        dev = x_2d.device
        ext = get_muse_ptx_module() if x_2d.is_cuda else None
        sc_g, sc_u, sc_d = scales
        drop_g, drop_u, drop_d = drops
        any_gu_drop = drop_g > 0.0 or drop_u > 0.0
        any_drop = any_gu_drop or drop_d > 0.0
        n_rows, m_dim, r_g, r_u = x_2d.shape[0], w_gu.shape[0] >> 1, a_g.shape[0], a_u.shape[0]
        if n_rows > 16384:
            # 4096-row chunked MLP for >16k (32768x1): saves RNG state for exact dropout replay at 0 extra VRAM.
            a_cat = None if any_gu_drop else _resolve_packed_a(a_gu_pack, (a_g, a_u))
            ctx.rng_states = _get_rng_state(dev) if any_drop else None
            out = torch.empty((n_rows, w_down.shape[0]), device=dev, dtype=x_2d.dtype)
            for s0 in range(0, n_rows, 4096):
                s1 = min(s0 + 4096, n_rows)
                xc = x_2d[s0:s1]
                gu_c = torch.mm(xc, w_gu.t())
                if a_cat is not None:
                    h_gu_c = torch.mm(xc, a_cat.t())
                else:
                    h_gu_c = torch.empty((s1 - s0, r_g + r_u), device=dev, dtype=x_2d.dtype)
                    xg_c = _fused_dropout(xc, 1.0 - drop_g)[0] if drop_g > 0.0 else xc
                    torch.mm(xg_c, a_g.t(), out=h_gu_c[:, :r_g])
                    if drop_g > 0.0:
                        del xg_c
                    xu_c = _fused_dropout(xc, 1.0 - drop_u)[0] if drop_u > 0.0 else xc
                    torch.mm(xu_c, a_u.t(), out=h_gu_c[:, r_g:])
                    if drop_u > 0.0:
                        del xu_c
                gu_c[:, :m_dim].addmm_(h_gu_c[:, :r_g], b_g.t(), beta=1.0, alpha=sc_g)
                gu_c[:, m_dim:].addmm_(h_gu_c[:, r_g:], b_u.t(), beta=1.0, alpha=sc_u)
                h_c = _swiglu_fwd(ext, gu_c)
                del gu_c, h_gu_c
                oc = out[s0:s1]
                torch.mm(h_c, w_down.t(), out=oc)
                h_d_c = torch.mm(_fused_dropout(h_c, 1.0 - drop_d)[0] if drop_d > 0.0 else h_c, a_d.t())
                del h_c
                oc.addmm_(h_d_c, b_d.t(), beta=1.0, alpha=sc_d)
                del h_d_c
            ctx.save_for_backward(x_2d, w_gu, w_down, a_g, b_g, a_u, b_u, a_d, b_d)
            ctx.chunked = True
        elif replay is not None and replay[1] and "out" in replay[0]:
            slot = replay[0]
            gu_base = slot.pop("gu", None)
            h_gu, h_d, out = slot.pop("h_gu"), slot.pop("h_d"), slot.pop("out")
            rng_states, rng_after = slot.pop("rng_states"), slot.pop("rng_after")
            if (lease := slot.pop("_lease", None)) is not None:
                lease.release()
            if gu_base is None:
                gu_base = torch.mm(x_2d, w_gu.t())
                gu_base[:, :m_dim].addmm_(h_gu[:, :r_g], b_g.t(), beta=1.0, alpha=sc_g)
                gu_base[:, m_dim:].addmm_(h_gu[:, r_g:], b_u.t(), beta=1.0, alpha=sc_u)
            if rng_after is not None:
                _set_rng_state(rng_after, dev)
            ctx.save_for_backward(x_2d, w_gu, w_down, a_g, b_g, a_u, b_u, a_d, b_d, gu_base, h_gu, h_d)
            ctx.chunked, ctx.rng_states = False, rng_states
        else:
            gu_base = torch.mm(x_2d, w_gu.t())
            if not any_gu_drop:
                a_cat = _resolve_packed_a(a_gu_pack, (a_g, a_u))
                h_gu = torch.mm(x_2d, a_cat.t())
                rng_g = rng_u = None
            else:
                h_gu = torch.empty((n_rows, r_g + r_u), device=dev, dtype=x_2d.dtype)
                rng_g = _get_rng_state(dev) if drop_g > 0.0 else None
                xg_dr = _fused_dropout(x_2d, 1.0 - drop_g)[0] if drop_g > 0.0 else x_2d
                torch.mm(xg_dr, a_g.t(), out=h_gu[:, :r_g])
                if drop_g > 0.0:
                    del xg_dr
                rng_u = _get_rng_state(dev) if drop_u > 0.0 else None
                xu_dr = _fused_dropout(x_2d, 1.0 - drop_u)[0] if drop_u > 0.0 else x_2d
                torch.mm(xu_dr, a_u.t(), out=h_gu[:, r_g:])
                if drop_u > 0.0:
                    del xu_dr
            gu_base[:, :m_dim].addmm_(h_gu[:, :r_g], b_g.t(), beta=1.0, alpha=sc_g)
            gu_base[:, m_dim:].addmm_(h_gu[:, r_g:], b_u.t(), beta=1.0, alpha=sc_u)
            h = _swiglu_fwd(ext, gu_base)
            out = torch.mm(h, w_down.t())
            rng_d = _get_rng_state(dev) if drop_d > 0.0 else None
            if drop_d > 0.0:
                h_dr = _fused_dropout(h, 1.0 - drop_d)[0]
                h_d = torch.mm(h_dr, a_d.t())
                del h, h_dr
            else:
                h_d = torch.mm(h, a_d.t())
                del h
            out.addmm_(h_d, b_d.t(), beta=1.0, alpha=sc_d)
            rng_states = (rng_g, rng_u, rng_d)
            if replay is not None and not replay[1]:
                elem_sz = out.element_size()
                light_need = (h_gu.numel() + h_d.numel() + out.numel()) * elem_sz
                full_need = light_need + gu_base.numel() * elem_sz
                rem_layers = max(0, replay[3] - 1 - replay[2])
                light_reserve = rem_layers * _replay_light_bytes_per_layer(x_2d.numel() * x_2d.element_size())
                lease = _acquire_replay_lease(x_2d, full_need, replay[2], replay[3], reserve_bytes=light_reserve)
                cache_gu = lease is not None
                if lease is None:
                    lease = _acquire_replay_lease(x_2d, light_need, replay[2], replay[3])
                if lease is not None:
                    rng_after = _get_rng_state(dev) if any_drop else None
                    slot_data: dict[str, Any] = {
                        "h_gu": h_gu.detach(),
                        "h_d": h_d.detach(),
                        "out": out.detach(),
                        "rng_states": rng_states,
                        "rng_after": rng_after,
                        "_lease": lease,
                    }
                    if cache_gu:
                        slot_data["gu"] = gu_base.detach()
                    replay[0].update(slot_data)
            ctx.save_for_backward(x_2d, w_gu, w_down, a_g, b_g, a_u, b_u, a_d, b_d, gu_base, h_gu, h_d)
            ctx.chunked, ctx.rng_states = False, rng_states
        ctx.a_gu_pack, ctx.orig_shape, ctx.scales, ctx.drops = a_gu_pack, x.shape, scales, drops
        return out.view(*x.shape[:-1], w_down.shape[0])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()
        dev = dout_2d.device
        ext = get_muse_ptx_module() if dout_2d.is_cuda else None
        sc_g, sc_u, sc_d = ctx.scales
        drop_g, drop_u, drop_d = ctx.drops
        any_gu_drop = drop_g > 0.0 or drop_u > 0.0
        inv_kg = (1.0 / (1.0 - drop_g)) if drop_g > 0.0 else 1.0
        inv_ku = (1.0 / (1.0 - drop_u)) if drop_u > 0.0 else 1.0
        inv_kd = (1.0 / (1.0 - drop_d)) if drop_d > 0.0 else 1.0
        need_x = bool(ctx.needs_input_grad[0])
        need_ag, need_bg, need_au, need_bu, need_ad, need_bd = (bool(ctx.needs_input_grad[i]) for i in range(7, 13))
        saved = ctx.saved_tensors
        x_2d, w_gu, w_down, a_g, b_g, a_u, b_u, a_d, b_d = saved[:9]
        m_dim, n_rows, r_g, r_u = w_gu.shape[0] >> 1, x_2d.shape[0], a_g.shape[0], a_u.shape[0]
        if not ctx.chunked:
            gu_base, h_gu, h_d = saved[9:]
            rng_g, rng_u, rng_d = ctx.rng_states
            dh_d = scaled_mm(dout_2d, b_d, sc_d)
            db_d = scaled_mm(dout_2d.t(), h_d, sc_d) if need_bd else None
            dh = torch.mm(dout_2d, w_down)
            mask_d = _regen_dropout_mask(dh, 1.0 - drop_d, rng_d) if rng_d is not None else None
            if mask_d is not None:
                _add_masked_scale_inplace(ext, dh, torch.mm(dh_d, a_d), mask_d, inv_kd)
            else:
                dh.addmm_(dh_d, a_d)
            dgu, h_rec = _swiglu_bwd(ext, dh, gu_base, need_ad, mask_d, inv_kd)
            da_d = torch.mm(dh_d.t(), h_rec) if need_ad else None
            dx = torch.mm(dgu, w_gu) if need_x else None
            dgu_g, dgu_u = dgu[:, :m_dim], dgu[:, m_dim:]
            db_g = scaled_mm(dgu_g.t(), h_gu[:, :r_g], sc_g) if need_bg else None
            db_u = scaled_mm(dgu_u.t(), h_gu[:, r_g:], sc_u) if need_bu else None
            if not any_gu_drop:
                dh_gu = torch.empty((n_rows, r_g + r_u), device=dev, dtype=dout_2d.dtype)
                dh_gu[:, :r_g].addmm_(dgu_g, b_g, beta=0.0, alpha=sc_g)
                dh_gu[:, r_g:].addmm_(dgu_u, b_u, beta=0.0, alpha=sc_u)
                a_cat = _resolve_packed_a(ctx.a_gu_pack, (a_g, a_u))
                if dx is not None:
                    dx.addmm_(dh_gu, a_cat)
                da_gu = torch.mm(dh_gu.t(), x_2d) if (need_ag or need_au) else None
                da_g = da_gu[:r_g] if (need_ag and da_gu is not None) else None
                da_u = da_gu[r_g:] if (need_au and da_gu is not None) else None
            else:
                da_g = da_u = None
                if dx is not None or need_ag:
                    dh_g = scaled_mm(dgu_g, b_g, sc_g)
                    if rng_g is not None:
                        xg_dr, mask_g = _regen_dropout(x_2d, 1.0 - drop_g, rng_g)
                        if dx is not None:
                            _add_masked_scale_inplace(ext, dx, torch.mm(dh_g, a_g), mask_g, inv_kg)
                        if need_ag:
                            da_g = torch.mm(dh_g.t(), xg_dr)
                        del xg_dr, mask_g
                    else:
                        if dx is not None:
                            dx.addmm_(dh_g, a_g)
                        if need_ag:
                            da_g = torch.mm(dh_g.t(), x_2d)
                    del dh_g
                if dx is not None or need_au:
                    dh_u = scaled_mm(dgu_u, b_u, sc_u)
                    if rng_u is not None:
                        xu_dr, mask_u = _regen_dropout(x_2d, 1.0 - drop_u, rng_u)
                        if dx is not None:
                            _add_masked_scale_inplace(ext, dx, torch.mm(dh_u, a_u), mask_u, inv_ku)
                        if need_au:
                            da_u = torch.mm(dh_u.t(), xu_dr)
                        del xu_dr, mask_u
                    else:
                        if dx is not None:
                            dx.addmm_(dh_u, a_u)
                        if need_au:
                            da_u = torch.mm(dh_u.t(), x_2d)
                    del dh_u
        else:
            a_cat = None if any_gu_drop else _resolve_packed_a(ctx.a_gu_pack, (a_g, a_u))
            dx = torch.empty_like(x_2d) if need_x else None
            da_gu = torch.zeros_like(a_cat) if (a_cat is not None and (need_ag or need_au)) else None
            da_g = torch.zeros_like(a_g) if (a_cat is None and need_ag) else None
            da_u = torch.zeros_like(a_u) if (a_cat is None and need_au) else None
            db_g, db_u = (torch.zeros_like(b_g) if need_bg else None), (torch.zeros_like(b_u) if need_bu else None)
            da_d, db_d = (torch.zeros_like(a_d) if need_ad else None), (torch.zeros_like(b_d) if need_bd else None)
            rng_ctx = (
                torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else [])
                if ctx.rng_states is not None
                else None
            )
            if rng_ctx is not None:
                rng_ctx.__enter__()
                _set_rng_state(ctx.rng_states, dev)
            try:
                for s0 in range(0, n_rows, 4096):
                    s1 = min(s0 + 4096, n_rows)
                    xc, dc = x_2d[s0:s1], dout_2d[s0:s1]
                    gu_c = torch.mm(xc, w_gu.t())
                    if a_cat is not None:
                        h_gu_c = torch.mm(xc, a_cat.t())
                        xg_c = xu_c = xc
                        mask_g_c = mask_u_c = None
                    else:
                        h_gu_c = torch.empty((s1 - s0, r_g + r_u), device=dev, dtype=xc.dtype)
                        if drop_g > 0.0:
                            xg_c, mask_g_c = _fused_dropout(xc, 1.0 - drop_g)
                        else:
                            xg_c, mask_g_c = xc, None
                        torch.mm(xg_c, a_g.t(), out=h_gu_c[:, :r_g])
                        if drop_u > 0.0:
                            xu_c, mask_u_c = _fused_dropout(xc, 1.0 - drop_u)
                        else:
                            xu_c, mask_u_c = xc, None
                        torch.mm(xu_c, a_u.t(), out=h_gu_c[:, r_g:])
                    gu_c[:, :m_dim].addmm_(h_gu_c[:, :r_g], b_g.t(), beta=1.0, alpha=sc_g)
                    gu_c[:, m_dim:].addmm_(h_gu_c[:, r_g:], b_u.t(), beta=1.0, alpha=sc_u)
                    dh_d = scaled_mm(dc, b_d, sc_d)
                    dh = torch.mm(dc, w_down)
                    mask_d_c = _fused_dropout(dh, 1.0 - drop_d)[1] if drop_d > 0.0 else None
                    if mask_d_c is not None:
                        _add_masked_scale_inplace(ext, dh, torch.mm(dh_d, a_d), mask_d_c, inv_kd)
                    else:
                        dh.addmm_(dh_d, a_d)
                    dgu, h_use = _swiglu_bwd(ext, dh, gu_c, need_ad or need_bd, mask_d_c, inv_kd)
                    del dh, gu_c
                    if db_d is not None:
                        db_d.addmm_(dc.t(), torch.mm(h_use, a_d.t()), beta=1.0, alpha=sc_d)
                    if da_d is not None:
                        da_d.addmm_(dh_d.t(), h_use)
                    del h_use, dh_d, mask_d_c
                    if dx is not None:
                        torch.mm(dgu, w_gu, out=dx[s0:s1])
                    dgu_g, dgu_u = dgu[:, :m_dim], dgu[:, m_dim:]
                    if db_g is not None:
                        db_g.addmm_(dgu_g.t(), h_gu_c[:, :r_g], beta=1.0, alpha=sc_g)
                    if db_u is not None:
                        db_u.addmm_(dgu_u.t(), h_gu_c[:, r_g:], beta=1.0, alpha=sc_u)
                    if a_cat is not None:
                        dh_gu = torch.empty((s1 - s0, r_g + r_u), device=dev, dtype=xc.dtype)
                        dh_gu[:, :r_g].addmm_(dgu_g, b_g, beta=0.0, alpha=sc_g)
                        dh_gu[:, r_g:].addmm_(dgu_u, b_u, beta=0.0, alpha=sc_u)
                        if dx is not None:
                            dx[s0:s1].addmm_(dh_gu, a_cat)
                        if da_gu is not None:
                            da_gu.addmm_(dh_gu.t(), xc)
                    else:
                        if dx is not None or da_g is not None:
                            dh_g = scaled_mm(dgu_g, b_g, sc_g)
                            if dx is not None:
                                if mask_g_c is not None:
                                    _add_masked_scale_inplace(ext, dx[s0:s1], torch.mm(dh_g, a_g), mask_g_c, inv_kg)
                                else:
                                    dx[s0:s1].addmm_(dh_g, a_g)
                            if da_g is not None:
                                da_g.addmm_(dh_g.t(), xg_c)
                            del dh_g
                        if dx is not None or da_u is not None:
                            dh_u = scaled_mm(dgu_u, b_u, sc_u)
                            if dx is not None:
                                if mask_u_c is not None:
                                    _add_masked_scale_inplace(ext, dx[s0:s1], torch.mm(dh_u, a_u), mask_u_c, inv_ku)
                                else:
                                    dx[s0:s1].addmm_(dh_u, a_u)
                            if da_u is not None:
                                da_u.addmm_(dh_u.t(), xu_c)
                            del dh_u
                    del dgu, h_gu_c, xg_c, xu_c, mask_g_c, mask_u_c
            finally:
                if rng_ctx is not None:
                    rng_ctx.__exit__(None, None, None)
            if a_cat is not None:
                da_g = da_gu[:r_g] if (need_ag and da_gu is not None) else None
                da_u = da_gu[r_g:] if (need_au and da_gu is not None) else None
        dx_out = dx.view(ctx.orig_shape) if dx is not None else None
        return dx_out, None, None, None, None, None, None, da_g, db_g, da_u, db_u, da_d, db_d


def _unalias_packed_state_dict(
    module: nn.Module, destination: dict[str, torch.Tensor], prefix: str, _local_metadata: Any
) -> dict[str, torch.Tensor]:
    """Clone views sharing packed storage ONLY on ``state_dict()`` export so ``safetensors`` never errors."""
    packed_ptrs = {
        t.untyped_storage().data_ptr()
        for attr in _PACKED_ATTRS
        if isinstance((t := getattr(module, attr, None)), torch.Tensor)
    }
    if packed_ptrs:
        for key, val in destination.items():
            if (
                key.startswith(prefix)
                and isinstance(val, torch.Tensor)
                and val.untyped_storage().data_ptr() in packed_ptrs
            ):
                destination[key] = val.clone()
    return destination


def _pack_linear_weights(linears: list[nn.Linear]) -> torch.Tensor | None:
    """Zero-copy pack linear weights into one contiguous matrix; originals alias disjoint slices at 1x VRAM."""
    if not linears:
        return None
    first = linears[0].weight
    dtype, device, in_dim = first.dtype, first.device, first.shape[1]
    if any(
        b.bias is not None
        or not _is_plain_cuda_tensor(b.weight)
        or b.weight.dtype != dtype
        or b.weight.device != device
        or b.weight.shape[1] != in_dim
        for b in linears
    ):
        return None
    packed = torch.empty((sum(b.weight.shape[0] for b in linears), in_dim), dtype=dtype, device=device)
    offset = 0
    for lin in linears:
        old_w = lin.weight.data
        rows = old_w.shape[0]
        packed[offset : offset + rows].copy_(old_w)
        lin.weight.data = packed[offset : offset + rows]
        del old_w
        offset += rows
    return packed


def _pack_frozen_and_lora_a(projs: tuple[nn.Module, ...]) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Pack frozen base weights (LoRA or plain frozen Linear) and active ``lora_A`` weights into contiguous matrices."""
    bases: list[nn.Linear] = []
    lora_as: list[nn.Linear] = []
    for mod in projs:
        info = _extract_single_lora(mod)
        if info is not None:
            if not (0.0 <= info[4] < 1.0) or mod.base_layer.weight.requires_grad:
                return None
            bases.append(mod.base_layer)
            lora_as.append(mod.lora_A[mod.active_adapters[0]])
        elif (
            isinstance(mod, nn.Linear)
            and mod.bias is None
            and not mod.weight.requires_grad
            and _is_plain_cuda_tensor(mod.weight)
        ):
            bases.append(mod)
        else:
            return None
    if not lora_as:
        return None
    w_pack = _pack_linear_weights(bases)
    if w_pack is None:
        return None
    return w_pack, (_pack_linear_weights(lora_as) if len(lora_as) > 1 else None)


def _fast_single_lora_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if args or kwargs or not (_is_plain_cuda_tensor(x) and is_hopper_cuda(x.device)):
            return upstream(x, *args, **kwargs)
        info = _extract_single_lora(self)
        if info is None or not (0.0 <= info[4] < 1.0) or get_muse_ptx_module() is None or x.dtype != info[0].dtype:
            return upstream(x, *args, **kwargs)
        drop_p = info[4] if self.training else 0.0
        return _PackedFrozenLoRAFn.apply(
            x, x, info[0], None, ((0, info[0].shape[0], info[3], drop_p),), None, info[1], info[2]
        )

    return forward


def _wire_fast_lora(linear: nn.Module) -> None:
    if _extract_single_lora(linear) is not None and not getattr(linear, "_muse_fast_lora", False):
        linear.forward = _fast_single_lora_forward(linear.forward).__get__(linear, type(linear))
        linear._muse_fast_lora = True


def _restore_offloaded_vision_hook(mod: nn.Module, _inputs: Any) -> None:
    dev = getattr(mod, "_muse_offloaded_dev", None)
    if dev is not None:
        mod.to(dev)
        mod._muse_offloaded_dev = None


def _offload_frozen_vision_submodules(model: nn.Module) -> int:
    """Lazy-offload 100%-frozen unused vision tower / projector to CPU (-1.5..3 GiB HBM), auto-restoring on multimodal call."""
    freed_bytes = 0
    for mod in model.modules():
        if not (hasattr(mod, "vision_tower") and hasattr(mod, "language_model")):
            continue
        for attr in ("vision_tower", "multi_modal_projector"):
            sub = getattr(mod, attr, None)
            if not isinstance(sub, nn.Module) or getattr(sub, "_muse_offloaded_dev", None) is not None:
                continue
            params = list(sub.parameters())
            bufs = list(sub.buffers())
            if not params:
                continue
            if any(p.requires_grad or not _is_plain_cuda_tensor(p) for p in params):
                continue
            if any(b.is_cuda and not _is_plain_cuda_tensor(b) for b in bufs):
                continue
            orig_dev = params[0].device
            freed_bytes += sum(t.nbytes for t in params) + sum(b.nbytes for b in bufs if b.is_cuda)
            sub.to("cpu")
            sub._muse_offloaded_dev = orig_dev
            if not getattr(sub, "_muse_restore_hooked", False):
                sub.register_forward_pre_hook(_restore_offloaded_vision_hook)
                sub._muse_restore_hooked = True
    if freed_bytes > 0:
        torch.cuda.empty_cache()
    return freed_bytes


def install_muse_glimmer_lora_packing(model: nn.Module) -> int:
    """Pack Muse Glimmer frozen base + ``lora_A`` weights (QKV+Gate, Gate+Up), wire fast LoRA, and enable RecomputeScope."""
    decoder_layers = [m for m in model.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    if not decoder_layers:
        return 0
    if not is_hopper_cuda():
        if is_global_main_process():
            reason = (
                "no CUDA device is available"
                if not torch.cuda.is_available()
                else "the device has compute capability {}.{} and the kernels need 9.x".format(
                    *torch.cuda.get_device_capability()
                )
            )
            logger.info("Muse Glimmer Hopper kernels are not in use: %s. The stock PyTorch paths run.", reason)
        return 0
    if get_muse_ptx_module() is None:
        return 0
    packed_groups = 0
    num_layers = len(decoder_layers)
    for idx, layer in enumerate(decoder_layers):
        layer._muse_layer_idx = idx
        layer._muse_num_layers = num_layers
        for sub in (getattr(layer, "self_attn", None), getattr(layer, "mlp", None)):
            if sub is not None:
                sub._muse_layer_idx = idx
                sub._muse_num_layers = num_layers
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MuseGlimmerTextAttention":
            projs = (mod.q_proj, mod.k_proj, mod.v_proj, mod.gate_proj)
            if getattr(mod, "_muse_packed_qkvg", None) is None and (res := _pack_frozen_and_lora_a(projs)) is not None:
                mod._muse_packed_qkvg, mod._muse_packed_a_qkvg = res
                mod._register_state_dict_hook(_unalias_packed_state_dict)
                packed_groups += 1
            _wire_fast_lora(mod.o_proj)
        elif cls_name == "MuseGlimmerTextMLP":
            projs = (mod.gate_proj, mod.up_proj)
            if (
                getattr(mod, "_muse_packed_gu", None) is None
                and getattr(mod.config, "hidden_activation", "") == "silu"
                and (res := _pack_frozen_and_lora_a(projs)) is not None
            ):
                mod._muse_packed_gu, mod._muse_packed_a_gu = res
                mod._register_state_dict_hook(_unalias_packed_state_dict)
                packed_groups += 1
            _wire_fast_lora(mod.down_proj)
    freed_vision = _offload_frozen_vision_submodules(model)
    scoped = install_recompute_scopes(model)
    rescope_on_reenable(model)
    if (packed_groups or scoped or freed_vision) and is_global_main_process():
        logger.info(
            "Muse Glimmer Hopper sm_90a LoRA packing active (%d packed groups, %d RecomputeScopes, %.2f GiB frozen vision offloaded)",
            packed_groups,
            scoped,
            freed_vision / (1024**3),
        )
    return packed_groups


def _rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6))
    w = self.weight if getattr(self, "with_scale", True) else None
    return muse_rmsnorm(hidden_states, w, eps, 0.0)


def _centered_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return muse_rmsnorm(x, self.weight, self.eps, 1.0)


def _mlp_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed_gu = getattr(self, "_muse_packed_gu", None)
        if (
            packed_gu is not None
            and _is_plain_cuda_tensor(x)
            and x.dtype == packed_gu.dtype
            and is_hopper_cuda(x.device)
        ):
            g_info, u_info = _extract_single_lora(self.gate_proj), _extract_single_lora(self.up_proj)
            if g_info is not None and u_info is not None and 0.0 <= g_info[4] < 1.0 and 0.0 <= u_info[4] < 1.0:
                drop_g = g_info[4] if self.training else 0.0
                drop_u = u_info[4] if self.training else 0.0
                d_info = _extract_single_lora(self.down_proj)
                if (
                    tuning["fused_mlp_lora_b"]
                    and d_info is not None
                    and 0.0 <= d_info[4] < 1.0
                    and d_info[0].dtype == x.dtype
                ):
                    return _FusedGateUpSwiGLUDownLoRAFn.apply(
                        x,
                        packed_gu,
                        getattr(self, "_muse_packed_a_gu", None),
                        d_info[0],
                        (g_info[3], u_info[3], d_info[3]),
                        (drop_g, drop_u, d_info[4] if self.training else 0.0),
                        _get_replay_arg(self, "mlp"),
                        g_info[1],
                        g_info[2],
                        u_info[1],
                        u_info[2],
                        d_info[1],
                        d_info[2],
                    )
                if drop_g == 0.0 and drop_u == 0.0:
                    m_dim = g_info[0].shape[0]
                    gu = _PackedFrozenLoRAFn.apply(
                        x,
                        x,
                        packed_gu,
                        getattr(self, "_muse_packed_a_gu", None),
                        ((0, m_dim, g_info[3]), (m_dim, u_info[0].shape[0], u_info[3])),
                        _get_replay_arg(self, "gu"),
                        g_info[1],
                        g_info[2],
                        u_info[1],
                        u_info[2],
                    )
                    return self.down_proj(muse_packed_swiglu(gu))
        return upstream(self, x)

    return forward


class _MuseReplayFA3Fn(torch.autograd.Function):
    """Hopper FA3 forward ``(out, lse)`` replay across RecomputeScope (dense + packed varlen, sliding + full)."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        x_ref: torch.Tensor,
        cu_q: torch.Tensor | None,
        cu_k: torch.Tensor | None,
        mq: int | None,
        mk: int | None,
        scale: float,
        win_l: int,
        win_r: int,
        det: bool,
        replay: tuple[dict[str, Any], bool, int, int] | None,
        fa3_fwd: Any,
        fa3_bwd: Any,
    ) -> torch.Tensor:
        if replay is not None and replay[1] and "out" in replay[0]:
            slot = replay[0]
            out, lse = slot.pop("out"), slot.pop("lse")
            if (lease := slot.pop("_lease", None)) is not None:
                lease.release()
            out = out.view_as(out)
        else:
            out, lse, *_ = fa3_fwd(
                q,
                k,
                v,
                None,
                None,
                None,
                None,
                cu_q,
                cu_k,
                None,
                None,
                None,
                mq,
                mk,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                scale,
                causal=True,
                window_size_left=win_l,
                window_size_right=win_r,
                attention_chunk=0,
                softcap=0.0,
                num_splits=1,
                pack_gqa=None,
                sm_margin=0,
            )
            if replay is not None and not replay[1]:
                need = out.nbytes + lse.nbytes
                if (lease := _acquire_replay_lease(x_ref, need, replay[2], replay[3])) is not None:
                    replay[0].update(out=out.detach(), lse=lse.detach(), _lease=lease)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.mq, ctx.mk, ctx.scale, ctx.win_l, ctx.win_r, ctx.det, ctx.fa3_bwd = (
            mq,
            mk,
            scale,
            win_l,
            win_r,
            det,
            fa3_bwd,
        )
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        ctx.fa3_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_q,
            cu_k,
            None,
            None,
            ctx.mq,
            ctx.mk,
            dq,
            dk,
            dv,
            ctx.scale,
            True,
            ctx.win_l,
            ctx.win_r,
            0.0,
            ctx.det,
            0,
        )
        return (
            dq[..., : q.shape[-1]],
            dk[..., : k.shape[-1]],
            dv[..., : v.shape[-1]],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _run_direct_fa3(
    module: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    hidden_states: torch.Tensor,
    kwargs: dict[str, Any],
) -> torch.Tensor | None:
    """Direct Hopper FA3 BSHD path covering single-doc dense, packed multi-doc varlen, and RecomputeScope replay."""
    funcs = _get_fa3_funcs()
    if funcs is None:
        return None
    dense_fn, varlen_fn, fa3_fwd, fa3_bwd = funcs
    window = (module.sliding_window - 1, 0) if module.sliding_window is not None else (-1, -1)
    det = flash_attention_deterministic()
    cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    is_varlen = cu_q is not None and cu_k is not None and not (cu_q.numel() == 2 and q.shape[0] == 1)
    replay = (
        _get_replay_arg(module, "fa3")
        if (tuning["fa3_replay"] and fa3_fwd is not None and fa3_bwd is not None)
        else None
    )
    if replay is not None:
        x_ref = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        if is_varlen:
            bsz, seqlen = q.shape[0], q.shape[1]
            out = _MuseReplayFA3Fn.apply(
                q.reshape(bsz * seqlen, q.shape[2], q.shape[3]),
                k.reshape(bsz * seqlen, k.shape[2], k.shape[3]),
                v.reshape(bsz * seqlen, v.shape[2], v.shape[3]),
                x_ref,
                cu_q,
                cu_k,
                int(kwargs["max_length_q"]),
                int(kwargs["max_length_k"]),
                float(module.scaling),
                int(window[0]),
                int(window[1]),
                bool(det),
                replay,
                fa3_fwd,
                fa3_bwd,
            )
            return out.view(bsz, seqlen, q.shape[2], q.shape[3])
        return _MuseReplayFA3Fn.apply(
            q,
            k,
            v,
            x_ref,
            None,
            None,
            None,
            None,
            float(module.scaling),
            int(window[0]),
            int(window[1]),
            bool(det),
            replay,
            fa3_fwd,
            fa3_bwd,
        )
    if is_varlen:
        bsz, seqlen = q.shape[0], q.shape[1]
        out = varlen_fn(
            q.reshape(bsz * seqlen, q.shape[2], q.shape[3]),
            k.reshape(bsz * seqlen, k.shape[2], k.shape[3]),
            v.reshape(bsz * seqlen, v.shape[2], v.shape[3]),
            cu_q,
            cu_k,
            int(kwargs["max_length_q"]),
            int(kwargs["max_length_k"]),
            softmax_scale=module.scaling,
            causal=True,
            window_size=window,
            deterministic=det,
        )
        return (out[0] if isinstance(out, tuple) else out).view(bsz, seqlen, q.shape[2], q.shape[3])
    out = dense_fn(q, k, v, softmax_scale=module.scaling, causal=True, window_size=window, deterministic=det)
    return out[0] if isinstance(out, tuple) else out


def _attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self, hidden_states: torch.Tensor, position_embeddings=None, attention_mask=None, cache=None, **kwargs
    ):
        def _fb():
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        attn_impl = getattr(self.config, "_attn_implementation", "")
        if not (
            _is_plain_cuda_tensor(hidden_states)
            and is_hopper_cuda(hidden_states.device)
            and cache is None
            and attention_mask is None
            and (not self.training or self.attention_dropout == 0.0)
            and not kwargs.get("output_attentions", False)
            and attn_impl in ("flash_attention_3", "flash_attention_2")
            and get_muse_ptx_module() is not None
            and _get_fa3_funcs() is not None
        ):
            return _fb()
        bsz, seqlen, _ = hidden_states.shape
        hd = self.head_dim
        packed = getattr(self, "_muse_packed_qkvg", None)
        qkvg = None
        if packed is not None and hidden_states.dtype == packed.dtype:
            q_dim, kv_dim = self.config.num_attention_heads * hd, self.config.num_key_value_heads * hd
            dims = (q_dim, kv_dim, kv_dim, q_dim)
            specs, ab_args, o_off, ok = [], [], 0, True
            for proj, sz in zip((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), dims, strict=True):
                info = _extract_single_lora(proj)
                if info is not None and 0.0 <= info[4] < 1.0:
                    specs.append((o_off, sz, info[3], info[4] if self.training else 0.0))
                    ab_args.extend((info[1], info[2]))
                elif not (isinstance(proj, nn.Linear) and proj.bias is None and not proj.weight.requires_grad):
                    ok = False
                    break
                o_off += sz
            if ok and specs:
                qkvg = _PackedFrozenLoRAFn.apply(
                    hidden_states,
                    hidden_states,
                    packed,
                    getattr(self, "_muse_packed_a_qkvg", None),
                    tuple(specs),
                    _get_replay_arg(self, "qkvg"),
                    *ab_args,
                )
        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        qk_eps = getattr(self.qk_norm, "eps", getattr(self.qk_norm, "variance_epsilon", 1e-6))
        if qkvg is not None:
            nq, nkv = self.config.num_attention_heads, self.config.num_key_value_heads
            q_dim, kv_dim = nq * hd, nkv * hd
            q_s, k_s, v_s, gate_raw = qkvg.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
            q_bshd, k_bshd, v_bshd = muse_qknorm_rope_bshd(
                q_s.view(bsz, seqlen, nq, hd),
                k_s.view(bsz, seqlen, nkv, hd),
                cos,
                sin,
                qk_eps,
                self.qk_scale_factor,
                v_bshd=v_s.view(bsz, seqlen, nkv, hd),
            )
        else:
            q_lin, k_lin = self.q_proj(hidden_states), self.k_proj(hidden_states)
            v_lin, gate_raw = self.v_proj(hidden_states), self.gate_proj(hidden_states)
            if not (_is_plain_cuda_tensor(q_lin) and _is_plain_cuda_tensor(k_lin) and _is_plain_cuda_tensor(v_lin)):
                return _fb()
            q_dim, kv_dim = q_lin.shape[-1], k_lin.shape[-1]
            nq, nkv = q_dim // hd, kv_dim // hd
            v_bshd = v_lin.view(bsz, seqlen, nkv, hd).contiguous()
            q_bshd, k_bshd = muse_qknorm_rope_bshd(
                q_lin.view(bsz, seqlen, nq, hd),
                k_lin.view(bsz, seqlen, nkv, hd),
                cos,
                sin,
                qk_eps,
                self.qk_scale_factor,
            )
        attn_out = _run_direct_fa3(self, q_bshd, k_bshd, v_bshd, hidden_states, kwargs)
        if attn_out is None:
            return _fb()
        attn_flat = attn_out.reshape(bsz, seqlen, q_dim)
        o_info = _extract_single_lora(self.o_proj) if tuning["fused_gate_o"] else None
        if o_info is not None and 0.0 <= o_info[4] < 1.0 and o_info[0].dtype == attn_flat.dtype:
            return _FusedGateMulOProjLoRAFn.apply(
                attn_flat,
                gate_raw,
                o_info[0],
                o_info[1],
                o_info[2],
                o_info[3],
                o_info[4] if self.training else 0.0,
                _get_replay_arg(self, "o_proj"),
            ), None
        return self.o_proj(muse_gate_sigmoid_mul(attn_flat, gate_raw)), None

    return forward


def _decoder_layer_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not (
            _is_plain_cuda_tensor(hidden_states)
            and is_hopper_cuda(hidden_states.device)
            and get_muse_ptx_module() is not None
            and _is_plain_cuda_tensor(self.input_layernorm.weight)
            and _is_plain_cuda_tensor(self.post_attention_layernorm.weight)
            and _is_plain_cuda_tensor(self.pre_feedforward_layernorm.weight)
            and _is_plain_cuda_tensor(self.post_feedforward_layernorm.weight)
        ):
            return upstream(self, hidden_states, *args, **kwargs)
        residual = hidden_states
        normed = muse_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps, 1.0)
        attn_out, _ = self.self_attn(normed, *args, **kwargs)
        p1, p2, p3 = self.post_attention_layernorm, self.pre_feedforward_layernorm, self.post_feedforward_layernorm
        residual, mlp_in = muse_post_norm_res_pre_norm(attn_out, residual, p1.weight, p2.weight, p1.eps, p2.eps, 1.0)
        out, _ = muse_post_norm_res_pre_norm(self.mlp(mlp_in), residual, p3.weight, None, p3.eps, 1e-5, 1.0)
        return out

    return forward


def _conditional_gen_forward(upstream, output_cls):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, labels=None, logits_to_keep: int | torch.Tensor = 0, **kwargs):
        if not (
            labels is not None
            and self.training
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and isinstance(self.lm_head, nn.Linear)
            and self.lm_head.bias is None
            and _is_plain_cuda_tensor(self.lm_head.weight)
            and is_hopper_cuda(self.lm_head.weight.device)
            and get_muse_ptx_module() is not None
            and kwargs.get("return_dict") is not False
        ):
            return upstream(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        num_items = kwargs.pop("num_items_in_batch", None)
        outputs = self.model(*args, **kwargs)
        text_cfg = self.config.text_config
        loss, token_acc = muse_softcap_flce(
            outputs.last_hidden_state,
            self.lm_head.weight,
            labels,
            logit_scale=float(text_cfg.output_multiplier),
            softcap=float(text_cfg.final_logit_softcapping),
            num_items_in_batch=num_items,
        )
        result = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result.token_accuracy = token_acc
        return result

    return forward


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Rank-local load-time sm_90a compile and warmup for Muse Glimmer models."""
    if not is_hopper_cuda() or not any(type(m).__name__ == "MuseGlimmerTextDecoderLayer" for m in model.modules()):
        return
    get_muse_ptx_module()
    x = torch.ones(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    muse_rmsnorm(x, w, 1e-5, 1.0).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Patch Muse Glimmer modeling classes once for Hopper sm_90a PTX kernels."""
    global _patches_applied
    if _patches_applied or muse_modeling is None:
        return
    mm = muse_modeling
    for cls, params, name in (
        (mm.MuseGlimmerRMSNorm, ("self", "hidden_states"), "_rmsnorm_forward"),
        (mm.MuseGlimmerTextCenteredRMSNorm, ("self", "x"), "_centered_rmsnorm_forward"),
        (mm.MuseGlimmerTextMLP, ("self", "x"), "_mlp_forward"),
        (
            mm.MuseGlimmerTextAttention,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        ),
        (
            mm.MuseGlimmerTextDecoderLayer,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        ),
    ):
        verify_upstream_parameters(cls.forward, params, name)
    patch_layer_forward(mm.MuseGlimmerRMSNorm, _rmsnorm_forward)
    patch_layer_forward(mm.MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    patch_layer_forward(mm.MuseGlimmerTextMLP, _mlp_forward(mm.MuseGlimmerTextMLP.forward))
    patch_layer_forward(mm.MuseGlimmerTextAttention, _attention_forward(mm.MuseGlimmerTextAttention.forward))
    patch_layer_forward(mm.MuseGlimmerTextDecoderLayer, _decoder_layer_forward(mm.MuseGlimmerTextDecoderLayer.forward))
    mm.MuseGlimmerTextDecoderLayer._halo_should_skip_gc = _muse_should_skip_gc
    patch_layer_forward(
        mm.MuseGlimmerForConditionalGeneration,
        _conditional_gen_forward(mm.MuseGlimmerForConditionalGeneration.forward, mm.MuseGlimmerCausalLMOutputWithPast),
    )
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    _patches_applied = True
    if is_global_main_process():
        logger.info("Applied Meta Muse Glimmer Hopper sm_90a family patches")
