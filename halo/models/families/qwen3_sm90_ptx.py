"""Hopper SM90A PTX fusions for dense Qwen3 (packed MLP/QKV, BSHD FA3 dense/varlen, Add+RMSNorm)."""

from __future__ import annotations

import functools
import inspect
import logging
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.sm90_ptx_norms_and_loss import (
    get_core_ptx_ext,
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    ptx_rmsnorm,
    warm_core_ptx_ext,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FUSED_MARKER = "_halo_qwen3_sm90_ptx_fused"
_HALF_DTYPES = (torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize=2)
def _get_fa3_bshd_fn():
    """Return a thin wrapper around FA3's dense `flash_attn_func` (direct BSHD)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=False)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, deterministic: bool) -> torch.Tensor:
        out = (
            fn(q, k, v, softmax_scale=scaling, causal=True, deterministic=deterministic)
            if has_det
            else fn(q, k, v, softmax_scale=scaling, causal=True)
        )
        return out[0] if isinstance(out, tuple) else out

    return _call


@functools.lru_cache(maxsize=2)
def _get_fa3_varlen_fn():
    """Return a thin wrapper around FA3's `flash_attn_varlen_func` (direct BSHD for packed docs)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=True)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        scaling: float,
        deterministic: bool,
    ) -> torch.Tensor:
        out = (
            fn(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_q,
                max_k,
                softmax_scale=scaling,
                causal=True,
                deterministic=deterministic,
            )
            if has_det
            else fn(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=scaling, causal=True)
        )
        return out[0] if isinstance(out, tuple) else out

    return _call


def _extract_varlen_args(bsz: int, kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    if bsz != 1:
        return None
    cu_q = kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens_q"))
    cu_k = kwargs.get("cu_seq_lens_k", kwargs.get("cu_seqlens_k"))
    max_q = kwargs.get("max_length_q", kwargs.get("max_seqlen_q"))
    max_k = kwargs.get("max_length_k", kwargs.get("max_seqlen_k"))
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and isinstance(max_q, int)
        and isinstance(max_k, int)
    ):
        return cu_q, cu_k, max_q, max_k
    return None


def _is_single_doc_varlen(bsz: int, seq_len: int, kwargs: dict) -> bool:
    vargs = _extract_varlen_args(bsz, kwargs)
    if vargs is None:
        return False
    cu_q, cu_k, max_q, max_k = vargs
    return cu_q.numel() == 2 and cu_k.numel() == 2 and max_q == seq_len and max_k == seq_len


def _is_plain_linear_no_bias(mod: object) -> bool:
    if type(mod) is not nn.Linear or mod.bias is not None:
        return False
    w = mod.weight
    return type(w) is nn.Parameter and type(w.data) is torch.Tensor and w.is_floating_point()


def _is_peft_lora_linear(mod: object) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "base_layer")
        and hasattr(mod, "lora_A")
        and hasattr(mod, "lora_B")
        and hasattr(mod, "scaling")
        and hasattr(mod, "active_adapters")
    )


def _extract_fast_lora_parts(
    mod: nn.Module, x_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    if getattr(mod, "lora_magnitude_vector", None):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    use_dora = getattr(mod, "use_dora", None)
    if isinstance(use_dora, dict) and use_dora.get(adapter, False):
        return None
    if adapter not in mod.lora_A or adapter not in mod.lora_B or adapter not in mod.scaling:
        return None
    drop_map = getattr(mod, "lora_dropout", None)
    drop_mod = drop_map[adapter] if (drop_map is not None and adapter in drop_map) else None
    if drop_mod is None or isinstance(drop_mod, nn.Identity):
        drop_p = 0.0
    elif isinstance(drop_mod, nn.Dropout):
        drop_p = float(drop_mod.p) if mod.training else 0.0
    else:
        return None
    if drop_p >= 1.0:
        return None
    base = mod.base_layer
    la, lb = mod.lora_A[adapter], mod.lora_B[adapter]
    if not (
        type(base) is nn.Linear
        and base.bias is None
        and not base.weight.requires_grad
        and type(la) is nn.Linear
        and type(lb) is nn.Linear
        and la.bias is None
        and lb.bias is None
    ):
        return None
    w_base, w_a, w_b = base.weight, la.weight, lb.weight
    if not (
        w_base.is_cuda
        and w_base.dtype == x_dtype
        and w_a.dtype in (x_dtype, torch.float32)
        and w_b.dtype in (x_dtype, torch.float32)
        and type(w_base.data) is torch.Tensor
        and type(w_a.data) is torch.Tensor
        and type(w_b.data) is torch.Tensor
    ):
        return None
    return w_base, w_a, w_b, float(mod.scaling[adapter]), drop_p


def _pack_frozen_base_weights(projs: tuple[nn.Module, ...]) -> torch.Tensor | None:
    """Pack frozen base `nn.Linear` weights into 1 contiguous tensor and alias `.data` back (0 extra VRAM)."""
    weights: list[torch.Tensor] = []
    for proj in projs:
        if not _is_peft_lora_linear(proj):
            return None
        base = proj.base_layer
        if not (
            type(base) is nn.Linear
            and base.bias is None
            and not base.weight.requires_grad
            and base.weight.is_cuda
            and base.weight.dtype in _HALF_DTYPES
            and type(base.weight.data) is torch.Tensor
        ):
            return None
        weights.append(base.weight)
    if len({(w.device, w.dtype, w.shape[1]) for w in weights}) != 1:
        return None
    with torch.no_grad():
        packed = torch.cat([w.data for w in weights], dim=0).contiguous()
        offset = 0
        for proj, w in zip(projs, weights, strict=True):
            rows = w.shape[0]
            proj.base_layer.weight.data = packed[offset : offset + rows]
            offset += rows
    return packed


class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
        drop_p: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_a_c = w_a if w_a.dtype == x_2d.dtype else w_a.to(x_2d.dtype)
        w_b_c = w_b if w_b.dtype == x_2d.dtype else w_b.to(x_2d.dtype)
        y = torch.mm(x_2d, w_base.t())
        if drop_p > 0.0:
            x_drop, d_seed, d_off = get_core_ptx_ext().ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa = torch.mm(x_drop, w_a_c.t())
            del x_drop
        else:
            d_seed, d_off = 0, 0
            xa = torch.mm(x_2d, w_a_c.t())
        y.addmm_(xa, w_b_c.t(), beta=1.0, alpha=scale)
        ctx.save_for_backward(x_2d, xa, w_base, w_a_c, w_b_c)
        ctx.orig_shape = orig_shape
        ctx.scale = scale
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        ctx.w_a_dtype = w_a.dtype
        ctx.w_b_dtype = w_b.dtype
        return y.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, xa, w_base, w_a_c, w_b_c = ctx.saved_tensors
        dy_2d = dy.reshape(-1, w_base.shape[0])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        if dy_2d.dtype != x_2d.dtype:
            dy_2d = dy_2d.to(x_2d.dtype)
        need_dx, need_da, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        scale, drop_p = ctx.scale, ctx.drop_p
        d_wb = None
        if need_db:
            d_wb = torch.mm(dy_2d.t(), xa)
            if scale != 1.0:
                d_wb.mul_(scale)
            if d_wb.dtype != ctx.w_b_dtype:
                d_wb = d_wb.to(ctx.w_b_dtype)
        dx = d_wa = None
        if need_dx or need_da:
            dxa = torch.mm(dy_2d, w_b_c)
            if scale != 1.0:
                dxa.mul_(scale)
            if drop_p > 0.0:
                dx_2d = torch.mm(dy_2d, w_base) if need_dx else None
                dx_lora_raw = torch.mm(dxa, w_a_c) if need_dx else None
                x_drop_tmp = torch.empty_like(x_2d) if need_da else None
                get_core_ptx_ext().ptx_philox_dropout_bwd_add_cuda(
                    dx_2d, dx_lora_raw, x_2d if need_da else None, x_drop_tmp, drop_p, ctx.d_seed, ctx.d_off
                )
                if need_da and x_drop_tmp is not None:
                    d_wa = torch.mm(dxa.t(), x_drop_tmp)
                    del x_drop_tmp
                    if d_wa.dtype != ctx.w_a_dtype:
                        d_wa = d_wa.to(ctx.w_a_dtype)
                if dx_2d is not None:
                    dx = dx_2d.view(ctx.orig_shape)
            else:
                if need_da:
                    d_wa = torch.mm(dxa.t(), x_2d)
                    if d_wa.dtype != ctx.w_a_dtype:
                        d_wa = d_wa.to(ctx.w_a_dtype)
                if need_dx:
                    dx_2d = torch.mm(dy_2d, w_base)
                    dx_2d.addmm_(dxa, w_a_c, beta=1.0, alpha=1.0)
                    dx = dx_2d.view(ctx.orig_shape)
        return dx, None, d_wa, d_wb, None, None


class _FusedGateUpSwiGLUFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        w_a_g: torch.Tensor,
        w_b_g: torch.Tensor,
        w_a_u: torch.Tensor,
        w_b_u: torch.Tensor,
        scale_g: float,
        scale_u: float,
        drop_p: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        inter_dim = w_gu.shape[0] // 2
        w_a_g_c = w_a_g if w_a_g.dtype == x_2d.dtype else w_a_g.to(x_2d.dtype)
        w_b_g_c = w_b_g if w_b_g.dtype == x_2d.dtype else w_b_g.to(x_2d.dtype)
        w_a_u_c = w_a_u if w_a_u.dtype == x_2d.dtype else w_a_u.to(x_2d.dtype)
        w_b_u_c = w_b_u if w_b_u.dtype == x_2d.dtype else w_b_u.to(x_2d.dtype)
        r_g = w_a_g_c.shape[0]
        ext = get_core_ptx_ext()
        gu = torch.mm(x_2d, w_gu.t())
        a_gu = torch.cat((w_a_g_c, w_a_u_c), dim=0)
        if drop_p > 0.0:
            x_drop, d_seed, d_off = ext.ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa_gu = torch.mm(x_drop, a_gu.t())
            del x_drop
        else:
            d_seed, d_off = 0, 0
            xa_gu = torch.mm(x_2d, a_gu.t())
        gu[:, :inter_dim].addmm_(xa_gu[:, :r_g], w_b_g_c.t(), beta=1.0, alpha=scale_g)
        gu[:, inter_dim:].addmm_(xa_gu[:, r_g:], w_b_u_c.t(), beta=1.0, alpha=scale_u)
        h = ext.packed_swiglu_fwd_cuda(gu)
        ctx.save_for_backward(x_2d, gu, xa_gu, w_gu, a_gu, w_b_g_c, w_b_u_c)
        ctx.orig_shape = orig_shape
        ctx.dims = (inter_dim, r_g)
        ctx.scales = (scale_g, scale_u)
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        ctx.dtypes = (w_a_g.dtype, w_b_g.dtype, w_a_u.dtype, w_b_u.dtype)
        return h.view(*orig_shape[:-1], inter_dim)

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        x_2d, gu, xa_gu, w_gu, a_gu, w_b_g_c, w_b_u_c = ctx.saved_tensors
        inter_dim, r_g = ctx.dims
        scale_g, scale_u = ctx.scales
        drop_p = ctx.drop_p
        dt_ag, dt_bg, dt_au, dt_bu = ctx.dtypes
        dh_2d = dh.reshape(-1, inter_dim)
        if not dh_2d.is_contiguous():
            dh_2d = dh_2d.contiguous()
        if dh_2d.dtype != gu.dtype:
            dh_2d = dh_2d.to(gu.dtype)
        ext = get_core_ptx_ext()
        dgu, _ = ext.packed_swiglu_bwd_recompute_cuda(dh_2d, gu, False)
        dg_2d, du_2d = dgu[:, :inter_dim], dgu[:, inter_dim:]
        need_dx = ctx.needs_input_grad[0]
        need_da_g, need_db_g = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        need_da_u, need_db_u = ctx.needs_input_grad[4], ctx.needs_input_grad[5]
        need_da = need_da_g or need_da_u
        d_wb_g = d_wb_u = None
        if need_db_g:
            d_wb_g = torch.mm(dg_2d.t(), xa_gu[:, :r_g])
            if scale_g != 1.0:
                d_wb_g.mul_(scale_g)
            if d_wb_g.dtype != dt_bg:
                d_wb_g = d_wb_g.to(dt_bg)
        if need_db_u:
            d_wb_u = torch.mm(du_2d.t(), xa_gu[:, r_g:])
            if scale_u != 1.0:
                d_wb_u.mul_(scale_u)
            if d_wb_u.dtype != dt_bu:
                d_wb_u = d_wb_u.to(dt_bu)
        dx = d_wa_g = d_wa_u = None
        if need_dx or need_da:
            dxa_g = torch.mm(dg_2d, w_b_g_c)
            if scale_g != 1.0:
                dxa_g.mul_(scale_g)
            dxa_u = torch.mm(du_2d, w_b_u_c)
            if scale_u != 1.0:
                dxa_u.mul_(scale_u)
            dxa_gu = torch.cat((dxa_g, dxa_u), dim=1)
            if drop_p > 0.0:
                dx_2d = torch.mm(dgu, w_gu) if need_dx else None
                dx_lora_raw = torch.mm(dxa_gu, a_gu) if need_dx else None
                x_drop_tmp = torch.empty_like(x_2d) if need_da else None
                ext.ptx_philox_dropout_bwd_add_cuda(
                    dx_2d, dx_lora_raw, x_2d if need_da else None, x_drop_tmp, drop_p, ctx.d_seed, ctx.d_off
                )
                if need_da and x_drop_tmp is not None:
                    d_a_gu = torch.mm(dxa_gu.t(), x_drop_tmp)
                    del x_drop_tmp
                    if need_da_g:
                        d_wa_g = d_a_gu[:r_g].contiguous().to(dt_ag)
                    if need_da_u:
                        d_wa_u = d_a_gu[r_g:].contiguous().to(dt_au)
                if dx_2d is not None:
                    dx = dx_2d.view(ctx.orig_shape)
            else:
                if need_da:
                    d_a_gu = torch.mm(dxa_gu.t(), x_2d)
                    if need_da_g:
                        d_wa_g = d_a_gu[:r_g].contiguous().to(dt_ag)
                    if need_da_u:
                        d_wa_u = d_a_gu[r_g:].contiguous().to(dt_au)
                if need_dx:
                    dx_2d = torch.mm(dgu, w_gu)
                    dx_2d.addmm_(dxa_gu, a_gu, beta=1.0, alpha=1.0)
                    dx = dx_2d.view(ctx.orig_shape)
        return dx, None, d_wa_g, d_wb_g, d_wa_u, d_wb_u, None, None, None


class _FusedQKVFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv: torch.Tensor,
        w_a_q: torch.Tensor,
        w_b_q: torch.Tensor,
        w_a_k: torch.Tensor,
        w_b_k: torch.Tensor,
        w_a_v: torch.Tensor,
        w_b_v: torch.Tensor,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        scale_q: float,
        scale_k: float,
        scale_v: float,
        drop_p: float,
    ) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        x_2d = x.reshape(-1, hidden)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_a_q_c = w_a_q if w_a_q.dtype == x_2d.dtype else w_a_q.to(x_2d.dtype)
        w_b_q_c = w_b_q if w_b_q.dtype == x_2d.dtype else w_b_q.to(x_2d.dtype)
        w_a_k_c = w_a_k if w_a_k.dtype == x_2d.dtype else w_a_k.to(x_2d.dtype)
        w_b_k_c = w_b_k if w_b_k.dtype == x_2d.dtype else w_b_k.to(x_2d.dtype)
        w_a_v_c = w_a_v if w_a_v.dtype == x_2d.dtype else w_a_v.to(x_2d.dtype)
        w_b_v_c = w_b_v if w_b_v.dtype == x_2d.dtype else w_b_v.to(x_2d.dtype)
        r_q, r_k = w_a_q_c.shape[0], w_a_k_c.shape[0]
        qk_dim = q_dim + k_dim
        total_out = qk_dim + v_dim
        qkv = torch.mm(x_2d, w_qkv.t())
        a_qkv = torch.cat((w_a_q_c, w_a_k_c, w_a_v_c), dim=0)
        if drop_p > 0.0:
            x_drop, d_seed, d_off = get_core_ptx_ext().ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa_qkv = torch.mm(x_drop, a_qkv.t())
            del x_drop
        else:
            d_seed, d_off = 0, 0
            xa_qkv = torch.mm(x_2d, a_qkv.t())
        qkv[:, :q_dim].addmm_(xa_qkv[:, :r_q], w_b_q_c.t(), beta=1.0, alpha=scale_q)
        qkv[:, q_dim:qk_dim].addmm_(xa_qkv[:, r_q : r_q + r_k], w_b_k_c.t(), beta=1.0, alpha=scale_k)
        qkv[:, qk_dim:].addmm_(xa_qkv[:, r_q + r_k :], w_b_v_c.t(), beta=1.0, alpha=scale_v)
        ctx.save_for_backward(x_2d, xa_qkv, w_qkv, a_qkv, w_b_q_c, w_b_k_c, w_b_v_c)
        ctx.orig_shape = (bsz, seq_len, hidden)
        ctx.dims = (q_dim, k_dim, v_dim, r_q, r_k)
        ctx.scales = (scale_q, scale_k, scale_v)
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        ctx.dtypes = (w_a_q.dtype, w_b_q.dtype, w_a_k.dtype, w_b_k.dtype, w_a_v.dtype, w_b_v.dtype)
        return qkv.view(bsz, seq_len, total_out)

    @staticmethod
    def backward(ctx, dqkv_3d: torch.Tensor):
        x_2d, xa_qkv, w_qkv, a_qkv, w_b_q_c, w_b_k_c, w_b_v_c = ctx.saved_tensors
        q_dim, k_dim, v_dim, r_q, r_k = ctx.dims
        scale_q, scale_k, scale_v = ctx.scales
        drop_p = ctx.drop_p
        dt_aq, dt_bq, dt_ak, dt_bk, dt_av, dt_bv = ctx.dtypes
        qk_dim = q_dim + k_dim
        dqkv = dqkv_3d.reshape(-1, qk_dim + v_dim)
        if not dqkv.is_contiguous():
            dqkv = dqkv.contiguous()
        if dqkv.dtype != x_2d.dtype:
            dqkv = dqkv.to(x_2d.dtype)
        dq_2d, dk_2d, dv_2d = dqkv[:, :q_dim], dqkv[:, q_dim:qk_dim], dqkv[:, qk_dim:]
        need_dx = ctx.needs_input_grad[0]
        need_da_q, need_db_q = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        need_da_k, need_db_k = ctx.needs_input_grad[4], ctx.needs_input_grad[5]
        need_da_v, need_db_v = ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        need_da = need_da_q or need_da_k or need_da_v
        d_wb_q = d_wb_k = d_wb_v = None
        if need_db_q:
            d_wb_q = torch.mm(dq_2d.t(), xa_qkv[:, :r_q])
            if scale_q != 1.0:
                d_wb_q.mul_(scale_q)
            if d_wb_q.dtype != dt_bq:
                d_wb_q = d_wb_q.to(dt_bq)
        if need_db_k:
            d_wb_k = torch.mm(dk_2d.t(), xa_qkv[:, r_q : r_q + r_k])
            if scale_k != 1.0:
                d_wb_k.mul_(scale_k)
            if d_wb_k.dtype != dt_bk:
                d_wb_k = d_wb_k.to(dt_bk)
        if need_db_v:
            d_wb_v = torch.mm(dv_2d.t(), xa_qkv[:, r_q + r_k :])
            if scale_v != 1.0:
                d_wb_v.mul_(scale_v)
            if d_wb_v.dtype != dt_bv:
                d_wb_v = d_wb_v.to(dt_bv)
        dx = d_wa_q = d_wa_k = d_wa_v = None
        if need_dx or need_da:
            dxa_q = torch.mm(dq_2d, w_b_q_c)
            if scale_q != 1.0:
                dxa_q.mul_(scale_q)
            dxa_k = torch.mm(dk_2d, w_b_k_c)
            if scale_k != 1.0:
                dxa_k.mul_(scale_k)
            dxa_v = torch.mm(dv_2d, w_b_v_c)
            if scale_v != 1.0:
                dxa_v.mul_(scale_v)
            dxa_qkv = torch.cat((dxa_q, dxa_k, dxa_v), dim=1)
            if drop_p > 0.0:
                dx_2d = torch.mm(dqkv, w_qkv) if need_dx else None
                dx_lora_raw = torch.mm(dxa_qkv, a_qkv) if need_dx else None
                x_drop_tmp = torch.empty_like(x_2d) if need_da else None
                get_core_ptx_ext().ptx_philox_dropout_bwd_add_cuda(
                    dx_2d, dx_lora_raw, x_2d if need_da else None, x_drop_tmp, drop_p, ctx.d_seed, ctx.d_off
                )
                if need_da and x_drop_tmp is not None:
                    d_a_qkv = torch.mm(dxa_qkv.t(), x_drop_tmp)
                    del x_drop_tmp
                    if need_da_q:
                        d_wa_q = d_a_qkv[:r_q].contiguous().to(dt_aq)
                    if need_da_k:
                        d_wa_k = d_a_qkv[r_q : r_q + r_k].contiguous().to(dt_ak)
                    if need_da_v:
                        d_wa_v = d_a_qkv[r_q + r_k :].contiguous().to(dt_av)
                if dx_2d is not None:
                    dx = dx_2d.view(ctx.orig_shape)
            else:
                if need_da:
                    d_a_qkv = torch.mm(dxa_qkv.t(), x_2d)
                    if need_da_q:
                        d_wa_q = d_a_qkv[:r_q].contiguous().to(dt_aq)
                    if need_da_k:
                        d_wa_k = d_a_qkv[r_q : r_q + r_k].contiguous().to(dt_ak)
                    if need_da_v:
                        d_wa_v = d_a_qkv[r_q + r_k :].contiguous().to(dt_av)
                if need_dx:
                    dx_2d = torch.mm(dqkv, w_qkv)
                    dx_2d.addmm_(dxa_qkv, a_qkv, beta=1.0, alpha=1.0)
                    dx = dx_2d.view(ctx.orig_shape)
        return dx, None, d_wa_q, d_wb_q, d_wa_k, d_wb_k, d_wa_v, d_wb_v, None, None, None, None, None, None, None


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", 1e-6)
    return float(eps)


def _fused_mlp_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    del module, local_metadata
    key = f"{prefix}gate_up_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        half = w.shape[0] // 2
        state_dict[f"{prefix}gate_proj.weight"] = w[:half].contiguous()
        state_dict[f"{prefix}up_proj.weight"] = w[half:].contiguous()


def _fused_mlp_load_pre_hook(
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    gk, uk = f"{prefix}gate_proj.weight", f"{prefix}up_proj.weight"
    if gk in state_dict and uk in state_dict:
        state_dict[f"{prefix}gate_up_weight"] = torch.cat((state_dict.pop(gk), state_dict.pop(uk)), dim=0).contiguous()


def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return ptx_fused_packed_swiglu_mlp(x, self.gate_up_weight, self.down_proj.weight)


def _fuse_qwen3_mlp(mlp: nn.Module) -> bool:
    if getattr(mlp, _FUSED_MARKER, False):
        return False
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if not (
        _is_plain_linear_no_bias(gate_proj)
        and _is_plain_linear_no_bias(up_proj)
        and _is_plain_linear_no_bias(down_proj)
    ):
        return False
    if not is_silu_activation(getattr(mlp, "act_fn", None)):
        return False
    gw, uw, dw = gate_proj.weight, up_proj.weight, down_proj.weight
    if gw.shape != uw.shape or gw.dtype != uw.dtype or gw.dtype != dw.dtype or gw.requires_grad != uw.requires_grad:
        return False

    mlp.gate_up_weight = nn.Parameter(
        torch.cat((gw.data, uw.data), dim=0).contiguous(), requires_grad=gw.requires_grad
    )
    del mlp.gate_proj
    del mlp.up_proj
    mlp._register_state_dict_hook(_fused_mlp_state_dict_hook)
    mlp._register_load_state_dict_pre_hook(_fused_mlp_load_pre_hook)
    mlp.forward = MethodType(_fused_mlp_forward, mlp)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fused_attn_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    del local_metadata
    key = f"{prefix}qkv_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        q_dim = module._halo_num_q_heads * module._halo_head_dim
        kv_dim = module._halo_num_kv_heads * module._halo_head_dim
        state_dict[f"{prefix}q_proj.weight"] = w[:q_dim].contiguous()
        state_dict[f"{prefix}k_proj.weight"] = w[q_dim : q_dim + kv_dim].contiguous()
        state_dict[f"{prefix}v_proj.weight"] = w[q_dim + kv_dim :].contiguous()


def _fused_attn_load_pre_hook(
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    qk, kk, vk = f"{prefix}q_proj.weight", f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"
    if qk in state_dict and kk in state_dict and vk in state_dict:
        state_dict[f"{prefix}qkv_weight"] = torch.cat(
            (state_dict.pop(qk), state_dict.pop(kk), state_dict.pop(vk)), dim=0
        ).contiguous()


def _fast_attn_bshd(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    varlen_args: tuple[torch.Tensor, torch.Tensor, int, int] | None = None,
) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape
    qkv = F.linear(hidden_states, attn.qkv_weight)
    q, k, v = ptx_qkv_qknorm_rope_bshd(
        qkv,
        attn.q_norm.weight,
        attn.k_norm.weight,
        cos,
        sin,
        attn._halo_num_q_heads,
        attn._halo_num_kv_heads,
        attn._halo_head_dim,
        attn._halo_qk_eps,
        mul_in_fp32=False,
    )
    if varlen_args is not None:
        cu_q, cu_k, max_q, max_k = varlen_args
        attn_out = attn._halo_fa3_varlen_fn(
            q.view(seq_len, attn._halo_num_q_heads, attn._halo_head_dim),
            k.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
            v.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
            cu_q,
            cu_k,
            max_q,
            max_k,
            attn.scaling,
            attn._halo_fa_det,
        )
    else:
        attn_out = attn._halo_fa3_fn(q, k, v, attn.scaling, attn._halo_fa_det)
    return F.linear(attn_out.reshape(bsz, seq_len, -1), attn.o_proj.weight)


def _fused_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    past_key_values=None,
    cache=None,
    cache_position=None,
    **kwargs,
):
    bsz, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    has_cache = (past_key_values is not None) or (cache is not None)
    can_fa3 = (
        attention_mask is None
        and not has_cache
        and not kwargs.get("output_attentions", False)
        and TREE_ATTENTION_KEY not in kwargs
        and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
    )
    if can_fa3:
        single_doc = _is_single_doc_varlen(bsz, seq_len, kwargs)
        no_varlen = ("cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs) or single_doc
        if no_varlen and self._halo_fa3_fn is not None:
            return _fast_attn_bshd(self, hidden_states, cos, sin, varlen_args=None), None
        vargs = _extract_varlen_args(bsz, kwargs)
        if vargs is not None and self._halo_fa3_varlen_fn is not None:
            return _fast_attn_bshd(self, hidden_states, cos, sin, varlen_args=vargs), None

    qkv = F.linear(hidden_states, self.qkv_weight)
    q, k, v = ptx_qkv_qknorm_rope_bshd(
        qkv,
        self.q_norm.weight,
        self.k_norm.weight,
        cos,
        sin,
        self._halo_num_q_heads,
        self._halo_num_kv_heads,
        self._halo_head_dim,
        self._halo_qk_eps,
        mul_in_fp32=False,
    )
    q_bhsd, k_bhsd, v_bhsd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    active_cache = cache if cache is not None else past_key_values
    if active_cache is not None:
        k_bhsd, v_bhsd = active_cache.update(
            k_bhsd, v_bhsd, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
        )
    attn_impl = getattr(self.config, "_attn_implementation", "eager")
    attention_interface = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface(
        attn_impl, modeling_qwen3.eager_attention_forward
    )
    attn_out, attn_weights = attention_interface(
        self,
        q_bhsd,
        k_bhsd,
        v_bhsd,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=getattr(self, "sliding_window", None),
        **kwargs,
    )
    return F.linear(attn_out.reshape(bsz, seq_len, -1), self.o_proj.weight), attn_weights


def _fuse_qwen3_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    q_proj, k_proj, v_proj, o_proj = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(attn, "o_proj", None),
    )
    q_norm, k_norm = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    if not (
        _is_plain_linear_no_bias(q_proj)
        and _is_plain_linear_no_bias(k_proj)
        and _is_plain_linear_no_bias(v_proj)
        and _is_plain_linear_no_bias(o_proj)
        and isinstance(q_norm, nn.Module)
        and isinstance(k_norm, nn.Module)
        and isinstance(getattr(q_norm, "weight", None), nn.Parameter)
        and isinstance(getattr(k_norm, "weight", None), nn.Parameter)
    ):
        return False
    if (
        getattr(attn, "sliding_window", None) is not None
        or float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        return False
    qw, kw, vw = q_proj.weight, k_proj.weight, v_proj.weight
    if not (qw.dtype == kw.dtype == vw.dtype and qw.shape[1] == kw.shape[1] == vw.shape[1]):
        return False
    if not (qw.requires_grad == kw.requires_grad == vw.requires_grad):
        return False
    head_dim = int(getattr(attn, "head_dim", 0) or 0)
    if head_dim <= 0 or (qw.shape[0] % head_dim) != 0 or (kw.shape[0] % head_dim) != 0 or kw.shape[0] != vw.shape[0]:
        return False
    q_eps, k_eps = _norm_eps(q_norm), _norm_eps(k_norm)
    if q_eps != k_eps:
        return False

    attn.qkv_weight = nn.Parameter(
        torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous(), requires_grad=qw.requires_grad
    )
    attn._halo_num_q_heads = qw.shape[0] // head_dim
    attn._halo_num_kv_heads = kw.shape[0] // head_dim
    attn._halo_head_dim = head_dim
    attn._halo_qk_eps = q_eps
    attn._halo_fa3_fn = _get_fa3_bshd_fn()
    attn._halo_fa3_varlen_fn = _get_fa3_varlen_fn()
    attn._halo_fa_det = flash_attention_deterministic()
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj
    attn._register_state_dict_hook(_fused_attn_state_dict_hook)
    attn._register_load_state_dict_pre_hook(_fused_attn_load_pre_hook)
    attn.forward = MethodType(_fused_attn_forward, attn)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_linear(mod: nn.Module) -> bool:
    if not _is_peft_lora_linear(mod) or getattr(mod, _FUSED_MARKER, False):
        return False
    orig_forward = mod.forward

    def _fast_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not args and not kwargs and x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES:
            parts = _extract_fast_lora_parts(self, x.dtype)
            if parts is not None:
                w_base, w_a, w_b, scale, drop_p = parts
                return _FusedFrozenBaseLoRALinearFn.apply(x, w_base, w_a, w_b, scale, drop_p)
        return orig_forward(x, *args, **kwargs)

    mod.forward = MethodType(_fast_lora_forward, mod)
    setattr(mod, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_mlp(mlp: nn.Module) -> bool:
    if getattr(mlp, _FUSED_MARKER, False):
        return False
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if not (_is_peft_lora_linear(gate_proj) and _is_peft_lora_linear(up_proj) and down_proj is not None):
        return False
    if not is_silu_activation(getattr(mlp, "act_fn", None)):
        return False
    if gate_proj.base_layer.out_features != up_proj.base_layer.out_features:
        return False
    packed = _pack_frozen_base_weights((gate_proj, up_proj))
    if packed is None:
        return False
    _fuse_qwen3_lora_linear(down_proj)
    mlp._halo_packed_w_gu = packed
    orig_forward = mlp.forward

    def _fused_lora_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES and get_core_ptx_ext() is not None:
            w_gu = getattr(self, "_halo_packed_w_gu", None)
            if w_gu is not None and w_gu.dtype == x.dtype:
                g_parts = _extract_fast_lora_parts(self.gate_proj, x.dtype)
                u_parts = _extract_fast_lora_parts(self.up_proj, x.dtype)
                if g_parts is not None and u_parts is not None and g_parts[4] == u_parts[4]:
                    _, w_a_g, w_b_g, scale_g, drop_p = g_parts
                    _, w_a_u, w_b_u, scale_u, _ = u_parts
                    h = _FusedGateUpSwiGLUFrozenBaseLoRAFn.apply(
                        x, w_gu, w_a_g, w_b_g, w_a_u, w_b_u, scale_g, scale_u, drop_p
                    )
                    return self.down_proj(h)
        return orig_forward(x)

    mlp.forward = MethodType(_fused_lora_mlp_forward, mlp)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    q_proj, k_proj, v_proj, o_proj = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(attn, "o_proj", None),
    )
    q_norm, k_norm = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    if not (
        _is_peft_lora_linear(q_proj)
        and _is_peft_lora_linear(k_proj)
        and _is_peft_lora_linear(v_proj)
        and o_proj is not None
        and isinstance(q_norm, nn.Module)
        and isinstance(k_norm, nn.Module)
        and isinstance(getattr(q_norm, "weight", None), nn.Parameter)
        and isinstance(getattr(k_norm, "weight", None), nn.Parameter)
    ):
        return False
    if (
        getattr(attn, "sliding_window", None) is not None
        or float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        return False
    head_dim = int(getattr(attn, "head_dim", 0) or 0)
    q_dim, k_dim, v_dim = (
        q_proj.base_layer.out_features,
        k_proj.base_layer.out_features,
        v_proj.base_layer.out_features,
    )
    if head_dim <= 0 or (q_dim % head_dim) != 0 or (k_dim % head_dim) != 0 or k_dim != v_dim:
        return False
    q_eps, k_eps = _norm_eps(q_norm), _norm_eps(k_norm)
    if q_eps != k_eps:
        return False
    packed = _pack_frozen_base_weights((q_proj, k_proj, v_proj))
    if packed is None:
        return False
    _fuse_qwen3_lora_linear(o_proj)
    attn._halo_packed_w_qkv = packed
    attn._halo_num_q_heads = q_dim // head_dim
    attn._halo_num_kv_heads = k_dim // head_dim
    attn._halo_head_dim = head_dim
    attn._halo_qk_eps = q_eps
    attn._halo_fa3_fn = _get_fa3_bshd_fn()
    attn._halo_fa3_varlen_fn = _get_fa3_varlen_fn()
    attn._halo_fa_det = flash_attention_deterministic()
    orig_forward = attn.forward

    def _fused_lora_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache=None,
        cache_position=None,
        **kwargs,
    ):
        w_qkv = getattr(self, "_halo_packed_w_qkv", None)
        if (
            w_qkv is not None
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.dtype == w_qkv.dtype
            and get_core_ptx_ext() is not None
        ):
            qp = _extract_fast_lora_parts(self.q_proj, hidden_states.dtype)
            kp = _extract_fast_lora_parts(self.k_proj, hidden_states.dtype)
            vp = _extract_fast_lora_parts(self.v_proj, hidden_states.dtype)
            if qp is not None and kp is not None and vp is not None and qp[4] == kp[4] == vp[4]:
                bsz, seq_len, _ = hidden_states.shape
                cos, sin = position_embeddings
                qkv = _FusedQKVFrozenBaseLoRAFn.apply(
                    hidden_states,
                    w_qkv,
                    qp[1],
                    qp[2],
                    kp[1],
                    kp[2],
                    vp[1],
                    vp[2],
                    q_dim,
                    k_dim,
                    v_dim,
                    qp[3],
                    kp[3],
                    vp[3],
                    qp[4],
                )
                q, k, v = ptx_qkv_qknorm_rope_bshd(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos,
                    sin,
                    self._halo_num_q_heads,
                    self._halo_num_kv_heads,
                    self._halo_head_dim,
                    self._halo_qk_eps,
                    mul_in_fp32=False,
                )
                has_cache = (past_key_values is not None) or (cache is not None)
                can_fa3 = (
                    attention_mask is None
                    and not has_cache
                    and not kwargs.get("output_attentions", False)
                    and TREE_ATTENTION_KEY not in kwargs
                    and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
                )
                if can_fa3:
                    single_doc = _is_single_doc_varlen(bsz, seq_len, kwargs)
                    no_varlen = ("cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs) or single_doc
                    if no_varlen and self._halo_fa3_fn is not None:
                        attn_out = self._halo_fa3_fn(q, k, v, self.scaling, self._halo_fa_det)
                        return self.o_proj(attn_out.reshape(bsz, seq_len, -1)), None
                    vargs = _extract_varlen_args(bsz, kwargs)
                    if vargs is not None and self._halo_fa3_varlen_fn is not None:
                        cu_q, cu_k, max_q, max_k = vargs
                        attn_out = self._halo_fa3_varlen_fn(
                            q.view(seq_len, self._halo_num_q_heads, self._halo_head_dim),
                            k.view(seq_len, self._halo_num_kv_heads, self._halo_head_dim),
                            v.view(seq_len, self._halo_num_kv_heads, self._halo_head_dim),
                            cu_q,
                            cu_k,
                            max_q,
                            max_k,
                            self.scaling,
                            self._halo_fa_det,
                        )
                        return self.o_proj(attn_out.reshape(bsz, seq_len, -1)), None
                q_bhsd, k_bhsd, v_bhsd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                active_cache = cache if cache is not None else past_key_values
                if active_cache is not None:
                    k_bhsd, v_bhsd = active_cache.update(
                        k_bhsd, v_bhsd, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
                    )
                attn_impl = getattr(self.config, "_attn_implementation", "eager")
                attention_interface = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface(
                    attn_impl, modeling_qwen3.eager_attention_forward
                )
                attn_out, attn_weights = attention_interface(
                    self,
                    q_bhsd,
                    k_bhsd,
                    v_bhsd,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=getattr(self, "sliding_window", None),
                    **kwargs,
                )
                return self.o_proj(attn_out.reshape(bsz, seq_len, -1)), attn_weights
        return orig_forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache=cache,
            cache_position=cache_position,
            **kwargs,
        )

    attn.forward = MethodType(_fused_lora_attn_forward, attn)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_residual_norms(backbone: nn.Module) -> int:
    layers = getattr(backbone, "layers", None)
    final_norm = getattr(backbone, "norm", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0 or not isinstance(final_norm, nn.Module):
        return 0
    if not isinstance(getattr(final_norm, "weight", None), nn.Parameter):
        return 0
    for layer in layers:
        if getattr(layer, _FUSED_MARKER, False):
            return 0
        if not (
            hasattr(layer, "input_layernorm")
            and hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "self_attn")
            and hasattr(layer, "mlp")
            and isinstance(getattr(layer.input_layernorm, "weight", None), nn.Parameter)
            and isinstance(getattr(layer.post_attention_layernorm, "weight", None), nn.Parameter)
        ):
            return 0

    residual_box: list[torch.Tensor | None] = [None]

    def _make_layer_fwd(is_first: bool):
        def _fused_layer_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values=None,
            use_cache: bool | None = False,
            cache_position: torch.LongTensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            **kwargs,
        ):
            gc_active = getattr(backbone, "gradient_checkpointing", False) or getattr(
                self, "gradient_checkpointing", False
            )
            if is_first or gc_active:
                residual_box[0] = None
                residual = hidden_states
                normed = ptx_rmsnorm(hidden_states, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False)
            else:
                prev_res = residual_box[0]
                residual_box[0] = None
                if prev_res is not None:
                    normed, residual = ptx_fused_add_rmsnorm(
                        hidden_states, prev_res, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False
                    )
                else:
                    residual = hidden_states
                    normed = ptx_rmsnorm(
                        hidden_states, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False
                    )

            attn_out, _ = self.self_attn(
                hidden_states=normed,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            mlp_in, residual = ptx_fused_add_rmsnorm(
                attn_out, residual, self.post_attention_layernorm.weight, self._halo_post_eps, mul_in_fp32=False
            )
            mlp_out = self.mlp(mlp_in)
            if not kwargs.get("output_hidden_states", False) and not gc_active:
                residual_box[0] = residual
                return mlp_out
            return residual + mlp_out

        return _fused_layer_forward

    def _fused_final_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        prev_res = residual_box[0]
        residual_box[0] = None
        if prev_res is not None and not getattr(backbone, "gradient_checkpointing", False):
            normed, _ = ptx_fused_add_rmsnorm(
                hidden_states, prev_res, self.weight, self._halo_final_eps, mul_in_fp32=False
            )
            return normed
        return ptx_rmsnorm(hidden_states, self.weight, self._halo_final_eps, mul_in_fp32=False)

    for idx, layer in enumerate(layers):
        layer._halo_in_eps = _norm_eps(layer.input_layernorm)
        layer._halo_post_eps = _norm_eps(layer.post_attention_layernorm)
        layer.forward = MethodType(_make_layer_fwd(is_first=(idx == 0)), layer)
        setattr(layer, _FUSED_MARKER, True)
    final_norm._halo_final_eps = _norm_eps(final_norm)
    final_norm.forward = MethodType(_fused_final_norm_forward, final_norm)
    setattr(final_norm, _FUSED_MARKER, True)
    return len(layers)


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    )


def _install_qwen3_backbone_fastpath(backbone: nn.Module) -> bool:
    """Wrap Qwen3Model.forward with a tight fused-layer loop for dense and packed FA3 batches."""
    if getattr(backbone, _FUSED_MARKER, False):
        return False
    layers = getattr(backbone, "layers", None)
    final_norm = getattr(backbone, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or len(layers) == 0
        or final_norm is None
        or getattr(backbone, "embed_tokens", None) is None
        or getattr(backbone, "rotary_emb", None) is None
    ):
        return False
    for layer in layers:
        if not (
            getattr(layer, _FUSED_MARKER, False)
            and getattr(layer.mlp, _FUSED_MARKER, False)
            and hasattr(layer.mlp, "gate_up_weight")
            and getattr(layer.self_attn, _FUSED_MARKER, False)
            and hasattr(layer.self_attn, "qkv_weight")
            and getattr(layer.self_attn, "_halo_fa3_fn", None) is not None
        ):
            return False

    orig_forward = backbone.forward
    pos_ids_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _layers_have_hooks() -> bool:
        if _has_module_hooks(final_norm):
            return True
        return any(
            _has_module_hooks(layer) or _has_module_hooks(layer.self_attn) or _has_module_hooks(layer.mlp)
            for layer in layers
        )

    def _fused_backbone_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        eff_use_cache = bool(use_cache) if use_cache is not None else bool(getattr(self.config, "use_cache", False))
        can_fast = (
            input_ids is not None
            and inputs_embeds is None
            and past_key_values is None
            and kwargs.get("cache") is None
            and not eff_use_cache
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_hidden_states", False)
            and TREE_ATTENTION_KEY not in kwargs
            and not getattr(self, "gradient_checkpointing", False)
            and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
            and input_ids.is_cuda
            and not _layers_have_hooks()
        )
        fast_varlen: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
        use_fast = False
        if can_fast:
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            if _is_single_doc_varlen(bsz, seq_len, kwargs) and position_ids is None:
                use_fast = True
            else:
                vargs = _extract_varlen_args(bsz, kwargs)
                if (
                    vargs is not None
                    and attention_mask is None
                    and layers[0].self_attn._halo_fa3_varlen_fn is not None
                ):
                    use_fast = True
                    fast_varlen = vargs
                elif "cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs and position_ids is None:
                    if attention_mask is None or (
                        isinstance(attention_mask, torch.Tensor)
                        and attention_mask.ndim == 2
                        and attention_mask.shape == (bsz, seq_len)
                        and bool(attention_mask.all().item())
                    ):
                        use_fast = True

        if not use_fast:
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.embed_tokens(input_ids)
        if position_ids is None:
            seq_len = int(input_ids.shape[1])
            pos_key = (seq_len, int(hidden_states.device.index or 0))
            pos_ids = pos_ids_cache.get(pos_key)
            if pos_ids is None:
                pos_ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
                pos_ids_cache[pos_key] = pos_ids
        else:
            pos_ids = position_ids
        cos, sin = self.rotary_emb(hidden_states, pos_ids)

        residual = hidden_states
        normed = ptx_rmsnorm(
            hidden_states, layers[0].input_layernorm.weight, layers[0]._halo_in_eps, mul_in_fp32=False
        )
        mlp_out = hidden_states
        for idx, layer in enumerate(layers):
            if idx > 0:
                normed, residual = ptx_fused_add_rmsnorm(
                    mlp_out, residual, layer.input_layernorm.weight, layer._halo_in_eps, mul_in_fp32=False
                )
            attn_out = _fast_attn_bshd(layer.self_attn, normed, cos, sin, varlen_args=fast_varlen)
            mlp_in, residual = ptx_fused_add_rmsnorm(
                attn_out, residual, layer.post_attention_layernorm.weight, layer._halo_post_eps, mul_in_fp32=False
            )
            mlp_out = ptx_fused_packed_swiglu_mlp(mlp_in, layer.mlp.gate_up_weight, layer.mlp.down_proj.weight)
        final_normed, _ = ptx_fused_add_rmsnorm(
            mlp_out, residual, final_norm.weight, final_norm._halo_final_eps, mul_in_fp32=False
        )
        return BaseModelOutputWithPast(last_hidden_state=final_normed)

    backbone.forward = MethodType(_fused_backbone_forward, backbone)
    setattr(backbone, _FUSED_MARKER, True)
    return True


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Pre-warm Hopper PTX extension and install dense or PEFT LoRA Qwen3 fusions."""
    if warm_core_ptx_ext() is None:
        return {}
    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    if getattr(cfg, "model_type", None) != "qwen3":
        return {}
    backbone = getattr(base, "model", None)
    if backbone is None or not isinstance(getattr(backbone, "layers", None), nn.ModuleList):
        return {}

    mlps = sum(1 for layer in backbone.layers if hasattr(layer, "mlp") and _fuse_qwen3_mlp(layer.mlp))
    attns = sum(
        1 for layer in backbone.layers if hasattr(layer, "self_attn") and _fuse_qwen3_attention(layer.self_attn)
    )
    lora_mlps = sum(1 for layer in backbone.layers if hasattr(layer, "mlp") and _fuse_qwen3_lora_mlp(layer.mlp))
    lora_attns = sum(
        1 for layer in backbone.layers if hasattr(layer, "self_attn") and _fuse_qwen3_lora_attention(layer.self_attn)
    )
    lora_linears = sum(1 for mod in backbone.modules() if _fuse_qwen3_lora_linear(mod))
    layers = _fuse_qwen3_residual_norms(backbone)
    fast_backbone = int(_install_qwen3_backbone_fastpath(backbone))

    if is_global_main_process() and (mlps or attns or lora_mlps or lora_attns or layers):
        logger.info(
            f"✓ Qwen3 SM90A PTX fusions installed: {mlps} dense MLPs, {attns} dense attns, "
            f"{lora_mlps} LoRA MLPs, {lora_attns} LoRA attns, {lora_linears} LoRA linears, "
            f"{layers} fused Add+RMSNorm layers, fast_backbone={fast_backbone}"
        )
    return {
        "mlps": mlps,
        "attns": attns,
        "lora_mlps": lora_mlps,
        "lora_attns": lora_attns,
        "lora_linears": lora_linears,
        "layers": layers,
        "fast_backbone": fast_backbone,
    }
