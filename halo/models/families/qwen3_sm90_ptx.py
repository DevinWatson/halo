"""Hopper SM90A PTX fusions for dense and PEFT LoRA Qwen3 (packed MLP/QKV, BSHD FA3, Add+RMSNorm)."""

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
    try:
        fn = flash_kernel("flash_attention_3", varlen=False)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, det: bool) -> torch.Tensor:
        out = (
            fn(q, k, v, softmax_scale=scaling, causal=True, deterministic=det)
            if has_det
            else fn(q, k, v, softmax_scale=scaling, causal=True)
        )
        return out[0] if isinstance(out, tuple) else out

    return _call


@functools.lru_cache(maxsize=2)
def _get_fa3_varlen_fn():
    try:
        fn = flash_kernel("flash_attention_3", varlen=True)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(q, k, v, cu_q, cu_k, max_q: int, max_k: int, scaling: float, det: bool) -> torch.Tensor:
        kw = {"softmax_scale": scaling, "causal": True, **({"deterministic": det} if has_det else {})}
        out = fn(q, k, v, cu_q, cu_k, max_q, max_k, **kw)
        return out[0] if isinstance(out, tuple) else out

    return _call


def _extract_varlen_args(bsz: int, kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    if bsz != 1:
        return None
    cu_q, cu_k = (
        kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens_q")),
        kwargs.get("cu_seq_lens_k", kwargs.get("cu_seqlens_k")),
    )
    max_q, max_k = (
        kwargs.get("max_length_q", kwargs.get("max_seqlen_q")),
        kwargs.get("max_length_k", kwargs.get("max_seqlen_k")),
    )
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
    return (
        vargs is not None
        and vargs[0].numel() == 2
        and vargs[1].numel() == 2
        and vargs[2] == seq_len
        and vargs[3] == seq_len
    )


def _is_plain_linear_no_bias(mod: object) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and type(mod.weight) is nn.Parameter
        and type(mod.weight.data) is torch.Tensor
        and mod.weight.is_floating_point()
    )


def _is_peft_lora_linear(mod: object) -> bool:
    return isinstance(mod, nn.Module) and all(
        hasattr(mod, k) for k in ("base_layer", "lora_A", "lora_B", "scaling", "active_adapters")
    )


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return float(getattr(norm, "eps", 1e-6) if eps is None else eps)


def _extract_fast_lora_parts(mod: nn.Module, x_dtype: torch.dtype):
    if (
        getattr(mod, "disable_adapters", False)
        or getattr(mod, "merged", False)
        or getattr(mod, "lora_magnitude_vector", None)
    ):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    ad = active[0]
    use_dora = getattr(mod, "use_dora", None)
    if (
        (isinstance(use_dora, dict) and use_dora.get(ad, False))
        or ad not in mod.lora_A
        or ad not in mod.lora_B
        or ad not in mod.scaling
    ):
        return None
    dmap = getattr(mod, "lora_dropout", None)
    dmod = dmap[ad] if (dmap is not None and ad in dmap) else None
    if dmod is None or isinstance(dmod, nn.Identity):
        drop_p = 0.0
    elif isinstance(dmod, nn.Dropout):
        drop_p = float(dmod.p) if mod.training else 0.0
    else:
        return None
    if drop_p >= 1.0:
        return None
    base, la, lb = mod.base_layer, mod.lora_A[ad], mod.lora_B[ad]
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
    wb, wa, w_b = base.weight, la.weight, lb.weight
    if not (
        wb.is_cuda
        and wb.dtype == x_dtype
        and wa.dtype in (x_dtype, torch.float32)
        and w_b.dtype in (x_dtype, torch.float32)
        and type(wb.data) is torch.Tensor
        and type(wa.data) is torch.Tensor
        and type(w_b.data) is torch.Tensor
    ):
        return None
    return wb, wa, w_b, float(mod.scaling[ad]), drop_p


def _pack_frozen_base_weights(projs: tuple[nn.Module, ...]) -> torch.Tensor | None:
    weights: list[torch.Tensor] = []
    for p in projs:
        if not _is_peft_lora_linear(p):
            return None
        b = p.base_layer
        if not (
            type(b) is nn.Linear
            and b.bias is None
            and not b.weight.requires_grad
            and b.weight.is_cuda
            and b.weight.dtype in _HALF_DTYPES
            and type(b.weight.data) is torch.Tensor
        ):
            return None
        weights.append(b.weight)
    if len({(w.device, w.dtype, w.shape[1]) for w in weights}) != 1:
        return None
    with torch.no_grad():
        packed = torch.cat([w.data for w in weights], dim=0).contiguous()
        off = 0
        for p, w in zip(projs, weights, strict=True):
            p.base_layer.weight.data = packed[off : off + w.shape[0]]
            off += w.shape[0]
    return packed


def _lora_dx_da_bwd(
    dy_2d: torch.Tensor,
    w_base: torch.Tensor,
    dxa: torch.Tensor,
    w_a: torch.Tensor,
    x_2d: torch.Tensor,
    orig_shape: tuple[int, ...],
    need_dx: bool,
    need_da: bool,
    drop_p: float,
    d_seed: int,
    d_off: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    dx = d_wa = None
    if drop_p > 0.0:
        dx_2d = torch.mm(dy_2d, w_base) if need_dx else None
        dx_lora = torch.mm(dxa, w_a) if need_dx else None
        x_drop = torch.empty_like(x_2d) if need_da else None
        get_core_ptx_ext().ptx_philox_dropout_bwd_add_cuda(
            dx_2d, dx_lora, x_2d if need_da else None, x_drop, drop_p, d_seed, d_off
        )
        if need_da and x_drop is not None:
            d_wa = torch.mm(dxa.t(), x_drop)
            del x_drop
        if dx_2d is not None:
            dx = dx_2d.view(orig_shape)
    else:
        if need_da:
            d_wa = torch.mm(dxa.t(), x_2d)
        if need_dx:
            dx_2d = torch.mm(dy_2d, w_base)
            dx_2d.addmm_(dxa, w_a, beta=1.0, alpha=1.0)
            dx = dx_2d.view(orig_shape)
    return dx, d_wa


def _scaled_dwb(dy: torch.Tensor, xa: torch.Tensor, scale: float, target_dt: torch.dtype) -> torch.Tensor:
    g = torch.mm(dy.t(), xa)
    if scale != 1.0:
        g.mul_(scale)
    return g if g.dtype == target_dt else g.to(target_dt)


def _scaled_dxa(dy: torch.Tensor, w_b: torch.Tensor, scale: float) -> torch.Tensor:
    g = torch.mm(dy, w_b)
    if scale != 1.0:
        g.mul_(scale)
    return g


class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_base, w_a, w_b, scale: float, drop_p: float):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        wa, wb = (
            (w_a if w_a.dtype == x_2d.dtype else w_a.to(x_2d.dtype)),
            (w_b if w_b.dtype == x_2d.dtype else w_b.to(x_2d.dtype)),
        )
        y = torch.mm(x_2d, w_base.t())
        if drop_p > 0.0:
            x_drop, d_seed, d_off = get_core_ptx_ext().ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa = torch.mm(x_drop, wa.t())
            del x_drop
        else:
            d_seed, d_off, xa = 0, 0, torch.mm(x_2d, wa.t())
        y.addmm_(xa, wb.t(), beta=1.0, alpha=scale)
        ctx.save_for_backward(x_2d, xa, w_base, wa, wb)
        ctx.meta = (orig_shape, scale, drop_p, d_seed, d_off, w_a.dtype, w_b.dtype)
        return y.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, dy):
        x_2d, xa, w_base, wa, wb = ctx.saved_tensors
        orig_shape, scale, drop_p, d_seed, d_off, dt_a, dt_b = ctx.meta
        dy_2d = dy.reshape(-1, w_base.shape[0]).contiguous().to(x_2d.dtype)
        need_dx, need_da, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        d_wb = _scaled_dwb(dy_2d, xa, scale, dt_b) if need_db else None
        dx = d_wa = None
        if need_dx or need_da:
            dx, d_wa_raw = _lora_dx_da_bwd(
                dy_2d,
                w_base,
                _scaled_dxa(dy_2d, wb, scale),
                wa,
                x_2d,
                orig_shape,
                need_dx,
                need_da,
                drop_p,
                d_seed,
                d_off,
            )
            d_wa = (d_wa_raw if d_wa_raw.dtype == dt_a else d_wa_raw.to(dt_a)) if d_wa_raw is not None else None
        return dx, None, d_wa, d_wb, None, None


class _FusedGateUpSwiGLUFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gu, w_a_g, w_b_g, w_a_u, w_b_u, scale_g: float, scale_u: float, drop_p: float):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        inter = w_gu.shape[0] // 2
        wag, wbg, wau, wbu = (t if t.dtype == x_2d.dtype else t.to(x_2d.dtype) for t in (w_a_g, w_b_g, w_a_u, w_b_u))
        r_g, ext = wag.shape[0], get_core_ptx_ext()
        gu, a_gu = torch.mm(x_2d, w_gu.t()), torch.cat((wag, wau), dim=0)
        if drop_p > 0.0:
            x_drop, d_seed, d_off = ext.ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa_gu = torch.mm(x_drop, a_gu.t())
            del x_drop
        else:
            d_seed, d_off, xa_gu = 0, 0, torch.mm(x_2d, a_gu.t())
        gu[:, :inter].addmm_(xa_gu[:, :r_g], wbg.t(), beta=1.0, alpha=scale_g)
        gu[:, inter:].addmm_(xa_gu[:, r_g:], wbu.t(), beta=1.0, alpha=scale_u)
        h = ext.packed_swiglu_fwd_cuda(gu)
        ctx.save_for_backward(x_2d, gu, xa_gu, w_gu, a_gu, wbg, wbu)
        ctx.meta = (
            orig_shape,
            inter,
            r_g,
            scale_g,
            scale_u,
            drop_p,
            d_seed,
            d_off,
            w_a_g.dtype,
            w_b_g.dtype,
            w_a_u.dtype,
            w_b_u.dtype,
        )
        return h.view(*orig_shape[:-1], inter)

    @staticmethod
    def backward(ctx, dh):
        x_2d, gu, xa_gu, w_gu, a_gu, wbg, wbu = ctx.saved_tensors
        orig_shape, inter, r_g, sg, su, drop_p, d_seed, d_off, dt_ag, dt_bg, dt_au, dt_bu = ctx.meta
        dh_2d = dh.reshape(-1, inter).contiguous().to(gu.dtype)
        dgu, _ = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dh_2d, gu, False)
        dg, du = dgu[:, :inter], dgu[:, inter:]
        need_dx, need_dag, need_dbg, need_dau, need_dbu = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4],
            ctx.needs_input_grad[5],
        )
        d_wb_g = _scaled_dwb(dg, xa_gu[:, :r_g], sg, dt_bg) if need_dbg else None
        d_wb_u = _scaled_dwb(du, xa_gu[:, r_g:], su, dt_bu) if need_dbu else None
        dx = d_wa_g = d_wa_u = None
        if need_dx or need_dag or need_dau:
            dxa_gu = torch.cat((_scaled_dxa(dg, wbg, sg), _scaled_dxa(du, wbu, su)), dim=1)
            dx, d_a_gu = _lora_dx_da_bwd(
                dgu, w_gu, dxa_gu, a_gu, x_2d, orig_shape, need_dx, need_dag or need_dau, drop_p, d_seed, d_off
            )
            if d_a_gu is not None:
                d_wa_g = d_a_gu[:r_g].contiguous().to(dt_ag) if need_dag else None
                d_wa_u = d_a_gu[r_g:].contiguous().to(dt_au) if need_dau else None
        return dx, None, d_wa_g, d_wb_g, d_wa_u, d_wb_u, None, None, None


class _FusedQKVFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        w_qkv,
        waq,
        wbq,
        wak,
        wbk,
        wav,
        wbv,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        sq: float,
        sk: float,
        sv: float,
        drop_p: float,
    ):
        bsz, seq_len, hidden = x.shape
        x_2d = x.reshape(-1, hidden).contiguous()
        aq, bq, ak, bk, av, bv = (
            t if t.dtype == x_2d.dtype else t.to(x_2d.dtype) for t in (waq, wbq, wak, wbk, wav, wbv)
        )
        r_q, r_k, qk_dim = aq.shape[0], ak.shape[0], q_dim + k_dim
        qkv, a_qkv = torch.mm(x_2d, w_qkv.t()), torch.cat((aq, ak, av), dim=0)
        if drop_p > 0.0:
            x_drop, d_seed, d_off = get_core_ptx_ext().ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa = torch.mm(x_drop, a_qkv.t())
            del x_drop
        else:
            d_seed, d_off, xa = 0, 0, torch.mm(x_2d, a_qkv.t())
        qkv[:, :q_dim].addmm_(xa[:, :r_q], bq.t(), beta=1.0, alpha=sq)
        qkv[:, q_dim:qk_dim].addmm_(xa[:, r_q : r_q + r_k], bk.t(), beta=1.0, alpha=sk)
        qkv[:, qk_dim:].addmm_(xa[:, r_q + r_k :], bv.t(), beta=1.0, alpha=sv)
        ctx.save_for_backward(x_2d, xa, w_qkv, a_qkv, bq, bk, bv)
        ctx.meta = (
            (bsz, seq_len, hidden),
            q_dim,
            k_dim,
            v_dim,
            r_q,
            r_k,
            sq,
            sk,
            sv,
            drop_p,
            d_seed,
            d_off,
            waq.dtype,
            wbq.dtype,
            wak.dtype,
            wbk.dtype,
            wav.dtype,
            wbv.dtype,
        )
        return qkv.view(bsz, seq_len, qk_dim + v_dim)

    @staticmethod
    def backward(ctx, dqkv_3d):
        x_2d, xa, w_qkv, a_qkv, bq, bk, bv = ctx.saved_tensors
        (
            orig_shape,
            q_dim,
            k_dim,
            v_dim,
            r_q,
            r_k,
            sq,
            sk,
            sv,
            drop_p,
            d_seed,
            d_off,
            d_aq,
            d_bq,
            d_ak,
            d_bk,
            d_av,
            d_bv,
        ) = ctx.meta
        qk_dim = q_dim + k_dim
        dqkv = dqkv_3d.reshape(-1, qk_dim + v_dim).contiguous().to(x_2d.dtype)
        dq, dk, dv = dqkv[:, :q_dim], dqkv[:, q_dim:qk_dim], dqkv[:, qk_dim:]
        need_dx = ctx.needs_input_grad[0]
        nag, nbg, nak, nbk, nav, nbv = ctx.needs_input_grad[2:8]
        d_wbq = _scaled_dwb(dq, xa[:, :r_q], sq, d_bq) if nbg else None
        d_wbk = _scaled_dwb(dk, xa[:, r_q : r_q + r_k], sk, d_bk) if nbk else None
        d_wbv = _scaled_dwb(dv, xa[:, r_q + r_k :], sv, d_bv) if nbv else None
        dx = d_waq = d_wak = d_wav = None
        if need_dx or nag or nak or nav:
            dxa = torch.cat((_scaled_dxa(dq, bq, sq), _scaled_dxa(dk, bk, sk), _scaled_dxa(dv, bv, sv)), dim=1)
            dx, d_a = _lora_dx_da_bwd(
                dqkv, w_qkv, dxa, a_qkv, x_2d, orig_shape, need_dx, nag or nak or nav, drop_p, d_seed, d_off
            )
            if d_a is not None:
                d_waq = d_a[:r_q].contiguous().to(d_aq) if nag else None
                d_wak = d_a[r_q : r_q + r_k].contiguous().to(d_ak) if nak else None
                d_wav = d_a[r_q + r_k :].contiguous().to(d_av) if nav else None
        return dx, None, d_waq, d_wbq, d_wak, d_wbk, d_wav, d_wbv, None, None, None, None, None, None, None


def _run_qkv_attn_tail(
    attn: nn.Module,
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    bsz: int,
    seq_len: int,
    attention_mask,
    past_key_values,
    cache,
    cache_position,
    kwargs: dict,
):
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
    can_fa3 = (
        attention_mask is None
        and past_key_values is None
        and cache is None
        and not kwargs.get("output_attentions", False)
        and TREE_ATTENTION_KEY not in kwargs
        and getattr(attn.config, "_attn_implementation", None) == "flash_attention_3"
    )
    if can_fa3:
        single_doc = _is_single_doc_varlen(bsz, seq_len, kwargs)
        if (
            ("cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs) or single_doc
        ) and attn._halo_fa3_fn is not None:
            return attn._halo_fa3_fn(q, k, v, attn.scaling, attn._halo_fa_det).reshape(bsz, seq_len, -1), None
        vargs = _extract_varlen_args(bsz, kwargs)
        if vargs is not None and attn._halo_fa3_varlen_fn is not None:
            cu_q, cu_k, max_q, max_k = vargs
            out = attn._halo_fa3_varlen_fn(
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
            return out.reshape(bsz, seq_len, -1), None
    q_b, k_b, v_b = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    active_cache = cache if cache is not None else past_key_values
    if active_cache is not None:
        k_b, v_b = active_cache.update(
            k_b, v_b, attn.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
        )
    iface = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface(
        getattr(attn.config, "_attn_implementation", "eager"), modeling_qwen3.eager_attention_forward
    )
    out, w = iface(
        attn,
        q_b,
        k_b,
        v_b,
        attention_mask,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        scaling=attn.scaling,
        sliding_window=getattr(attn, "sliding_window", None),
        **kwargs,
    )
    return out.reshape(bsz, seq_len, -1), w


def _fused_mlp_state_dict_hook(module, state_dict, prefix, local_metadata):
    del module, local_metadata
    key = f"{prefix}gate_up_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        half = w.shape[0] // 2
        state_dict[f"{prefix}gate_proj.weight"], state_dict[f"{prefix}up_proj.weight"] = (
            w[:half].contiguous(),
            w[half:].contiguous(),
        )


def _fused_mlp_load_pre_hook(state_dict, prefix, *_args):
    gk, uk = f"{prefix}gate_proj.weight", f"{prefix}up_proj.weight"
    if gk in state_dict and uk in state_dict:
        state_dict[f"{prefix}gate_up_weight"] = torch.cat((state_dict.pop(gk), state_dict.pop(uk)), dim=0).contiguous()


def _fused_attn_state_dict_hook(module, state_dict, prefix, local_metadata):
    del local_metadata
    key = f"{prefix}qkv_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        qd, kvd = module._halo_num_q_heads * module._halo_head_dim, module._halo_num_kv_heads * module._halo_head_dim
        state_dict[f"{prefix}q_proj.weight"] = w[:qd].contiguous()
        state_dict[f"{prefix}k_proj.weight"] = w[qd : qd + kvd].contiguous()
        state_dict[f"{prefix}v_proj.weight"] = w[qd + kvd :].contiguous()


def _fused_attn_load_pre_hook(state_dict, prefix, *_args):
    qk, kk, vk = f"{prefix}q_proj.weight", f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"
    if qk in state_dict and kk in state_dict and vk in state_dict:
        state_dict[f"{prefix}qkv_weight"] = torch.cat(
            (state_dict.pop(qk), state_dict.pop(kk), state_dict.pop(vk)), dim=0
        ).contiguous()


def _bind_instance_forward(module: nn.Module, fn) -> None:
    module.forward = MethodType(fn, module)


def _fuse_qwen3_mlp(mlp: nn.Module) -> bool:
    if getattr(mlp, _FUSED_MARKER, False):
        return False
    gp, up, dp = getattr(mlp, "gate_proj", None), getattr(mlp, "up_proj", None), getattr(mlp, "down_proj", None)
    if not (
        _is_plain_linear_no_bias(gp)
        and _is_plain_linear_no_bias(up)
        and _is_plain_linear_no_bias(dp)
        and is_silu_activation(getattr(mlp, "act_fn", None))
    ):
        return False
    if (
        gp.weight.shape != up.weight.shape
        or not (gp.weight.dtype == up.weight.dtype == dp.weight.dtype)
        or gp.weight.requires_grad != up.weight.requires_grad
    ):
        return False
    mlp.gate_up_weight = nn.Parameter(
        torch.cat((gp.weight.data, up.weight.data), dim=0).contiguous(), requires_grad=gp.weight.requires_grad
    )
    del mlp.gate_proj, mlp.up_proj
    mlp._register_state_dict_hook(_fused_mlp_state_dict_hook)
    mlp._register_load_state_dict_pre_hook(_fused_mlp_load_pre_hook)
    _bind_instance_forward(
        mlp, lambda self, x: ptx_fused_packed_swiglu_mlp(x, self.gate_up_weight, self.down_proj.weight)
    )
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    qp, kp, vp, op = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(attn, "o_proj", None),
    )
    qn, kn = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    if not (
        all(_is_plain_linear_no_bias(p) for p in (qp, kp, vp, op))
        and isinstance(qn, nn.Module)
        and isinstance(kn, nn.Module)
        and isinstance(getattr(qn, "weight", None), nn.Parameter)
        and isinstance(getattr(kn, "weight", None), nn.Parameter)
    ):
        return False
    if (
        getattr(attn, "sliding_window", None) is not None
        or float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        return False
    qw, kw, vw = qp.weight, kp.weight, vp.weight
    head_dim = int(getattr(attn, "head_dim", 0) or 0)
    if not (
        qw.dtype == kw.dtype == vw.dtype
        and qw.shape[1] == kw.shape[1] == vw.shape[1]
        and qw.requires_grad == kw.requires_grad == vw.requires_grad
        and head_dim > 0
        and (qw.shape[0] % head_dim) == 0
        and (kw.shape[0] % head_dim) == 0
        and kw.shape[0] == vw.shape[0]
        and _norm_eps(qn) == _norm_eps(kn)
    ):
        return False
    attn.qkv_weight = nn.Parameter(
        torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous(), requires_grad=qw.requires_grad
    )
    attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim = (
        qw.shape[0] // head_dim,
        kw.shape[0] // head_dim,
        head_dim,
    )
    attn._halo_qk_eps, attn._halo_fa3_fn, attn._halo_fa3_varlen_fn, attn._halo_fa_det = (
        _norm_eps(qn),
        _get_fa3_bshd_fn(),
        _get_fa3_varlen_fn(),
        flash_attention_deterministic(),
    )
    del attn.q_proj, attn.k_proj, attn.v_proj
    attn._register_state_dict_hook(_fused_attn_state_dict_hook)
    attn._register_load_state_dict_pre_hook(_fused_attn_load_pre_hook)

    def _fwd(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        cache=None,
        cache_position=None,
        **kwargs,
    ):
        bsz, seq_len, _ = hidden_states.shape
        out, w = _run_qkv_attn_tail(
            self,
            F.linear(hidden_states, self.qkv_weight),
            position_embeddings[0],
            position_embeddings[1],
            bsz,
            seq_len,
            attention_mask,
            past_key_values,
            cache,
            cache_position,
            kwargs,
        )
        return F.linear(out, self.o_proj.weight), w

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_linear(mod: nn.Module) -> bool:
    if not _is_peft_lora_linear(mod) or getattr(mod, _FUSED_MARKER, False):
        return False
    orig = mod.forward

    def _fwd(self, x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs and x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES:
            parts = _extract_fast_lora_parts(self, x.dtype)
            if parts is not None:
                return _FusedFrozenBaseLoRALinearFn.apply(x, *parts)
        return orig(x, *args, **kwargs)

    _bind_instance_forward(mod, _fwd)
    setattr(mod, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_mlp(mlp: nn.Module) -> bool:
    if getattr(mlp, _FUSED_MARKER, False):
        return False
    gp, up, dp = getattr(mlp, "gate_proj", None), getattr(mlp, "up_proj", None), getattr(mlp, "down_proj", None)
    if not (
        _is_peft_lora_linear(gp)
        and _is_peft_lora_linear(up)
        and dp is not None
        and is_silu_activation(getattr(mlp, "act_fn", None))
        and gp.base_layer.out_features == up.base_layer.out_features
    ):
        return False
    packed = _pack_frozen_base_weights((gp, up))
    if packed is None:
        return False
    _fuse_qwen3_lora_linear(dp)
    mlp._halo_packed_w_gu = packed
    orig = mlp.forward

    def _fwd(self, x: torch.Tensor):
        w_gu = getattr(self, "_halo_packed_w_gu", None)
        if (
            w_gu is not None
            and x.is_cuda
            and x.numel() > 0
            and x.dtype == w_gu.dtype
            and get_core_ptx_ext() is not None
        ):
            gp_p, up_p = (
                _extract_fast_lora_parts(self.gate_proj, x.dtype),
                _extract_fast_lora_parts(self.up_proj, x.dtype),
            )
            if gp_p is not None and up_p is not None and gp_p[4] == up_p[4]:
                return self.down_proj(
                    _FusedGateUpSwiGLUFrozenBaseLoRAFn.apply(
                        x, w_gu, gp_p[1], gp_p[2], up_p[1], up_p[2], gp_p[3], up_p[3], gp_p[4]
                    )
                )
        return orig(x)

    _bind_instance_forward(mlp, _fwd)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_lora_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    qp, kp, vp, op = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(attn, "o_proj", None),
    )
    qn, kn = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    if not (
        _is_peft_lora_linear(qp)
        and _is_peft_lora_linear(kp)
        and _is_peft_lora_linear(vp)
        and op is not None
        and isinstance(qn, nn.Module)
        and isinstance(kn, nn.Module)
        and isinstance(getattr(qn, "weight", None), nn.Parameter)
        and isinstance(getattr(kn, "weight", None), nn.Parameter)
    ):
        return False
    if (
        getattr(attn, "sliding_window", None) is not None
        or float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        return False
    hd, qd, kd, vd = (
        int(getattr(attn, "head_dim", 0) or 0),
        qp.base_layer.out_features,
        kp.base_layer.out_features,
        vp.base_layer.out_features,
    )
    if hd <= 0 or (qd % hd) != 0 or (kd % hd) != 0 or kd != vd or _norm_eps(qn) != _norm_eps(kn):
        return False
    packed = _pack_frozen_base_weights((qp, kp, vp))
    if packed is None:
        return False
    _fuse_qwen3_lora_linear(op)
    attn._halo_packed_w_qkv, attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim = (
        packed,
        qd // hd,
        kd // hd,
        hd,
    )
    attn._halo_qk_eps, attn._halo_fa3_fn, attn._halo_fa3_varlen_fn, attn._halo_fa_det = (
        _norm_eps(qn),
        _get_fa3_bshd_fn(),
        _get_fa3_varlen_fn(),
        flash_attention_deterministic(),
    )
    orig = attn.forward

    def _fwd(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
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
            q_p, k_p, v_p = (
                _extract_fast_lora_parts(self.q_proj, hidden_states.dtype),
                _extract_fast_lora_parts(self.k_proj, hidden_states.dtype),
                _extract_fast_lora_parts(self.v_proj, hidden_states.dtype),
            )
            if q_p is not None and k_p is not None and v_p is not None and q_p[4] == k_p[4] == v_p[4]:
                bsz, seq_len, _ = hidden_states.shape
                qkv = _FusedQKVFrozenBaseLoRAFn.apply(
                    hidden_states,
                    w_qkv,
                    q_p[1],
                    q_p[2],
                    k_p[1],
                    k_p[2],
                    v_p[1],
                    v_p[2],
                    qd,
                    kd,
                    vd,
                    q_p[3],
                    k_p[3],
                    v_p[3],
                    q_p[4],
                )
                out, w = _run_qkv_attn_tail(
                    self,
                    qkv,
                    position_embeddings[0],
                    position_embeddings[1],
                    bsz,
                    seq_len,
                    attention_mask,
                    past_key_values,
                    cache,
                    cache_position,
                    kwargs,
                )
                return self.o_proj(out), w
        return orig(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache=cache,
            cache_position=cache_position,
            **kwargs,
        )

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_residual_norms(backbone: nn.Module) -> int:
    layers, final_norm = getattr(backbone, "layers", None), getattr(backbone, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or not layers
        or not isinstance(final_norm, nn.Module)
        or not isinstance(getattr(final_norm, "weight", None), nn.Parameter)
    ):
        return 0
    for layer in layers:
        if getattr(layer, _FUSED_MARKER, False) or not all(
            hasattr(layer, k) for k in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp")
        ):
            return 0
        if not (
            isinstance(getattr(layer.input_layernorm, "weight", None), nn.Parameter)
            and isinstance(getattr(layer.post_attention_layernorm, "weight", None), nn.Parameter)
        ):
            return 0
    residual_box: list[torch.Tensor | None] = [None]

    def _make_layer_fwd(is_first: bool):
        def _fwd(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            gc_on = getattr(backbone, "gradient_checkpointing", False) or getattr(
                self, "gradient_checkpointing", False
            )
            prev = None if (is_first or gc_on) else residual_box[0]
            residual_box[0] = None
            if prev is not None:
                normed, residual = ptx_fused_add_rmsnorm(
                    hidden_states, prev, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False
                )
            else:
                residual, normed = (
                    hidden_states,
                    ptx_rmsnorm(hidden_states, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False),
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
            if not kwargs.get("output_hidden_states", False) and not gc_on:
                residual_box[0] = residual
                return mlp_out
            return residual + mlp_out

        return _fwd

    def _final_fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
        prev = residual_box[0]
        residual_box[0] = None
        if prev is not None and not getattr(backbone, "gradient_checkpointing", False):
            return ptx_fused_add_rmsnorm(hidden_states, prev, self.weight, self._halo_final_eps, mul_in_fp32=False)[0]
        return ptx_rmsnorm(hidden_states, self.weight, self._halo_final_eps, mul_in_fp32=False)

    for idx, layer in enumerate(layers):
        layer._halo_in_eps, layer._halo_post_eps = (
            _norm_eps(layer.input_layernorm),
            _norm_eps(layer.post_attention_layernorm),
        )
        _bind_instance_forward(layer, _make_layer_fwd(idx == 0))
        setattr(layer, _FUSED_MARKER, True)
    final_norm._halo_final_eps = _norm_eps(final_norm)
    _bind_instance_forward(final_norm, _final_fwd)
    setattr(final_norm, _FUSED_MARKER, True)
    return len(layers)


def _has_hooks(mod: nn.Module) -> bool:
    return any(
        getattr(mod, k, None)
        for k in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_full_backward_hooks",
        )
    )


def _install_qwen3_backbone_fastpath(backbone: nn.Module) -> bool:
    if getattr(backbone, _FUSED_MARKER, False):
        return False
    layers, final_norm = getattr(backbone, "layers", None), getattr(backbone, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or not layers
        or final_norm is None
        or getattr(backbone, "embed_tokens", None) is None
        or getattr(backbone, "rotary_emb", None) is None
    ):
        return False
    if not all(
        getattr(ly, _FUSED_MARKER, False)
        and hasattr(ly.mlp, "gate_up_weight")
        and hasattr(ly.self_attn, "qkv_weight")
        and getattr(ly.self_attn, "_halo_fa3_fn", None) is not None
        for ly in layers
    ):
        return False
    orig_fwd = backbone.forward
    pos_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        eff_cache = bool(use_cache) if use_cache is not None else bool(getattr(self.config, "use_cache", False))
        can = (
            input_ids is not None
            and inputs_embeds is None
            and past_key_values is None
            and kwargs.get("cache") is None
            and not eff_cache
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_hidden_states", False)
            and TREE_ATTENTION_KEY not in kwargs
            and not getattr(self, "gradient_checkpointing", False)
            and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
            and input_ids.is_cuda
            and not (
                _has_hooks(final_norm)
                or any(_has_hooks(ly) or _has_hooks(ly.self_attn) or _has_hooks(ly.mlp) for ly in layers)
            )
        )
        vargs_fast, use_fast = None, False
        if can:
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
                    use_fast, vargs_fast = True, vargs
                elif (
                    "cu_seq_lens_q" not in kwargs
                    and "cu_seqlens_q" not in kwargs
                    and position_ids is None
                    and (
                        attention_mask is None
                        or (
                            isinstance(attention_mask, torch.Tensor)
                            and attention_mask.ndim == 2
                            and attention_mask.shape == (bsz, seq_len)
                            and bool(attention_mask.all().item())
                        )
                    )
                ):
                    use_fast = True
        if not use_fast:
            return orig_fwd(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        h = self.embed_tokens(input_ids)
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if position_ids is None:
            pk = (seq_len, int(h.device.index or 0))
            pos_ids = pos_cache.setdefault(pk, torch.arange(seq_len, device=h.device, dtype=torch.long).unsqueeze(0))
        else:
            pos_ids = position_ids
        cos, sin = self.rotary_emb(h, pos_ids)
        residual, normed, mlp_out = (
            h,
            ptx_rmsnorm(h, layers[0].input_layernorm.weight, layers[0]._halo_in_eps, mul_in_fp32=False),
            h,
        )
        for idx, ly in enumerate(layers):
            if idx > 0:
                normed, residual = ptx_fused_add_rmsnorm(
                    mlp_out, residual, ly.input_layernorm.weight, ly._halo_in_eps, mul_in_fp32=False
                )
            attn = ly.self_attn
            q, k, v = ptx_qkv_qknorm_rope_bshd(
                F.linear(normed, attn.qkv_weight),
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
            if vargs_fast is not None:
                a_out = attn._halo_fa3_varlen_fn(
                    q.view(seq_len, attn._halo_num_q_heads, attn._halo_head_dim),
                    k.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
                    v.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
                    *vargs_fast,
                    attn.scaling,
                    attn._halo_fa_det,
                )
            else:
                a_out = attn._halo_fa3_fn(q, k, v, attn.scaling, attn._halo_fa_det)
            mlp_in, residual = ptx_fused_add_rmsnorm(
                F.linear(a_out.reshape(bsz, seq_len, -1), attn.o_proj.weight),
                residual,
                ly.post_attention_layernorm.weight,
                ly._halo_post_eps,
                mul_in_fp32=False,
            )
            mlp_out = ptx_fused_packed_swiglu_mlp(mlp_in, ly.mlp.gate_up_weight, ly.mlp.down_proj.weight)
        return BaseModelOutputWithPast(
            last_hidden_state=ptx_fused_add_rmsnorm(
                mlp_out, residual, final_norm.weight, final_norm._halo_final_eps, mul_in_fp32=False
            )[0]
        )

    backbone.forward = MethodType(_fwd, backbone)
    setattr(backbone, _FUSED_MARKER, True)
    return True


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Pre-warm Hopper PTX extension and install dense or PEFT LoRA Qwen3 fusions."""
    if warm_core_ptx_ext() is None:
        return {}
    base = base_transformers_model(model)
    if getattr(getattr(base, "config", None), "model_type", None) != "qwen3":
        return {}
    backbone = getattr(base, "model", None)
    if backbone is None or not isinstance(getattr(backbone, "layers", None), nn.ModuleList):
        return {}
    mlps = sum(1 for ly in backbone.layers if hasattr(ly, "mlp") and _fuse_qwen3_mlp(ly.mlp))
    attns = sum(1 for ly in backbone.layers if hasattr(ly, "self_attn") and _fuse_qwen3_attention(ly.self_attn))
    lora_mlps = sum(1 for ly in backbone.layers if hasattr(ly, "mlp") and _fuse_qwen3_lora_mlp(ly.mlp))
    lora_attns = sum(
        1 for ly in backbone.layers if hasattr(ly, "self_attn") and _fuse_qwen3_lora_attention(ly.self_attn)
    )
    lora_linears = sum(1 for m in backbone.modules() if _fuse_qwen3_lora_linear(m))
    layers = _fuse_qwen3_residual_norms(backbone)
    fast_bb = int(_install_qwen3_backbone_fastpath(backbone))
    if is_global_main_process() and (mlps or attns or lora_mlps or lora_attns or layers):
        logger.info(
            f"✓ Qwen3 SM90A PTX fusions installed: {mlps} dense MLPs, {attns} dense attns, "
            f"{lora_mlps} LoRA MLPs, {lora_attns} LoRA attns, {lora_linears} LoRA linears, "
            f"{layers} Add+RMSNorm layers, fast_backbone={fast_bb}"
        )
    return {
        "mlps": mlps,
        "attns": attns,
        "lora_mlps": lora_mlps,
        "lora_attns": lora_attns,
        "lora_linears": lora_linears,
        "layers": layers,
        "fast_backbone": fast_bb,
    }
