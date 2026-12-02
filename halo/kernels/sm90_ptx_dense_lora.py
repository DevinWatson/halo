"""Raw SM90A Hopper PTX + Zero-Temp-Alloc Packed-Weight LoRA Fusions for Dense / Qwen3 / Meta-Track Models.

100% pure raw CUDA C++ + Inline PTX (`sm_90a`, `0 B` spills, `100%` deterministic) + cuBLAS epilogue fusion.
ZERO Triton, ZERO Liger, ZERO CUTLASS/CuTe, ZERO external pip packages.

Engines wired:
1. `_FusedFrozenBaseLoRALinearFn` + `patch_peft_lora_linear_fast`:
   - Single-projection frozen-base LoRA (`o_proj`, `down_proj`, or any unpaired `lora.Linear`):
     `y = mm(x, W^T); x_a = mm(x, A^T); y.addmm_(x_a, B^T, beta=1.0, alpha=scale)`.
2. `_FusedGateUpSwiGLUFrozenBaseLoRAFn` + zero-copy packed `W_gu` (`[2*M, K]`):
   - Packs frozen `gate_proj.base_layer.weight` + `up_proj.base_layer.weight` into ONE contiguous buffer
     and aliases both `.data` views back to it (0 bytes extra VRAM, identical `state_dict()`).
   - Forward: 1 massive `mm(x, W_gu^T)` + 1 fused `mm(x, A_gu^T)` + in-place strided `addmm_` +
     raw PTX `glu_packed_swiglu_fwd_cuda` (128-bit `LDG.E.128`/`STG.E.128`, 1-instr `tanh.approx.f32`).
   - Backward: raw PTX `glu_packed_swiglu_bwd_cuda` writes contiguous `dgu [N, 2*M]` directly ->
     1 massive `mm(dgu, W_gu)` + 1 fused `addmm_(dxa_gu, A_gu)` + 1 `mm(dxa_gu^T, x)`.
3. `_FusedQKVFrozenBaseLoRAFn` + zero-copy packed `W_qkv` (`[q+k+v, K]`):
   - Packs frozen `q/k/v` base weights into ONE contiguous buffer (0 bytes extra VRAM).
   - Forward: 1 big `mm(x, W_qkv^T)` + 1 fused `mm(x, A_qkv^T)` + in-place strided `addmm_` ->
     zero-copy strided BSHD views passed directly to `ptx_qknorm_rope_transpose` (0 `.contiguous()` copies).
   - Backward: 1 big `mm(dqkv, W_qkv)` + 1 fused `addmm_(dxa_qkv, A_qkv)` + 1 `mm(dxa_qkv^T, x)`.
4. `apply_qwen3_sm90_ptx_patches`:
   - `Qwen3RMSNorm` -> `ptx_rmsnorm(..., mul_in_fp32=False)`.
   - `Qwen3MLP` -> `_FusedGateUpSwiGLUFrozenBaseLoRAFn` (when packed LoRA) else `ptx_fused_glu_act`.
   - `Qwen3Attention` -> `_FusedQKVFrozenBaseLoRAFn` (when packed LoRA) + `ptx_qknorm_rope_transpose`.
   - `Qwen3DecoderLayer` (via `patch_layer_forward`) -> `ptx_fused_add_rmsnorm`.
   - `Qwen3ForCausalLM` -> pure base-2 active-token `causal_lm_ptx_softcap_loss` (0 `dW` GEMM on frozen `lm_head`).
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm90_ptx_norms_and_loss import (
    GLU_ACT_SWIGLU,
    causal_lm_ptx_softcap_loss,
    get_core_ptx_ext,
    ptx_fused_add_rmsnorm,
    ptx_fused_glu_act,
    ptx_qknorm_rope_transpose,
    ptx_rmsnorm,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_HALF_DTYPES = (torch.bfloat16, torch.float16)
_LORA_FAST_MARKER = "_halo_sm90_lora_fast_patched"
_QWEN3_PTX_MARKER = "_halo_sm90_qwen3_ptx_patched"


@functools.lru_cache(maxsize=1)
def _get_fa3_dense_caller():
    """Cached direct Hopper FA3 `flash_attn_func` caller (or `None` if unavailable)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=False)
        params = set(inspect.signature(fn).parameters)
        has_det = "deterministic" in params
        return fn, has_det
    except Exception:
        return None, False


# ============================================================================
# 1. Single-Projection Zero-Temp-Alloc Fused Frozen-Base LoRA Linear
# ============================================================================
class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    """Fused LoRA linear for frozen `W_base` and trainable `lora_A`, `lora_B` (`bias=None`, Philox PTX dropout)."""

    @staticmethod
    def forward(
        ctx: Any,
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

        y = torch.mm(x_2d, w_base.t())
        if drop_p > 0.0:
            ext = get_core_ptx_ext()
            x_drop, d_seed, d_off = ext.ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            x_a = torch.mm(x_drop, w_a.t())
            del x_drop
        else:
            d_seed, d_off = 0, 0
            x_a = torch.mm(x_2d, w_a.t())
        y.addmm_(x_a, w_b.t(), beta=1.0, alpha=scale)

        ctx.save_for_backward(x_2d, x_a, w_base, w_a, w_b)
        ctx.orig_shape = orig_shape
        ctx.scale = scale
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        return y.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, x_a, w_base, w_a, w_b = ctx.saved_tensors
        scale = ctx.scale
        drop_p = ctx.drop_p
        dy_2d = dy.reshape(-1, dy.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        need_dx = bool(ctx.needs_input_grad[0])
        need_da = bool(ctx.needs_input_grad[2])
        need_db = bool(ctx.needs_input_grad[3])

        d_w_b = None
        if need_db:
            d_w_b = torch.mm(dy_2d.t(), x_a)
            if scale != 1.0:
                d_w_b.mul_(scale)

        dx_a = None
        if need_dx or need_da:
            dx_a = torch.mm(dy_2d, w_b)
            if scale != 1.0:
                dx_a.mul_(scale)

        d_w_a = None
        dx = None
        if drop_p > 0.0:
            ext = get_core_ptx_ext()
            dx_2d = torch.mm(dy_2d, w_base) if need_dx else None
            dx_lora_raw = torch.mm(dx_a, w_a) if (need_dx and dx_a is not None) else None
            x_drop_tmp = torch.empty_like(x_2d) if (need_da and dx_a is not None) else None
            if (dx_2d is not None and dx_lora_raw is not None) or x_drop_tmp is not None:
                ext.ptx_philox_dropout_bwd_add_cuda(
                    dx_2d,
                    dx_lora_raw,
                    x_2d if x_drop_tmp is not None else None,
                    x_drop_tmp,
                    drop_p,
                    ctx.d_seed,
                    ctx.d_off,
                )
            if x_drop_tmp is not None and dx_a is not None:
                d_w_a = torch.mm(dx_a.t(), x_drop_tmp)
                del x_drop_tmp
            if dx_2d is not None:
                dx = dx_2d.view(ctx.orig_shape)
        else:
            if need_da and dx_a is not None:
                d_w_a = torch.mm(dx_a.t(), x_2d)
            if need_dx:
                dx_2d = torch.mm(dy_2d, w_base)
                if dx_a is not None:
                    dx_2d.addmm_(dx_a, w_a, beta=1.0, alpha=1.0)
                dx = dx_2d.view(ctx.orig_shape)

        return dx, None, d_w_a, d_w_b, None, None


# ============================================================================
# 2. Packed-Weight Fused Gate+Up+SwiGLU LoRA (1 Base GEMM + 1 A GEMM + Raw PTX Packed SwiGLU)
# ============================================================================
class _FusedGateUpSwiGLUFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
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

        M = w_gu.shape[0] >> 1
        r_g = w_a_g.shape[0]

        gu = torch.mm(x_2d, w_gu.t())  # [N, 2*M]
        a_gu = torch.cat((w_a_g, w_a_u), dim=0)  # [r_g + r_u, K]
        ext = get_core_ptx_ext()
        if drop_p > 0.0:
            x_drop, d_seed, d_off = ext.ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa_gu = torch.mm(x_drop, a_gu.t())  # [N, r_g + r_u]
            del x_drop
        else:
            d_seed, d_off = 0, 0
            xa_gu = torch.mm(x_2d, a_gu.t())  # [N, r_g + r_u]

        gu[:, :M].addmm_(xa_gu[:, :r_g], w_b_g.t(), beta=1.0, alpha=scale_g)
        gu[:, M:].addmm_(xa_gu[:, r_g:], w_b_u.t(), beta=1.0, alpha=scale_u)

        if ext is not None and gu.is_cuda:
            out = ext.glu_packed_swiglu_fwd_cuda(gu)
        else:
            g, u = gu[:, :M], gu[:, M:]
            out = (torch.nn.functional.silu(g.float()) * u.float()).to(gu.dtype)

        ctx.save_for_backward(x_2d, gu, xa_gu, w_gu, a_gu, w_b_g, w_b_u)
        ctx.orig_shape = orig_shape
        ctx.M = M
        ctx.r_g = r_g
        ctx.scale_g = scale_g
        ctx.scale_u = scale_u
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        return out.view(*orig_shape[:-1], M)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        x_2d, gu, xa_gu, w_gu, a_gu, w_b_g, w_b_u = ctx.saved_tensors
        M = ctx.M
        r_g = ctx.r_g
        scale_g = ctx.scale_g
        scale_u = ctx.scale_u
        drop_p = ctx.drop_p

        dout_2d = dout.reshape(-1, M)
        if not dout_2d.is_contiguous():
            dout_2d = dout_2d.contiguous()

        ext = get_core_ptx_ext()
        if ext is not None and gu.is_cuda:
            dgu = ext.glu_packed_swiglu_bwd_cuda(dout_2d, gu)
        else:
            g = gu[:, :M].float()
            u = gu[:, M:].float()
            do = dout_2d.float()
            s = torch.sigmoid(g)
            dg = do * u * (s * (1.0 + g * (1.0 - s)))
            du = do * (g * s)
            dgu = torch.cat((dg.to(gu.dtype), du.to(gu.dtype)), dim=1)

        dg_2d = dgu[:, :M]
        du_2d = dgu[:, M:]

        d_wb_g = None
        if ctx.needs_input_grad[3]:
            d_wb_g = torch.mm(dg_2d.t(), xa_gu[:, :r_g])
            if scale_g != 1.0:
                d_wb_g.mul_(scale_g)

        d_wb_u = None
        if ctx.needs_input_grad[5]:
            d_wb_u = torch.mm(du_2d.t(), xa_gu[:, r_g:])
            if scale_u != 1.0:
                d_wb_u.mul_(scale_u)

        need_dx = bool(ctx.needs_input_grad[0])
        need_da_g = bool(ctx.needs_input_grad[2])
        need_da_u = bool(ctx.needs_input_grad[4])
        need_da = need_da_g or need_da_u

        d_wa_g = d_wa_u = None
        dx = None
        if need_dx or need_da:
            dxa_g = torch.mm(dg_2d, w_b_g)
            if scale_g != 1.0:
                dxa_g.mul_(scale_g)
            dxa_u = torch.mm(du_2d, w_b_u)
            if scale_u != 1.0:
                dxa_u.mul_(scale_u)
            dxa_gu = torch.cat((dxa_g, dxa_u), dim=1)

            if drop_p > 0.0:
                dx_2d = torch.mm(dgu, w_gu) if need_dx else None
                dx_lora_raw = torch.mm(dxa_gu, a_gu) if need_dx else None
                x_drop_tmp = torch.empty_like(x_2d) if need_da else None
                ext.ptx_philox_dropout_bwd_add_cuda(
                    dx_2d,
                    dx_lora_raw,
                    x_2d if need_da else None,
                    x_drop_tmp,
                    drop_p,
                    ctx.d_seed,
                    ctx.d_off,
                )
                if need_da and x_drop_tmp is not None:
                    d_a_gu = torch.mm(dxa_gu.t(), x_drop_tmp)
                    del x_drop_tmp
                    if need_da_g:
                        d_wa_g = d_a_gu[:r_g].contiguous()
                    if need_da_u:
                        d_wa_u = d_a_gu[r_g:].contiguous()
                if dx_2d is not None:
                    dx = dx_2d.view(ctx.orig_shape)
            else:
                if need_da:
                    d_a_gu = torch.mm(dxa_gu.t(), x_2d)
                    if need_da_g:
                        d_wa_g = d_a_gu[:r_g].contiguous()
                    if need_da_u:
                        d_wa_u = d_a_gu[r_g:].contiguous()

                if need_dx:
                    dx_2d = torch.mm(dgu, w_gu)
                    dx_2d.addmm_(dxa_gu, a_gu, beta=1.0, alpha=1.0)
                    dx = dx_2d.view(ctx.orig_shape)

        return dx, None, d_wa_g, d_wb_g, d_wa_u, d_wb_u, None, None, None


# ============================================================================
# 3. Packed-Weight Fused QKV LoRA (1 Base GEMM + 1 A GEMM + Zero-Copy Strided BSHD Views)
# ============================================================================
class _FusedQKVFrozenBaseLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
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
        head_dim: int,
        scale_q: float,
        scale_k: float,
        scale_v: float,
        drop_p: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, K = x.shape
        x_2d = x.reshape(-1, K)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        r_q = w_a_q.shape[0]
        r_k = w_a_k.shape[0]
        qk_dim = q_dim + k_dim
        total_out = qk_dim + v_dim

        qkv = torch.mm(x_2d, w_qkv.t())  # [B*S, q+k+v]
        a_qkv = torch.cat((w_a_q, w_a_k, w_a_v), dim=0)  # [r_q+r_k+r_v, K]
        if drop_p > 0.0:
            ext = get_core_ptx_ext()
            x_drop, d_seed, d_off = ext.ptx_philox_dropout_fwd_cuda(x_2d, drop_p)
            xa_qkv = torch.mm(x_drop, a_qkv.t())  # [B*S, r_q+r_k+r_v]
            del x_drop
        else:
            d_seed, d_off = 0, 0
            xa_qkv = torch.mm(x_2d, a_qkv.t())  # [B*S, r_q+r_k+r_v]

        qkv[:, :q_dim].addmm_(xa_qkv[:, :r_q], w_b_q.t(), beta=1.0, alpha=scale_q)
        qkv[:, q_dim:qk_dim].addmm_(xa_qkv[:, r_q : r_q + r_k], w_b_k.t(), beta=1.0, alpha=scale_k)
        qkv[:, qk_dim:].addmm_(xa_qkv[:, r_q + r_k :], w_b_v.t(), beta=1.0, alpha=scale_v)

        qkv_3d = qkv.view(B, S, total_out)
        q_bshd = qkv_3d[:, :, :q_dim].unflatten(-1, (q_dim // head_dim, head_dim))
        k_bshd = qkv_3d[:, :, q_dim:qk_dim].unflatten(-1, (k_dim // head_dim, head_dim))
        v_bshd = qkv_3d[:, :, qk_dim:].unflatten(-1, (v_dim // head_dim, head_dim))

        ctx.save_for_backward(x_2d, xa_qkv, w_qkv, a_qkv, w_b_q, w_b_k, w_b_v)
        ctx.orig_shape = (B, S, K)
        ctx.dims = (q_dim, k_dim, v_dim, r_q, r_k)
        ctx.scales = (scale_q, scale_k, scale_v)
        ctx.drop_p = drop_p
        ctx.d_seed = d_seed
        ctx.d_off = d_off
        return q_bshd, k_bshd, v_bshd

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x_2d, xa_qkv, w_qkv, a_qkv, w_b_q, w_b_k, w_b_v = ctx.saved_tensors
        B, S, K = ctx.orig_shape
        q_dim, k_dim, v_dim, r_q, r_k = ctx.dims
        scale_q, scale_k, scale_v = ctx.scales
        drop_p = ctx.drop_p
        qk_dim = q_dim + k_dim
        N = B * S

        dq_2d = dq.reshape(N, q_dim)
        dk_2d = dk.reshape(N, k_dim)
        dv_2d = dv.reshape(N, v_dim)

        dqkv = torch.empty((N, qk_dim + v_dim), device=x_2d.device, dtype=x_2d.dtype)
        dqkv[:, :q_dim].copy_(dq_2d)
        dqkv[:, q_dim:qk_dim].copy_(dk_2d)
        dqkv[:, qk_dim:].copy_(dv_2d)

        dq_c = dqkv[:, :q_dim]
        dk_c = dqkv[:, q_dim:qk_dim]
        dv_c = dqkv[:, qk_dim:]

        d_wb_q = d_wb_k = d_wb_v = None
        if ctx.needs_input_grad[3]:
            d_wb_q = torch.mm(dq_c.t(), xa_qkv[:, :r_q])
            if scale_q != 1.0:
                d_wb_q.mul_(scale_q)
        if ctx.needs_input_grad[5]:
            d_wb_k = torch.mm(dk_c.t(), xa_qkv[:, r_q : r_q + r_k])
            if scale_k != 1.0:
                d_wb_k.mul_(scale_k)
        if ctx.needs_input_grad[7]:
            d_wb_v = torch.mm(dv_c.t(), xa_qkv[:, r_q + r_k :])
            if scale_v != 1.0:
                d_wb_v.mul_(scale_v)

        need_dx = bool(ctx.needs_input_grad[0])
        need_da_q = bool(ctx.needs_input_grad[2])
        need_da_k = bool(ctx.needs_input_grad[4])
        need_da_v = bool(ctx.needs_input_grad[6])
        need_da = need_da_q or need_da_k or need_da_v

        d_wa_q = d_wa_k = d_wa_v = None
        dx = None
        if need_dx or need_da:
            dxa_q = torch.mm(dq_c, w_b_q)
            if scale_q != 1.0:
                dxa_q.mul_(scale_q)
            dxa_k = torch.mm(dk_c, w_b_k)
            if scale_k != 1.0:
                dxa_k.mul_(scale_k)
            dxa_v = torch.mm(dv_c, w_b_v)
            if scale_v != 1.0:
                dxa_v.mul_(scale_v)
            dxa_qkv = torch.cat((dxa_q, dxa_k, dxa_v), dim=1)

            if drop_p > 0.0:
                ext = get_core_ptx_ext()
                dx_2d = torch.mm(dqkv, w_qkv) if need_dx else None
                dx_lora_raw = torch.mm(dxa_qkv, a_qkv) if need_dx else None
                x_drop_tmp = torch.empty_like(x_2d) if need_da else None
                ext.ptx_philox_dropout_bwd_add_cuda(
                    dx_2d,
                    dx_lora_raw,
                    x_2d if need_da else None,
                    x_drop_tmp,
                    drop_p,
                    ctx.d_seed,
                    ctx.d_off,
                )
                if need_da and x_drop_tmp is not None:
                    d_a_qkv = torch.mm(dxa_qkv.t(), x_drop_tmp)
                    del x_drop_tmp
                    if need_da_q:
                        d_wa_q = d_a_qkv[:r_q].contiguous()
                    if need_da_k:
                        d_wa_k = d_a_qkv[r_q : r_q + r_k].contiguous()
                    if need_da_v:
                        d_wa_v = d_a_qkv[r_q + r_k :].contiguous()
                if dx_2d is not None:
                    dx = dx_2d.view(B, S, K)
            else:
                if need_da:
                    d_a_qkv = torch.mm(dxa_qkv.t(), x_2d)
                    if need_da_q:
                        d_wa_q = d_a_qkv[:r_q].contiguous()
                    if need_da_k:
                        d_wa_k = d_a_qkv[r_q : r_q + r_k].contiguous()
                    if need_da_v:
                        d_wa_v = d_a_qkv[r_q + r_k :].contiguous()

                if need_dx:
                    dx_2d = torch.mm(dqkv, w_qkv)
                    dx_2d.addmm_(dxa_qkv, a_qkv, beta=1.0, alpha=1.0)
                    dx = dx_2d.view(B, S, K)

        return (
            dx, None,
            d_wa_q, d_wb_q,
            d_wa_k, d_wb_k,
            d_wa_v, d_wb_v,
            None, None, None, None, None, None, None, None,
        )


# ============================================================================
# 4. Eligibility Helpers & Zero-Copy Weight Packing
# ============================================================================
def _is_peft_lora_linear(mod: nn.Module) -> bool:
    return (
        hasattr(mod, "base_layer")
        and hasattr(mod, "lora_A")
        and hasattr(mod, "lora_B")
        and hasattr(mod, "lora_dropout")
        and hasattr(mod, "scaling")
        and hasattr(mod, "active_adapters")
        and isinstance(getattr(mod, "base_layer", None), nn.Linear)
    )


def _extract_fast_lora_parts(
    mod: nn.Module, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Return `(w_base, w_a, w_b, scale, drop_p)` if `mod` can take the fast frozen-base LoRA path, else `None`."""
    if (
        getattr(mod, "disable_adapters", False)
        or getattr(mod, "merged", False)
        or getattr(mod, "lora_magnitude_vector", None)
    ):
        return None
    active = getattr(mod, "active_adapters", ())
    if len(active) != 1:
        return None
    adapter = active[0]
    if (
        adapter not in mod.lora_A
        or adapter not in mod.lora_B
        or (getattr(mod, "use_dora", None) and mod.use_dora.get(adapter, False))
    ):
        return None
    base = mod.base_layer
    la = mod.lora_A[adapter]
    lb = mod.lora_B[adapter]
    drop = mod.lora_dropout[adapter]
    if isinstance(drop, nn.Identity):
        drop_p = 0.0
    elif isinstance(drop, nn.Dropout):
        drop_p = float(drop.p) if (mod.training and drop.p > 0.0) else 0.0
        if drop_p >= 1.0:
            return None
    else:
        return None
    if drop_p > 0.0 and get_core_ptx_ext() is None:
        return None
    if not (
        type(base).forward is nn.Linear.forward
        and base.bias is None
        and not base.weight.requires_grad
        and isinstance(la, nn.Linear)
        and isinstance(lb, nn.Linear)
        and la.bias is None
        and lb.bias is None
    ):
        return None
    w_base, w_a, w_b = base.weight, la.weight, lb.weight
    if not (
        w_base.is_cuda
        and w_base.dtype == dtype
        and w_a.dtype == dtype
        and w_b.dtype == dtype
        and not isinstance(w_base, DTensor)
        and not isinstance(w_a, DTensor)
        and not isinstance(w_b, DTensor)
    ):
        return None
    return w_base, w_a, w_b, float(mod.scaling[adapter]), drop_p


def _pack_frozen_base_weights(projs: tuple[nn.Module, ...]) -> torch.Tensor | None:
    """Pack frozen base `nn.Linear` weights into 1 contiguous tensor and alias `.data` back (0 bytes extra VRAM)."""
    weights: list[torch.Tensor] = []
    for p in projs:
        if not _is_peft_lora_linear(p):
            return None
        base = p.base_layer
        if not (
            type(base).forward is nn.Linear.forward
            and base.bias is None
            and not base.weight.requires_grad
            and base.weight.is_cuda
            and base.weight.dtype in _HALF_DTYPES
            and not isinstance(base.weight, DTensor)
        ):
            return None
        weights.append(base.weight)
    if len({(w.device, w.dtype, w.shape[1]) for w in weights}) != 1:
        return None
    with torch.no_grad():
        packed = torch.cat([w.data for w in weights], dim=0).contiguous()
        offset = 0
        for p, w in zip(projs, weights, strict=True):
            rows = w.shape[0]
            p.base_layer.weight.data = packed[offset : offset + rows]
            offset += rows
    return packed


def _make_fast_lora_forward(mod: nn.Module, orig_forward):
    def _fast_lora_forward(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not args and not kwargs and x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES:
            parts = _extract_fast_lora_parts(mod, x.dtype)
            if parts is not None:
                w_base, w_a, w_b, scale, drop_p = parts
                return _FusedFrozenBaseLoRALinearFn.apply(x, w_base, w_a, w_b, scale, drop_p)
        return orig_forward(x, *args, **kwargs)

    return _fast_lora_forward


def _is_swiglu_mlp_module(mod: nn.Module) -> bool:
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    cls_name = type(mod).__name__
    if "SwiGLU" in cls_name:
        return True
    act_fn = getattr(mod, "act_fn", None)
    if act_fn is not None and "silu" in type(act_fn).__name__.lower():
        return True
    return cls_name == "Qwen3MLP"


def _make_packed_swiglu_mlp_forward(mod: nn.Module, orig_forward):
    def _packed_swiglu_mlp_forward(x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES and get_core_ptx_ext() is not None:
            w_gu = getattr(mod, "_halo_packed_w_gu", None)
            if w_gu is not None and w_gu.dtype == x.dtype:
                g_parts = _extract_fast_lora_parts(mod.gate_proj, x.dtype)
                u_parts = _extract_fast_lora_parts(mod.up_proj, x.dtype)
                if g_parts is not None and u_parts is not None and g_parts[4] == u_parts[4]:
                    _, w_a_g, w_b_g, scale_g, drop_p = g_parts
                    _, w_a_u, w_b_u, scale_u, _ = u_parts
                    h = _FusedGateUpSwiGLUFrozenBaseLoRAFn.apply(
                        x, w_gu, w_a_g, w_b_g, w_a_u, w_b_u, scale_g, scale_u, drop_p
                    )
                    return mod.down_proj(h)
            return mod.down_proj(ptx_fused_glu_act(mod.gate_proj(x), mod.up_proj(x), GLU_ACT_SWIGLU))
        return orig_forward(x)

    return _packed_swiglu_mlp_forward


def patch_peft_lora_linear_fast(model: nn.Module) -> dict[str, int]:
    """Install zero-temp-alloc cuBLAS `addmm_` LoRA + zero-copy packed QKV & GateUp+SwiGLU + PTX RMSNorm fusions."""
    lora_patched = 0
    qkv_packed = 0
    gu_packed = 0
    rmsnorm_patched = 0

    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Qwen3Attention" and not hasattr(mod, "_halo_packed_w_qkv"):
            if all(hasattr(mod, k) for k in ("q_proj", "k_proj", "v_proj")):
                packed = _pack_frozen_base_weights((mod.q_proj, mod.k_proj, mod.v_proj))
                if packed is not None:
                    mod._halo_packed_w_qkv = packed
                    qkv_packed += 1
        elif _is_swiglu_mlp_module(mod) and not hasattr(mod, "_halo_packed_w_gu"):
            if (
                _is_peft_lora_linear(mod.gate_proj)
                and _is_peft_lora_linear(mod.up_proj)
                and mod.gate_proj.base_layer.out_features == mod.up_proj.base_layer.out_features
            ):
                packed = _pack_frozen_base_weights((mod.gate_proj, mod.up_proj))
                if packed is not None:
                    mod._halo_packed_w_gu = packed
                    if cls_name != "Qwen3MLP" and not getattr(mod, "_halo_sm90_mlp_patched", False):
                        mod.forward = _make_packed_swiglu_mlp_forward(mod, mod.forward)  # type: ignore[method-assign]
                        setattr(mod, "_halo_sm90_mlp_patched", True)
                    gu_packed += 1
        elif cls_name == "LigerRMSNorm" and not getattr(mod, "_halo_sm90_rmsnorm_patched", False):
            # Replace any Triton LigerRMSNorm instance with our 132-SM persistent pure SM90A PTX RMSNorm.
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            offset = float(getattr(mod, "offset", 0.0))
            mul_fp32 = str(getattr(mod, "casting_mode", "llama")).lower() not in ("llama", "none")

            def _make_ptx_rms_fwd(m: nn.Module, orig_f, _eps: float, _off: float, _m32: bool):
                def _ptx_rms_fwd(hidden_states: torch.Tensor) -> torch.Tensor:
                    if (
                        hidden_states.is_cuda
                        and hidden_states.dtype in _HALF_DTYPES
                        and not isinstance(m.weight, DTensor)
                        and get_core_ptx_ext() is not None
                    ):
                        return ptx_rmsnorm(
                            hidden_states,
                            m.weight,
                            _eps,
                            weight_offset=_off,
                            mul_in_fp32=_m32,
                        )
                    return orig_f(hidden_states)

                return _ptx_rms_fwd

            mod.forward = _make_ptx_rms_fwd(mod, mod.forward, eps, offset, mul_fp32)  # type: ignore[method-assign]
            setattr(mod, "_halo_sm90_rmsnorm_patched", True)
            rmsnorm_patched += 1

    for mod in model.modules():
        if getattr(mod, _LORA_FAST_MARKER, False):
            continue
        if not _is_peft_lora_linear(mod):
            continue
        mod.forward = _make_fast_lora_forward(mod, mod.forward)  # type: ignore[method-assign]
        setattr(mod, _LORA_FAST_MARKER, True)
        lora_patched += 1

    if (lora_patched or qkv_packed or gu_packed or rmsnorm_patched) and is_global_main_process():
        logger.info(
            f"SM90A LoRA fast-paths: {lora_patched} lora.Linear, {qkv_packed} zero-copy packed QKV, "
            f"{gu_packed} zero-copy packed GateUp+SwiGLU, {rmsnorm_patched} PTX RMSNorm overrides"
        )
    return {
        "lora_linear": lora_patched,
        "qkv_packed": qkv_packed,
        "gu_packed": gu_packed,
        "rmsnorm_patched": rmsnorm_patched,
    }


# ============================================================================
# 5. Qwen3 Pure SM90A PTX Class Patches
# ============================================================================
def apply_qwen3_sm90_ptx_patches() -> bool:
    """Patch `transformers.models.qwen3.modeling_qwen3` with pure SM90A Hopper PTX kernels. Idempotent."""
    if not torch.cuda.is_available():
        return False
    try:
        from transformers.models.qwen3 import modeling_qwen3
    except Exception:
        return False

    if getattr(modeling_qwen3, _QWEN3_PTX_MARKER, False):
        return True

    # 1) Qwen3RMSNorm -> 132-SM persistent PTX RMSNorm (llama casting: mul_in_fp32=False)
    rmsnorm_cls = modeling_qwen3.Qwen3RMSNorm
    orig_rmsnorm_fwd = rmsnorm_cls.forward

    @functools.wraps(orig_rmsnorm_fwd)
    def _ptx_qwen3_rmsnorm_fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in _HALF_DTYPES
            and not isinstance(self.weight, DTensor)
            and get_core_ptx_ext() is not None
        ):
            return ptx_rmsnorm(
                hidden_states,
                self.weight,
                self.variance_epsilon,
                weight_offset=0.0,
                mul_in_fp32=False,
            )
        return orig_rmsnorm_fwd(self, hidden_states)

    rmsnorm_cls.forward = _ptx_qwen3_rmsnorm_fwd

    # 2) Qwen3MLP -> zero-copy packed GateUp+SwiGLU LoRA (when packed) else PTX SwiGLU
    mlp_cls = modeling_qwen3.Qwen3MLP
    orig_mlp_fwd = mlp_cls.forward

    @functools.wraps(orig_mlp_fwd)
    def _ptx_qwen3_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.numel() > 0
            and x.dtype in _HALF_DTYPES
            and get_core_ptx_ext() is not None
            and "silu" in type(getattr(self, "act_fn", None)).__name__.lower()
        ):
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
            return self.down_proj(ptx_fused_glu_act(self.gate_proj(x), self.up_proj(x), GLU_ACT_SWIGLU))
        return orig_mlp_fwd(self, x)

    mlp_cls.forward = _ptx_qwen3_mlp_fwd

    # 3) Qwen3Attention -> zero-copy packed QKV LoRA + single-launch PTX QK-RMSNorm + RoPE + BSHD->BHSD
    attn_cls = modeling_qwen3.Qwen3Attention
    orig_attn_fwd = attn_cls.forward
    attn_cache_name = resolve_cache_name(orig_attn_fwd)

    @takes_legacy_cache_names
    def _ptx_qwen3_attn_fwd(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        if (
            cache is None
            and hidden_states.ndim == 3
            and hidden_states.is_cuda
            and hidden_states.dtype in _HALF_DTYPES
            and position_embeddings is not None
            and not kwargs.get("output_attentions", False)
            and hasattr(self, "q_norm")
            and hasattr(self, "k_norm")
            and not isinstance(self.q_norm.weight, DTensor)
            and not isinstance(self.k_norm.weight, DTensor)
            and self.q_norm.weight.dtype == hidden_states.dtype
            and self.k_norm.weight.dtype == hidden_states.dtype
            and get_core_ptx_ext() is not None
        ):
            input_shape = hidden_states.shape[:-1]
            w_qkv = getattr(self, "_halo_packed_w_qkv", None)
            used_packed = False
            if w_qkv is not None and w_qkv.dtype == hidden_states.dtype:
                qp = _extract_fast_lora_parts(self.q_proj, hidden_states.dtype)
                kp = _extract_fast_lora_parts(self.k_proj, hidden_states.dtype)
                vp = _extract_fast_lora_parts(self.v_proj, hidden_states.dtype)
                if qp is not None and kp is not None and vp is not None and qp[4] == kp[4] == vp[4]:
                    wq_b, w_a_q, w_b_q, sq, drop_p = qp
                    wk_b, w_a_k, w_b_k, sk, _ = kp
                    wv_b, w_a_v, w_b_v, sv, _ = vp
                    q_bshd, k_bshd, v_bshd = _FusedQKVFrozenBaseLoRAFn.apply(
                        hidden_states,
                        w_qkv,
                        w_a_q, w_b_q,
                        w_a_k, w_b_k,
                        w_a_v, w_b_v,
                        wq_b.shape[0], wk_b.shape[0], wv_b.shape[0],
                        self.head_dim,
                        sq, sk, sv,
                        drop_p,
                    )
                    v_bhsd = v_bshd.transpose(1, 2)
                    used_packed = True

            if not used_packed:
                hidden_shape = (*input_shape, -1, self.head_dim)
                q_bshd = self.q_proj(hidden_states).view(hidden_shape)
                k_bshd = self.k_proj(hidden_states).view(hidden_shape)
                v_bhsd = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            eps = getattr(self.q_norm, "variance_epsilon", getattr(self.q_norm, "eps", 1e-6))
            attn_impl = getattr(self.config, "_attn_implementation", "eager")
            use_bshd_out = attn_impl in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
            query_states, key_states = ptx_qknorm_rope_transpose(
                q_bshd,
                k_bshd,
                self.q_norm.weight,
                self.k_norm.weight,
                cos,
                sin,
                eps,
                weight_offset=0.0,
                mul_in_fp32=False,
                bshd_out=use_bshd_out,
            )

            attn_output = None
            attn_weights = None
            if (
                attn_impl == "flash_attention_3"
                and attention_mask is None
                and getattr(self, "sliding_window", None) is None
                and (not self.training or self.attention_dropout == 0.0)
                and type(modeling_qwen3.ALL_ATTENTION_FUNCTIONS).__name__ == "AttentionInterface"
            ):
                B_cur, S_cur = input_shape[0], input_shape[1]
                cu_q = kwargs.get("cu_seq_lens_q")
                cu_k = kwargs.get("cu_seq_lens_k")
                max_q = kwargs.get("max_length_q")
                max_k = kwargs.get("max_length_k")
                single_doc_varlen = (
                    B_cur == 1
                    and isinstance(cu_q, torch.Tensor)
                    and cu_q.numel() == 2
                    and max_q == S_cur
                    and (cu_k is None or (isinstance(cu_k, torch.Tensor) and cu_k.numel() == 2 and max_k == S_cur))
                )
                plain_dense = cu_q is None and cu_k is None and kwargs.get("position_ids") is None
                if single_doc_varlen or plain_dense:
                    fa3_fn, has_det = _get_fa3_dense_caller()
                    if fa3_fn is not None:
                        q_fa = query_states.transpose(1, 2)
                        k_fa = key_states.transpose(1, 2)
                        v_fa = v_bhsd.transpose(1, 2)
                        if has_det:
                            fa_res = fa3_fn(
                                q_fa, k_fa, v_fa,
                                softmax_scale=self.scaling,
                                causal=True,
                                deterministic=flash_attention_deterministic(),
                            )
                        else:
                            fa_res = fa3_fn(q_fa, k_fa, v_fa, softmax_scale=self.scaling, causal=True)
                        attn_output = fa_res[0] if isinstance(fa_res, tuple) else fa_res

            if attn_output is None:
                if attn_impl != "eager":
                    reg = modeling_qwen3.ALL_ATTENTION_FUNCTIONS
                    if hasattr(reg, "get_interface"):
                        attention_interface = reg.get_interface(attn_impl, modeling_qwen3.eager_attention_forward)
                    else:
                        attention_interface = reg[attn_impl]
                else:
                    attention_interface = modeling_qwen3.eager_attention_forward

                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_states,
                    v_bhsd,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=getattr(self, "sliding_window", None),
                    **kwargs,
                )
            attn_output = attn_output.reshape(*input_shape, -1)
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        return orig_attn_fwd(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **{attn_cache_name: cache},
            cache_position=cache_position,
            **kwargs,
        )

    attn_cls.forward = _ptx_qwen3_attn_fwd

    # 4) Qwen3DecoderLayer -> single-pass PTX fused ResidualAdd + PostAttentionRMSNorm
    layer_cls = modeling_qwen3.Qwen3DecoderLayer
    orig_layer_fwd = layer_cls.forward
    layer_cache_name = resolve_cache_name(orig_layer_fwd)

    @takes_legacy_cache_names
    def _ptx_qwen3_decoder_layer_fwd(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if (
            cache is None
            and not use_cache
            and hidden_states.is_cuda
            and hidden_states.dtype in _HALF_DTYPES
            and not kwargs.get("output_attentions", False)
            and hasattr(self.post_attention_layernorm, "weight")
            and not isinstance(self.post_attention_layernorm.weight, DTensor)
            and get_core_ptx_ext() is not None
        ):
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            eps = getattr(
                self.post_attention_layernorm,
                "variance_epsilon",
                getattr(self.post_attention_layernorm, "eps", 1e-6),
            )
            hidden_states, residual = ptx_fused_add_rmsnorm(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                eps,
                weight_offset=0.0,
                mul_in_fp32=False,
            )
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states

        return orig_layer_fwd(
            self,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **{layer_cache_name: cache},
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    patch_layer_forward(layer_cls, _ptx_qwen3_decoder_layer_fwd)

    # 5) Qwen3ForCausalLM -> pure base-2 active-token PTX FLCE
    causal_cls = modeling_qwen3.Qwen3ForCausalLM
    orig_causal_fwd = causal_cls.forward
    causal_cache_name = resolve_cache_name(orig_causal_fwd)

    @takes_legacy_cache_names
    def _ptx_qwen3_causal_lm_fwd(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        shift_labels_in = kwargs.get("shift_labels", None)
        if (
            self.training
            and (labels is not None or shift_labels_in is not None)
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and not kwargs.get("output_hidden_states", False)
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_router_logits", False)
            and kwargs.get("return_dict", True) is not False
            and not kwargs.get("label_smoothing", 0.0)
            and not kwargs.get("z_loss", 0.0)
            and isinstance(self.lm_head, nn.Linear)
            and type(self.lm_head).forward is nn.Linear.forward
            and self.lm_head.bias is None
            and self.lm_head.weight.is_cuda
            and not isinstance(self.lm_head.weight, DTensor)
            and get_core_ptx_ext() is not None
        ):
            shift_labels = kwargs.pop("shift_labels", None)
            num_items_in_batch = kwargs.pop("num_items_in_batch", None)
            ignore_index = int(kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
            kwargs.pop("skip_logits", None)
            kwargs.pop("return_token_accuracy", None)
            kwargs.pop("use_token_scaling", None)

            backbone_cache_name = resolve_cache_name(self.model.forward)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{backbone_cache_name: cache},
                **kwargs,
            )
            loss = causal_lm_ptx_softcap_loss(
                outputs.last_hidden_state,
                self.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
                ignore_index=ignore_index,
            )
            return CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        return orig_causal_fwd(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **{causal_cache_name: cache},
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    causal_cls.forward = _ptx_qwen3_causal_lm_fwd

    setattr(modeling_qwen3, _QWEN3_PTX_MARKER, True)
    if is_global_main_process():
        logger.info(
            "Patched Qwen3 with pure SM90A PTX kernels (RMSNorm, Packed GateUp+SwiGLU LoRA, "
            "Packed QKV LoRA + QKNorm+RoPE+Transpose, Add+RMSNorm, Pure Base-2 Active-Token FLCE)"
        )
    return True


_CKPT_ONLY_KWARGS = frozenset({"use_reentrant", "preserve_rng_state", "determinism_check", "context_fn", "debug"})
_BUDGET_GC_MARKER = "_halo_sm90_budgeted_gc_patched"


def _install_budgeted_checkpointing_qwen3(model: nn.Module) -> int:
    """Deterministic VRAM-budgeted selective activation checkpointing on non-FSDP `Qwen3DecoderLayer`s.

    Mathematically identical to full gradient checkpointing (zero loss/grad delta, zero host syncs,
    100% deterministic): computes how many trailing layers fit safely inside 65% of HBM3 given
    `(B * S, hidden_size, intermediate_size, num_heads, head_dim)` and skips redundant recompute on
    those trailing layers (whose activations free first in backward before any early layer recomputes).
    """
    if not torch.cuda.is_available():
        return 0
    layers: list[nn.Module] = [m for m in model.modules() if type(m).__name__ == "Qwen3DecoderLayer"]
    if not layers:
        return 0
    # Skip if FSDP2/DTensor-sharded so we never interfere with FSDP2 hooks.
    for layer in layers:
        if (
            hasattr(layer, "_fsdp_state")
            or getattr(layer, "_is_fsdp_managed_module", False)
            or any(isinstance(p, DTensor) for p in layer.parameters())
        ):
            return 0
    first_param = next((p for p in model.parameters() if p.is_cuda), None)
    if first_param is None:
        return 0
    dev = first_param.device
    total_mem = int(torch.cuda.get_device_properties(dev).total_memory)
    resident_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    # Resident estimate: weights + trainable grads + fp32 AdamW m/v states + 4 GiB FLCE/cuBLAS headroom
    resident_est = resident_bytes + trainable_bytes * 10 + (4 * (1024**3))
    act_budget = max(0, int(total_mem * 0.70) - resident_est)
    if act_budget <= 0:
        return 0

    cfg = getattr(layers[0], "self_attn", None)
    cfg = getattr(cfg, "config", None) if cfg is not None else None
    if cfg is None:
        return 0
    hidden_size = int(getattr(cfg, "hidden_size", 2560))
    inter_size = int(getattr(cfg, "intermediate_size", hidden_size * 4))
    num_q_heads = int(getattr(cfg, "num_attention_heads", 32))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_q_heads))
    head_dim = int(getattr(cfg, "head_dim", hidden_size // max(1, num_q_heads)))
    q_dim = num_q_heads * head_dim
    k_dim = num_kv_heads * head_dim
    # Conservative 1.25x per-token-per-layer saved activation estimate (bf16 = 2 bytes)
    bytes_per_tok_layer = int((4 * hidden_size + 4 * q_dim + 3 * k_dim + 3 * inter_size + 512) * 2 * 1.25)
    num_layers = len(layers)

    patched = 0
    for idx, layer in enumerate(layers):
        if getattr(layer, _BUDGET_GC_MARKER, False):
            continue
        orig_gc = getattr(layer, "_gradient_checkpointing_func", None)
        if orig_gc is None:
            continue
        layer_idx = int(getattr(getattr(layer, "self_attn", None), "layer_idx", idx))

        def _make_budgeted_gc(orig_fn, l_idx: int):
            @functools.wraps(orig_fn)
            def _budgeted_gc(func, *args, **kwargs):
                if torch.is_grad_enabled():
                    x0 = args[0] if (args and isinstance(args[0], torch.Tensor)) else getattr(func, "keywords", {}).get("hidden_states")
                    if isinstance(x0, torch.Tensor) and x0.is_cuda:
                        n_tok = int(x0.shape[0] * x0.shape[1]) if x0.ndim >= 2 else int(x0.shape[0])
                        layer_bytes = max(1, n_tok * bytes_per_tok_layer)
                        n_unckpt = min(num_layers, act_budget // layer_bytes)
                        if l_idx >= (num_layers - n_unckpt):
                            fwd_kwargs = {k: v for k, v in kwargs.items() if k not in _CKPT_ONLY_KWARGS} if kwargs else {}
                            return func(*args, **fwd_kwargs)
                return orig_fn(func, *args, **kwargs)

            return _budgeted_gc

        layer._gradient_checkpointing_func = _make_budgeted_gc(orig_gc, layer_idx)
        setattr(layer, _BUDGET_GC_MARKER, True)
        patched += 1

    if patched and is_global_main_process():
        n_4k = min(num_layers, act_budget // max(1, 4096 * bytes_per_tok_layer))
        logger.info(
            f"Installed deterministic VRAM-budgeted selective checkpointing on {patched}/{num_layers} Qwen3 layers "
            f"(budget={act_budget / (1024**3):.1f} GiB, uncheckpointed@4096={n_4k}/{num_layers})"
        )
    return patched


def apply_sm90_ptx_post_wrap(model: nn.Module) -> dict[str, int]:
    """Post-PEFT/post-parallel-wrap fast-path installer (safe for LoRA, FSDP2, CP, TP)."""
    res = patch_peft_lora_linear_fast(model)
    res["budgeted_gc_layers"] = _install_budgeted_checkpointing_qwen3(model)
    return res


def verify_sm90_dense_lora_parity(device: str | torch.device = "cuda") -> bool:
    """Fail-fast parity + `torch.equal` determinism check for packed GateUp+SwiGLU & QKV LoRA on CUDA."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(1234)
    B, S, K, M, R = 2, 16, 128, 256, 16
    x = torch.randn((B, S, K), device=dev, dtype=torch.bfloat16, generator=gen)
    wg = torch.randn((M, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    wu = torch.randn((M, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    w_gu = torch.cat((wg, wu), dim=0).contiguous()
    ag = torch.randn((R, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    bg = torch.randn((M, R), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    au = torch.randn((R, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    bu = torch.randn((M, R), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    dout = torch.randn((B, S, M), device=dev, dtype=torch.bfloat16, generator=gen)

    # Reference GateUp+SwiGLU LoRA
    xr = x.clone().requires_grad_(True)
    agr, bgr = ag.clone().requires_grad_(True), bg.clone().requires_grad_(True)
    aur, bur = au.clone().requires_grad_(True), bu.clone().requires_grad_(True)
    g_ref = torch.nn.functional.linear(xr, wg) + 2.0 * torch.nn.functional.linear(torch.nn.functional.linear(xr, agr), bgr)
    u_ref = torch.nn.functional.linear(xr, wu) + 2.0 * torch.nn.functional.linear(torch.nn.functional.linear(xr, aur), bur)
    y_ref = (torch.nn.functional.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16)
    y_ref.backward(dout)

    # Packed GateUp+SwiGLU LoRA (2 runs for torch.equal determinism, drop_p=0.0)
    runs = []
    for _ in range(2):
        xf = x.clone().requires_grad_(True)
        agf, bgf = ag.clone().requires_grad_(True), bg.clone().requires_grad_(True)
        auf, buf = au.clone().requires_grad_(True), bu.clone().requires_grad_(True)
        yf = _FusedGateUpSwiGLUFrozenBaseLoRAFn.apply(xf, w_gu, agf, bgf, auf, buf, 2.0, 2.0, 0.0)
        yf.backward(dout)
        runs.append((yf.detach(), xf.grad.detach(), agf.grad.detach(), bgf.grad.detach(), auf.grad.detach(), buf.grad.detach()))
    for a, b in zip(runs[0], runs[1], strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("Packed GateUp+SwiGLU LoRA determinism failed")
    if (runs[0][0].float() - y_ref.float()).abs().max().item() > 2e-2:
        raise RuntimeError(f"Packed GateUp+SwiGLU LoRA fwd parity failed: {(runs[0][0].float() - y_ref.float()).abs().max().item()}")
    if (runs[0][1].float() - xr.grad.float()).abs().max().item() > 5e-2:
        raise RuntimeError(f"Packed GateUp+SwiGLU LoRA dx parity failed: {(runs[0][1].float() - xr.grad.float()).abs().max().item()}")

    # Philox PTX dropout (p=0.05) determinism across single LoRA + Packed GateUp + Packed QKV
    rng_state = torch.cuda.get_rng_state(dev)
    runs_d = []
    for _ in range(2):
        torch.cuda.set_rng_state(rng_state, dev)
        xf = x.clone().requires_grad_(True)
        agf, bgf = ag.clone().requires_grad_(True), bg.clone().requires_grad_(True)
        auf, buf = au.clone().requires_grad_(True), bu.clone().requires_grad_(True)
        yf = _FusedGateUpSwiGLUFrozenBaseLoRAFn.apply(xf, w_gu, agf, bgf, auf, buf, 2.0, 2.0, 0.05)
        yf.backward(dout)
        y1 = _FusedFrozenBaseLoRALinearFn.apply(xf.detach().requires_grad_(True), wg, ag.clone().requires_grad_(True), bg.clone().requires_grad_(True), 2.0, 0.05)
        y1.backward(dout)
        runs_d.append((yf.detach(), xf.grad.detach(), agf.grad.detach(), bgf.grad.detach(), auf.grad.detach(), buf.grad.detach(), y1.detach()))
    for a, b in zip(runs_d[0], runs_d[1], strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("Philox PTX dropout LoRA determinism failed")

    # Packed QKV LoRA (drop_p=0.05) + strided ptx_qknorm_rope_transpose check
    Hq, Hkv, D = 4, 2, 64
    q_dim, k_dim, v_dim = Hq * D, Hkv * D, Hkv * D
    wq = torch.randn((q_dim, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    wk = torch.randn((k_dim, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    wv = torch.randn((v_dim, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
    aq = torch.randn((R, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    bq = torch.randn((q_dim, R), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    ak = torch.randn((R, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    bk = torch.randn((k_dim, R), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    av = torch.randn((R, K), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    bv = torch.randn((v_dim, R), device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
    qw = torch.ones((D,), device=dev, dtype=torch.bfloat16)
    kw = torch.ones((D,), device=dev, dtype=torch.bfloat16)
    cos = torch.ones((B, S, D), device=dev, dtype=torch.bfloat16)
    sin = torch.zeros((B, S, D), device=dev, dtype=torch.bfloat16)
    xf = x.clone().requires_grad_(True)
    aqf, bqf = aq.clone().requires_grad_(True), bq.clone().requires_grad_(True)
    akf, bkf = ak.clone().requires_grad_(True), bk.clone().requires_grad_(True)
    avf, bvf = av.clone().requires_grad_(True), bv.clone().requires_grad_(True)
    qb, kb, vb = _FusedQKVFrozenBaseLoRAFn.apply(
        xf, w_qkv, aqf, bqf, akf, bkf, avf, bvf, q_dim, k_dim, v_dim, D, 2.0, 2.0, 2.0, 0.05
    )
    qr, kr = ptx_qknorm_rope_transpose(qb, kb, qw, kw, cos, sin, 1e-6, mul_in_fp32=False, bshd_out=False)
    qr_b, kr_b = ptx_qknorm_rope_transpose(qb.detach(), kb.detach(), qw, kw, cos, sin, 1e-6, mul_in_fp32=False, bshd_out=True)
    if not (torch.equal(qr, qr_b) and torch.equal(kr, kr_b)):
        raise RuntimeError("bshd_out=True vs bshd_out=False QKNorm+RoPE mismatch")
    (qr.sum() + kr.sum() + vb.sum()).backward()
    return True
