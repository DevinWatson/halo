"""Meta Muse Glimmer Hopper sm_90a optimizations: fused centered/weightless RMSNorms, fused post-norm+residual+pre-norm,
register-cached QK-norm+RoPE+V, direct Hopper FA3 (dense & varlen sliding/full), fused gated-attn+o_proj, packed
frozen-base + packed lora_A projections with addmm_ epilogues, fused SwiGLU-Down recompute, and softcap FLCE."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn as nn

try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
except ImportError:
    muse_modeling = None

from halo.kernels.muse_sm90_ptx import (
    _TUNING,
    get_muse_ptx_module,
    is_hopper_cuda,
    muse_gate_sigmoid_mul,
    muse_packed_swiglu,
    muse_post_norm_res_pre_norm,
    muse_qknorm_rope_bshd,
    muse_rmsnorm,
    muse_softcap_flce,
    scaled_mm,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_fa3_funcs: tuple[Any, Any] | None = None
_fa3_checked: bool = False
_patches_applied: bool = False
_PACKED_ATTRS = ("_muse_packed_qkvg", "_muse_packed_gu", "_muse_packed_a_qkvg", "_muse_packed_a_gu")


def _get_fa3_funcs() -> tuple[Any, Any] | None:
    """Resolve ``(flash_attn_func, flash_attn_varlen_func)`` for Hopper FA3 once."""
    global _fa3_funcs, _fa3_checked
    if _fa3_checked:
        return _fa3_funcs
    _fa3_checked = True
    try:
        _fa3_funcs = (flash_kernel("flash_attention_3", varlen=False), flash_kernel("flash_attention_3", varlen=True))
    except Exception:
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
    if a_pack is not None and _TUNING["packed_lora_a"]:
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


class _PackedFrozenLoRAFn(torch.autograd.Function):
    """Fused frozen-base + packed ``lora_A`` multi-projection LoRA linear with ``addmm_`` epilogue (dropout_p == 0.0)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_pack: torch.Tensor,
        a_pack: torch.Tensor | None,
        out_sizes: tuple[int, ...],
        scales: tuple[float, ...],
        *ab: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        a_list, b_list = ab[0::2], ab[1::2]
        ranks = tuple(a.shape[0] for a in a_list)
        y = torch.mm(x_2d, w_pack.t())
        a_cat = _resolve_packed_a(a_pack, a_list)
        h_cat = torch.mm(x_2d, a_cat.t())
        o_off = r_off = 0
        for o_sz, r_sz, sc, b_w in zip(out_sizes, ranks, scales, b_list, strict=True):
            y[:, o_off : o_off + o_sz].addmm_(h_cat[:, r_off : r_off + r_sz], b_w.t(), beta=1.0, alpha=sc)
            o_off += o_sz
            r_off += r_sz
        ctx.save_for_backward(x_2d, w_pack, h_cat, *ab)
        ctx.a_pack, ctx.orig_shape, ctx.out_sizes, ctx.ranks, ctx.scales = a_pack, x.shape, out_sizes, ranks, scales
        return y.view(*x.shape[:-1], w_pack.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_pack, h_cat, *ab = ctx.saved_tensors
        a_list, b_list = ab[0::2], ab[1::2]
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        need_x = bool(ctx.needs_input_grad[0])
        dx_base = torch.mm(dy_2d, w_pack) if need_x else None
        db_list: list[torch.Tensor | None] = []
        need_any_a = False
        if len(ctx.out_sizes) == 1:
            need_any_a = bool(ctx.needs_input_grad[5])
            dh_cat = scaled_mm(dy_2d, b_list[0], ctx.scales[0])
            db_list.append(scaled_mm(dy_2d.t(), h_cat, ctx.scales[0]) if ctx.needs_input_grad[6] else None)
        else:
            dh_cat = torch.zeros((dy_2d.shape[0], sum(ctx.ranks)), device=dy_2d.device, dtype=dy_2d.dtype)
            o_off = r_off = 0
            for idx, (o_sz, r_sz, sc, b_w) in enumerate(
                zip(ctx.out_sizes, ctx.ranks, ctx.scales, b_list, strict=True)
            ):
                dy_i, h_i = dy_2d[:, o_off : o_off + o_sz], h_cat[:, r_off : r_off + r_sz]
                need_any_a = need_any_a or bool(ctx.needs_input_grad[5 + 2 * idx])
                dh_cat[:, r_off : r_off + r_sz].addmm_(dy_i, b_w, beta=0.0, alpha=sc)
                db_list.append(scaled_mm(dy_i.t(), h_i, sc) if ctx.needs_input_grad[5 + 2 * idx + 1] else None)
                o_off += o_sz
                r_off += r_sz
        a_cat = _resolve_packed_a(ctx.a_pack, a_list)
        if need_x and dx_base is not None:
            dx_base.addmm_(dh_cat, a_cat)
        da_cat = torch.mm(dh_cat.t(), x_2d) if need_any_a else None
        grads_ab: list[torch.Tensor | None] = []
        r_off = 0
        for idx, r_sz in enumerate(ctx.ranks):
            grads_ab.append(
                da_cat[r_off : r_off + r_sz] if (ctx.needs_input_grad[5 + 2 * idx] and da_cat is not None) else None
            )
            grads_ab.append(db_list[idx])
            r_off += r_sz
        return (
            dx_base.view(ctx.orig_shape) if (need_x and dx_base is not None) else None,
            None,
            None,
            None,
            None,
            *grads_ab,
        )


class _FusedGateMulOProjLoRAFn(torch.autograd.Function):
    """Fused strided ``attn * sigmoid(gate) -> frozen-base o_proj LoRA`` recomputing ``h`` in bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        attn: torch.Tensor,
        gate: torch.Tensor,
        w_o: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        d = attn.shape[-1]
        a2 = attn.reshape(-1, d).contiguous()
        g2 = (
            gate.view(-1, d)
            if (gate.stride(-1) == 1 and (gate.ndim == 2 or gate.stride(0) == gate.shape[1] * gate.stride(1)))
            else gate.reshape(-1, d).contiguous()
        )
        h = get_muse_ptx_module().muse_gate_sigmoid_mul_fwd_cuda(a2, g2)
        out = torch.mm(h, w_o.t())
        h_lora = torch.mm(h, w_a.t())
        out.addmm_(h_lora, w_b.t(), beta=1.0, alpha=scale)
        del h
        ctx.save_for_backward(a2, g2, w_o, w_a, w_b, h_lora)
        ctx.orig_shape, ctx.scale = attn.shape, scale
        return out.view(*attn.shape[:-1], w_o.shape[0])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        a2, g2, w_o, w_a, w_b, h_lora = ctx.saved_tensors
        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()
        need_attn, need_gate = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        need_a, need_b = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[4])
        dh_lora = scaled_mm(dout_2d, w_b, ctx.scale)
        db = scaled_mm(dout_2d.t(), h_lora, ctx.scale) if need_b else None
        dh = torch.mm(dout_2d, w_o)
        dh.addmm_(dh_lora, w_a)
        da_in, dg_in, h_recomp = get_muse_ptx_module().muse_gate_sigmoid_mul_bwd_cuda(dh, a2, g2, need_a)
        da = torch.mm(dh_lora.t(), h_recomp) if need_a else None
        return (
            da_in.view(ctx.orig_shape) if need_attn else None,
            dg_in.view(ctx.orig_shape) if need_gate else None,
            None,
            da,
            db,
            None,
        )


class _FusedSwiGLUDownLoRAFn(torch.autograd.Function):
    """Fused ``SwiGLU(gu) -> frozen-base down_proj LoRA`` saving ONLY ``gu`` (recomputing ``h`` in bwd)."""

    @staticmethod
    def forward(
        ctx: Any, gu: torch.Tensor, w_down: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scale: float
    ) -> torch.Tensor:
        gu_2d = gu.reshape(-1, gu.shape[-1]).contiguous()
        h = get_muse_ptx_module().muse_packed_swiglu_fwd_cuda(gu_2d)
        out = torch.mm(h, w_down.t())
        h_lora = torch.mm(h, w_a.t())
        out.addmm_(h_lora, w_b.t(), beta=1.0, alpha=scale)
        del h
        ctx.save_for_backward(gu_2d, w_down, w_a, w_b, h_lora)
        ctx.orig_shape, ctx.scale = gu.shape, scale
        return out.view(*gu.shape[:-1], w_down.shape[0])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        gu_2d, w_down, w_a, w_b, h_lora = ctx.saved_tensors
        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()
        need_gu, need_a, need_b = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        dh_lora = scaled_mm(dout_2d, w_b, ctx.scale)
        db = scaled_mm(dout_2d.t(), h_lora, ctx.scale) if need_b else None
        dh = torch.mm(dout_2d, w_down)
        dh.addmm_(dh_lora, w_a)
        dgu, h_recomp = get_muse_ptx_module().muse_packed_swiglu_bwd_cuda(dh, gu_2d, need_a)
        da = torch.mm(dh_lora.t(), h_recomp) if need_a else None
        return (dgu.view(ctx.orig_shape) if need_gu else None, None, da, db, None)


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
    """Pack frozen base weights and active single-adapter ``lora_A`` weights into contiguous matrices."""
    bases: list[nn.Linear] = []
    lora_as: list[nn.Linear] = []
    for mod in projs:
        info = _extract_single_lora(mod)
        if info is None or info[4] != 0.0:
            return None
        base = mod.base_layer
        if base.weight.requires_grad:
            return None
        bases.append(base)
        lora_as.append(mod.lora_A[mod.active_adapters[0]])
    w_pack = _pack_linear_weights(bases)
    if w_pack is None:
        return None
    a_pack = _pack_linear_weights(lora_as)
    return w_pack, a_pack


def _fast_single_lora_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if args or kwargs or not (x.is_cuda and is_hopper_cuda(x.device)):
            return upstream(x, *args, **kwargs)
        info = _extract_single_lora(self)
        if info is None or info[4] != 0.0 or get_muse_ptx_module() is None or x.dtype != info[0].dtype:
            return upstream(x, *args, **kwargs)
        return _PackedFrozenLoRAFn.apply(x, info[0], None, (info[0].shape[0],), (info[3],), info[1], info[2])

    return forward


def _wire_fast_lora(linear: nn.Module) -> None:
    if _extract_single_lora(linear) is not None and not getattr(linear, "_muse_fast_lora", False):
        linear.forward = _fast_single_lora_forward(linear.forward).__get__(linear, type(linear))
        linear._muse_fast_lora = True


def install_muse_glimmer_lora_packing(model: nn.Module) -> int:
    """Pack Muse Glimmer frozen base + ``lora_A`` weights (QKV+Gate, Gate+Up) at 1x VRAM and wire fast single-proj LoRA."""
    if not is_hopper_cuda() or get_muse_ptx_module() is None:
        return 0
    packed_groups = 0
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
    if packed_groups and is_global_main_process():
        logger.info("Muse Glimmer Hopper sm_90a LoRA packing active (%d packed groups, packed lora_A)", packed_groups)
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
        if packed_gu is not None and x.is_cuda and x.dtype == packed_gu.dtype and is_hopper_cuda(x.device):
            g_info, u_info = _extract_single_lora(self.gate_proj), _extract_single_lora(self.up_proj)
            if g_info is not None and u_info is not None and g_info[4] == 0.0 and u_info[4] == 0.0:
                gu = _PackedFrozenLoRAFn.apply(
                    x,
                    packed_gu,
                    getattr(self, "_muse_packed_a_gu", None),
                    (g_info[0].shape[0], u_info[0].shape[0]),
                    (g_info[3], u_info[3]),
                    g_info[1],
                    g_info[2],
                    u_info[1],
                    u_info[2],
                )
                d_info = _extract_single_lora(self.down_proj)
                if d_info is not None and d_info[4] == 0.0 and d_info[0].dtype == gu.dtype:
                    return _FusedSwiGLUDownLoRAFn.apply(gu, d_info[0], d_info[1], d_info[2], d_info[3])
                return self.down_proj(muse_packed_swiglu(gu))
        return upstream(self, x)

    return forward


def _run_direct_fa3(
    module: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict[str, Any]
) -> torch.Tensor | None:
    """Direct Hopper FA3 BSHD path covering both single-doc dense and packed multi-doc varlen sequences."""
    funcs = _get_fa3_funcs()
    if funcs is None:
        return None
    dense_fn, varlen_fn = funcs
    window = (module.sliding_window - 1, 0) if module.sliding_window is not None else (-1, -1)
    det = flash_attention_deterministic()
    cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    if cu_q is not None and cu_k is not None and not (cu_q.numel() == 2 and q.shape[0] == 1):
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
        attn_impl = getattr(self.config, "_attn_implementation", "")
        if not (
            hidden_states.is_cuda
            and is_hopper_cuda(hidden_states.device)
            and cache is None
            and attention_mask is None
            and (not self.training or self.attention_dropout == 0.0)
            and not kwargs.get("output_attentions", False)
            and attn_impl in ("flash_attention_3", "flash_attention_2")
            and get_muse_ptx_module() is not None
            and _get_fa3_funcs() is not None
        ):
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        bsz, seqlen, _ = hidden_states.shape
        hd, nq, nkv = self.head_dim, self.config.num_attention_heads, self.config.num_key_value_heads
        q_dim, kv_dim = nq * hd, nkv * hd
        packed = getattr(self, "_muse_packed_qkvg", None)
        qkvg = None
        if packed is not None and hidden_states.dtype == packed.dtype:
            infos = [_extract_single_lora(p) for p in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)]
            if all(i is not None and i[4] == 0.0 for i in infos):
                qkvg = _PackedFrozenLoRAFn.apply(
                    hidden_states,
                    packed,
                    getattr(self, "_muse_packed_a_qkvg", None),
                    (q_dim, kv_dim, kv_dim, q_dim),
                    tuple(i[3] for i in infos),
                    infos[0][1],
                    infos[0][2],
                    infos[1][1],
                    infos[1][2],
                    infos[2][1],
                    infos[2][2],
                    infos[3][1],
                    infos[3][2],
                )
        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        qk_eps = getattr(self.qk_norm, "eps", getattr(self.qk_norm, "variance_epsilon", 1e-6))
        if qkvg is not None:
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
            q_raw = self.q_proj(hidden_states).view(bsz, seqlen, nq, hd)
            k_raw = self.k_proj(hidden_states).view(bsz, seqlen, nkv, hd)
            v_bshd = self.v_proj(hidden_states).view(bsz, seqlen, nkv, hd).contiguous()
            gate_raw = self.gate_proj(hidden_states)
            q_bshd, k_bshd = muse_qknorm_rope_bshd(q_raw, k_raw, cos, sin, qk_eps, self.qk_scale_factor)
        attn_out = _run_direct_fa3(self, q_bshd, k_bshd, v_bshd, kwargs)
        if attn_out is None:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        attn_flat = attn_out.reshape(bsz, seqlen, q_dim)
        o_info = _extract_single_lora(self.o_proj) if _TUNING["fused_gate_o"] else None
        if o_info is not None and o_info[4] == 0.0 and o_info[0].dtype == attn_flat.dtype:
            return _FusedGateMulOProjLoRAFn.apply(
                attn_flat, gate_raw, o_info[0], o_info[1], o_info[2], o_info[3]
            ), None
        return self.o_proj(muse_gate_sigmoid_mul(attn_flat, gate_raw)), None

    return forward


def _decoder_layer_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not (hidden_states.is_cuda and is_hopper_cuda(hidden_states.device) and get_muse_ptx_module() is not None):
            return upstream(self, hidden_states, *args, **kwargs)
        residual = hidden_states
        normed = muse_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps, 1.0)
        attn_out, _ = self.self_attn(normed, *args, **kwargs)
        residual, mlp_in = muse_post_norm_res_pre_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
            1.0,
        )
        out, _ = muse_post_norm_res_pre_norm(
            self.mlp(mlp_in),
            residual,
            self.post_feedforward_layernorm.weight,
            None,
            self.post_feedforward_layernorm.eps,
            1e-5,
            1.0,
        )
        return out

    return forward


def _conditional_gen_forward(upstream, output_cls):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, labels=None, logits_to_keep: int | torch.Tensor = 0, **kwargs):
        if not (
            labels is not None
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
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    muse_rmsnorm(x, w, 1e-5, 1.0).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Patch Muse Glimmer modeling classes once for Hopper sm_90a PTX kernels."""
    global _patches_applied
    if _patches_applied or muse_modeling is None:
        return
    verify_upstream_parameters(muse_modeling.MuseGlimmerRMSNorm.forward, ("self", "hidden_states"), "_rmsnorm_forward")
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward, ("self", "x"), "_centered_rmsnorm_forward"
    )
    verify_upstream_parameters(muse_modeling.MuseGlimmerTextMLP.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextAttention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextDecoderLayer.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "_decoder_layer_forward",
    )
    patch_layer_forward(muse_modeling.MuseGlimmerRMSNorm, _rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextMLP, _mlp_forward(muse_modeling.MuseGlimmerTextMLP.forward))
    patch_layer_forward(
        muse_modeling.MuseGlimmerTextAttention, _attention_forward(muse_modeling.MuseGlimmerTextAttention.forward)
    )
    patch_layer_forward(
        muse_modeling.MuseGlimmerTextDecoderLayer,
        _decoder_layer_forward(muse_modeling.MuseGlimmerTextDecoderLayer.forward),
    )
    patch_layer_forward(
        muse_modeling.MuseGlimmerForConditionalGeneration,
        _conditional_gen_forward(
            muse_modeling.MuseGlimmerForConditionalGeneration.forward, muse_modeling.MuseGlimmerCausalLMOutputWithPast
        ),
    )
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    _patches_applied = True
    if is_global_main_process():
        logger.info("Applied Meta Muse Glimmer Hopper sm_90a family patches")
