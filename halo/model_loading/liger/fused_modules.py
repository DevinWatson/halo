"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import functools
import importlib
import os
from collections.abc import Callable
from types import MethodType, ModuleType
from typing import Any

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.sm90_mistral4_ptx import (
    can_replay_linear,
    causal_lm_ptx_softcap_loss,
    get_mistral4_ptx_ext,
    launch_async_active_labels,
    make_replay_dummy,
    ptx_fused_add_rmsnorm,
    ptx_mistral4_mla_prep_qkv,
    ptx_rmsnorm,
    ptx_slice_pad_last_dim,
    replay_add_apply,
    replay_enabled_for,
    replay_linear_apply,
    replay_slot_pop,
    replay_slot_store,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LigerFamilySpec
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward

# Marks a class a role swap produced, so a second application (TRL re-applies after the load) is a no-op
# instead of stacking subclasses.
_PATCHED_MARKER = "_halo_liger_patched_role"

# The resolved fused activation-and-multiply, latched per module at construction.
_GLU_MUL_ATTR = "_halo_glu_mul"

# Liger's two spellings of the gated-MLP flag; a non-delegating spec offers the first, a delegating one
# whichever upstream declares. The kernel follows the module's own activation, not the spelling.
GLU_FLAGS = ("swiglu", "geglu")

# The gates `fla`'s fused gated norm implements. Its kernel dispatches on the string with no else
# branch, so a value it does not know applies no gate at all.
_FLA_GATE_ACTIVATIONS = frozenset({"swish", "silu", "sigmoid"})


def _named_class(module: ModuleType, name: str, spec: LigerFamilySpec) -> type:
    """The class ``name`` in ``module``, raising with the family named if it is absent."""
    cls = getattr(module, name, None)
    if not isinstance(cls, type):
        raise AttributeError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__} defines no class {name!r}. "
            f"The family's modeling module changed; update its LigerFamilySpec."
        )
    # Upstream's applier has already run: a class it replaced is a role both claim, and subclassing the replacement
    # would stack the swaps. `_rebrand` keeps the toolkit's swaps on the family's own module.
    if spec.delegates_to_upstream and cls.__module__ != module.__name__:
        raise ValueError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__}.{name} is now "
            f"{cls.__module__}.{cls.__qualname__} — upstream claims the class this spec also names. "
            f"Drop that role; two swaps on one class stack silently."
        )
    return cls


def _rebrand(patched: type, original: type, role: str) -> type:
    """Give the subclass the original's identity, since the EP, PP and module-tree lookups key on
    ``type(module).__name__``."""
    patched.__name__ = original.__name__
    patched.__qualname__ = original.__qualname__
    patched.__module__ = original.__module__
    setattr(patched, _PATCHED_MARKER, role)
    return patched


def _norm_epsilon(module: nn.Module) -> float:
    """The epsilon of an RMSNorm or gated-norm module, whichever spelling its family uses."""
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(
            f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`; a fused norm "
            f"cannot be given an epsilon. Drop it from the family's LigerFamilySpec."
        )
    return eps


def native_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * w`` through torch's fused kernel. Gemma mode multiplies the weight inside it in
    fp32; llama mode casts the normalized activations back first and multiplies in the activation dtype."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape, eps = (hidden_states.shape[-1],), _norm_epsilon(self)
    if self.native_rms_casting_mode == "llama":
        normed = torch.nn.functional.rms_norm(hidden_states, shape, None, eps)
        return normed if weight is None else weight * normed
    if weight is not None and weight.dtype != hidden_states.dtype:
        return torch.nn.functional.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return torch.nn.functional.rms_norm(hidden_states, shape, weight, eps)


def _native_rms_norm_class(original: type, *, casting_mode: str) -> type:
    class _NativeRMSNorm(original):
        native_rms_casting_mode = casting_mode
        forward = native_rms_norm_forward

    return _rebrand(_NativeRMSNorm, original, "rms_norm")


def _configure_liger_rms_norm(module: nn.Module, *, offset: float, casting_mode: str) -> None:
    """Set the attributes ``LigerRMSNorm.forward`` reads. ``in_place`` (the llama mode reuses the incoming gradient
    buffer) is correct only while no norm output adds straight into a residual, as ``AddBackward`` hands both inputs
    one gradient object; every family here is pre-norm."""
    module.variance_epsilon = _norm_epsilon(module)
    module.offset = offset
    module.casting_mode = casting_mode
    module.in_place = casting_mode != "gemma"
    module.row_mode = None


def _liger_rms_norm_class(original: type, *, offset: float, casting_mode: str) -> type:
    class _LigerRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _configure_liger_rms_norm(self, offset=offset, casting_mode=casting_mode)

        forward = LigerRMSNorm.forward

    return _rebrand(_LigerRMSNorm, original, "rms_norm")


def ptx_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Pure Hopper sm_90a PTX RMSNorm (132-SM persistent, 128-bit vectorized, zero atomics, zero Triton)."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    rcfg = getattr(self, "_halo_rms_cfg", None)
    if rcfg is None:
        rcfg = (
            _norm_epsilon(self),
            float(getattr(self, "ptx_rms_offset", 0.0)),
            getattr(self, "ptx_rms_casting_mode", "llama") == "gemma",
        )
        self._halo_rms_cfg = rcfg
    n_tok = hidden_states.numel() // max(1, hidden_states.shape[-1])
    scope = active_recompute_scope() if replay_enabled_for(n_tok) else None
    ri = None
    if scope is not None:
        slot = scope.slot(self, "rms")
        if scope.grad_enabled or scope.is_recompute:
            ri = (slot, "y", scope.is_recompute)
    return ptx_rmsnorm(hidden_states, weight, rcfg[0], weight_offset=rcfg[1], mul_in_fp32=rcfg[2], replay_info=ri)


def _ptx_rms_norm_class(original: type, *, offset: float, casting_mode: str) -> type:
    class _PtxRMSNorm(original):
        ptx_rms_offset = offset
        ptx_rms_casting_mode = casting_mode
        forward = ptx_rms_norm_forward

    return _rebrand(_PtxRMSNorm, original, "rms_norm")


def _rms_norm_class(original: type, spec: LigerFamilySpec) -> type:
    if spec.rms_norm_kernel == "ptx" or "mistral4" in spec.model_types:
        return _ptx_rms_norm_class(original, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode)
    if spec.rms_norm_kernel == "native":
        return _native_rms_norm_class(original, casting_mode=spec.rms_norm_casting_mode)
    return _liger_rms_norm_class(original, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode)


def _bridge_gated_norm(module: nn.Module) -> None:
    """Give a gated-norm module the ``eps`` and ``bias`` spellings ``fla``'s forward reads, or raise."""
    name = type(module).__name__
    eps = _norm_epsilon(module)
    activation = getattr(module, "activation", None)
    if activation not in _FLA_GATE_ACTIVATIONS:
        raise ValueError(
            f"{name} gates with {activation!r}, which fla's kernel does not implement — it would apply "
            f"no gate at all. Drop it from the family's gated_rms_norm spec."
        )
    # fla applies a bias when present; these norms have none, and gaining one would change the function.
    if getattr(module, "bias", None) is not None:
        raise ValueError(f"{name} carries a bias the eager gated norm never applies")
    module.eps = eps
    module.bias = None


def fused_gated_rms_norm_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """``fla``'s fused gated RMSNorm under the family's parameter names, for a keyword caller."""
    return FusedRMSNormGated.forward(self, hidden_states, gate)


def _fused_gated_rms_norm_class(original: type) -> type:
    """``original`` with ``fla``'s fused gated forward, which keeps the weight multiply in fp32 where the eager modules
    round first: a deliberate deviation from the bit-for-bit rule, on the more accurate side."""

    class _FusedGatedRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _bridge_gated_norm(self)

        forward = fused_gated_rms_norm_forward

    return _rebrand(_FusedGatedRMSNorm, original, "gated_rms_norm")


def _glu_flag_on(flags: dict) -> bool:
    return any(flags.get(name) for name in GLU_FLAGS)


class _FusedGluMLPFn(torch.autograd.Function):
    """Fused ``down(glu(gate(x), up(x)))``: drops ``act_out`` VRAM save, fuses ``dx`` via ``addmm_``, FP32 wgrad."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        comb: GluCombine,
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        orig_shape = x.shape
        x2 = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.reshape(-1, orig_shape[-1]).contiguous()
        ac = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        dt = ac if (ac is not None and x2.dtype in (torch.bfloat16, torch.float32)) else x2.dtype
        xc = x2 if x2.dtype == dt else x2.to(dt)
        wg = w_gate if w_gate.dtype == dt else w_gate.to(dt)
        wu = w_up if w_up.dtype == dt else w_up.to(dt)
        wd = w_down if w_down.dtype == dt else w_down.to(dt)
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None and cached[2].dtype == dt and cached[0].shape[0] == xc.shape[0]:
            g, u, out2 = cached
            out = out2.view(*orig_shape[:-1], wd.shape[0])
        else:
            g = torch.mm(xc, wg.t())
            u = torch.mm(xc, wu.t())
            a = get_mistral4_ptx_ext().glu_strided_fwd_cuda(
                g,
                u,
                int(comb.activation),
                float(comb.alpha),
                float(comb.limit),
                bool(comb.clamp_activated),
                bool(comb.up_plus_one),
            )
            out2 = torch.mm(a, wd.t())
            out = out2.view(*orig_shape[:-1], wd.shape[0])
            if replay_info is not None and not replay_info[2]:
                gd, ud, od = g.detach(), u.detach(), out2.detach()
                if (
                    replay_slot_store(
                        replay_info[0], replay_info[1], xc.device, g.nbytes + u.nbytes + out2.nbytes, (gd, ud, od)
                    )
                    and torch.cuda.current_stream(xc.device).cuda_stream != 0
                ):
                    def_s = torch.cuda.default_stream(xc.device)
                    gd.record_stream(def_s)
                    ud.record_stream(def_s)
                    od.record_stream(def_s)
        ctx.save_for_backward(xc, g, u, wg, wu, wd)
        ctx.meta = (orig_shape, x.dtype, w_gate.dtype, w_up.dtype, w_down.dtype, comb)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, g, u, wg, wu, wd = ctx.saved_tensors
        orig_shape, xdt, gdt, udt, ddt, comb = ctx.meta
        go = grad_out.reshape(-1, grad_out.shape[-1])
        if not go.is_contiguous():
            go = go.contiguous()
        if go.dtype != wd.dtype:
            go = go.to(wd.dtype)
        da = torch.mm(go, wd)
        need_dw_d = bool(ctx.needs_input_grad[3])
        dg, du = torch.empty_like(g), torch.empty_like(u)
        act = torch.empty_like(g) if need_dw_d else None
        get_mistral4_ptx_ext().glu_strided_bwd_cuda(
            g,
            u,
            da,
            dg,
            du,
            act,
            int(comb.activation),
            float(comb.alpha),
            float(comb.limit),
            bool(comb.clamp_activated),
            bool(comb.up_plus_one),
        )
        del da
        dw_d = (
            (
                torch.mm(go.t(), act, out_dtype=torch.float32)
                if ddt == torch.float32 and go.dtype == torch.bfloat16
                else torch.mm(go.t(), act).to(ddt)
            )
            if need_dw_d
            else None
        )
        del act
        dx = None
        if ctx.needs_input_grad[0]:
            dx2 = torch.mm(dg, wg)
            dx2.addmm_(du, wu)
            dx = (dx2 if dx2.dtype == xdt else dx2.to(xdt)).view(orig_shape)
        dw_g = (
            (
                torch.mm(dg.t(), xc, out_dtype=torch.float32)
                if gdt == torch.float32 and dg.dtype == torch.bfloat16
                else torch.mm(dg.t(), xc).to(gdt)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        dw_u = (
            (
                torch.mm(du.t(), xc, out_dtype=torch.float32)
                if udt == torch.float32 and du.dtype == torch.bfloat16
                else torch.mm(du.t(), xc).to(udt)
            )
            if ctx.needs_input_grad[2]
            else None
        )
        return dx, dw_g, dw_u, dw_d, None, None


class _FusedQAKVProjFn(torch.autograd.Function):
    """Fused ``(q_a_proj(x), kv_a_proj_with_mqa(x))``: fuses ``dx`` via ``addmm_``, FP32 wgrad, RecomputeScope replay."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qa: torch.Tensor,
        b_qa: torch.Tensor | None,
        w_kva: torch.Tensor,
        b_kva: torch.Tensor | None,
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        orig_shape = x.shape
        x2 = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.reshape(-1, orig_shape[-1]).contiguous()
        ac = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        dt = ac if (ac is not None and x2.dtype in (torch.bfloat16, torch.float32)) else x2.dtype
        xc = x2 if x2.dtype == dt else x2.to(dt)
        wq = w_qa if w_qa.dtype == dt else w_qa.to(dt)
        wk = w_kva if w_kva.dtype == dt else w_kva.to(dt)
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None and cached[0].dtype == dt and cached[0].shape[0] == xc.shape[0]:
            qa, kva = cached
        else:
            qa = torch.mm(xc, wq.t())
            if b_qa is not None:
                qa = qa + (b_qa if b_qa.dtype == dt else b_qa.to(dt))
            kva = torch.mm(xc, wk.t())
            if b_kva is not None:
                kva = kva + (b_kva if b_kva.dtype == dt else b_kva.to(dt))
            if replay_info is not None and not replay_info[2]:
                replay_slot_store(
                    replay_info[0], replay_info[1], xc.device, qa.nbytes + kva.nbytes, (qa.detach(), kva.detach())
                )
        ctx.save_for_backward(xc, wq, wk)
        ctx.meta = (
            orig_shape,
            x.dtype,
            w_qa.dtype,
            w_kva.dtype,
            b_qa is not None,
            b_qa.dtype if b_qa is not None else None,
            b_kva is not None,
            b_kva.dtype if b_kva is not None else None,
        )
        return qa.view(*orig_shape[:-1], wq.shape[0]), kva.view(*orig_shape[:-1], wk.shape[0])

    @staticmethod
    def backward(ctx, g_qa: torch.Tensor, g_kva: torch.Tensor):
        xc, wq, wk = ctx.saved_tensors
        orig_shape, xdt, qdt, kdt, hbq, bqdt, hbk, bkdt = ctx.meta
        dt = wq.dtype
        gq = g_qa.reshape(-1, g_qa.shape[-1])
        if not gq.is_contiguous():
            gq = gq.contiguous()
        if gq.dtype != dt:
            gq = gq.to(dt)
        gk = g_kva.reshape(-1, g_kva.shape[-1])
        if not gk.is_contiguous():
            gk = gk.contiguous()
        if gk.dtype != dt:
            gk = gk.to(dt)
        dx = None
        if ctx.needs_input_grad[0]:
            dx2 = torch.mm(gq, wq)
            dx2.addmm_(gk, wk)
            dx = (dx2 if dx2.dtype == xdt else dx2.to(xdt)).view(orig_shape)
        dw_q = (
            (
                torch.mm(gq.t(), xc, out_dtype=torch.float32)
                if qdt == torch.float32 and dt == torch.bfloat16
                else torch.mm(gq.t(), xc).to(qdt)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        db_q = gq.sum(0).to(bqdt) if (hbq and ctx.needs_input_grad[2]) else None
        dw_k = (
            (
                torch.mm(gk.t(), xc, out_dtype=torch.float32)
                if kdt == torch.float32 and dt == torch.bfloat16
                else torch.mm(gk.t(), xc).to(kdt)
            )
            if ctx.needs_input_grad[3]
            else None
        )
        db_k = gk.sum(0).to(bkdt) if (hbk and ctx.needs_input_grad[4]) else None
        return dx, dw_q, db_q, dw_k, db_k, None


def _can_use_fused_glu_mlp(mod: nn.Module, x: torch.Tensor, comb: object) -> bool:
    if not (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and isinstance(comb, GluCombine)
        and get_mistral4_ptx_ext() is not None
    ):
        return False
    gp, up, dp = mod.gate_proj, mod.up_proj, mod.down_proj
    return (
        type(gp) is nn.Linear
        and type(up) is nn.Linear
        and type(dp) is nn.Linear
        and gp.bias is None
        and up.bias is None
        and dp.bias is None
        and not (
            gp._forward_hooks
            or gp._forward_pre_hooks
            or up._forward_hooks
            or up._forward_pre_hooks
            or dp._forward_hooks
            or dp._forward_pre_hooks
        )
        and not (
            hasattr(gp.weight, "_local_tensor")
            or hasattr(up.weight, "_local_tensor")
            or hasattr(dp.weight, "_local_tensor")
        )
    )


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    comb = getattr(self, _GLU_MUL_ATTR)
    if _can_use_fused_glu_mlp(self, x, comb):
        n_tok = x.numel() // max(1, x.shape[-1])
        scope = active_recompute_scope() if replay_enabled_for(n_tok) else None
        ri = None
        if scope is not None:
            slot = scope.slot(self, "glu_mlp")
            if scope.grad_enabled or scope.is_recompute:
                ri = (slot, "act", scope.is_recompute)
        return _FusedGluMLPFn.apply(x, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, comb, ri)
    return self.down_proj(comb(self.gate_proj(x), self.up_proj(x)))


_fa3_func_cls: Any = False


def _get_fa3_func_cls() -> Any:
    global _fa3_func_cls
    if _fa3_func_cls is False:
        try:
            fa3_mod = importlib.import_module("flash_attn_interface")
            _fa3_func_cls = getattr(fa3_mod, "FlashAttnFunc", None)
        except Exception:
            _fa3_func_cls = None
    return _fa3_func_cls


class _ReplayFA3Fn(torch.autograd.Function):
    """Hopper FA3 forward replay delegating backward verbatim to ``flash_attn_interface.FlashAttnFunc.backward``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        deterministic: bool,
        replay_info: tuple[dict, str, bool] | None = None,
    ) -> torch.Tensor:
        fa3_cls = _get_fa3_func_cls()
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None and cached[0].shape == q.shape and cached[0].dtype == q.dtype:
            out, softmax_lse = cached
            ctx.save_for_backward(q, k, v, out, softmax_lse)
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = (-1, -1)
            ctx.attention_chunk = 0
            ctx.softcap = 0.0
            ctx.deterministic = deterministic
            ctx.sm_margin = 0
            return out.view_as(out)
        out, softmax_lse = fa3_cls.forward(
            ctx,
            q,
            k,
            v,
            softmax_scale,
            causal,
            None,
            None,
            None,
            None,
            (-1, -1),
            0,
            0.0,
            1,
            None,
            deterministic,
            0,
            True,
        )
        if replay_info is not None and not replay_info[2]:
            replay_slot_store(
                replay_info[0],
                replay_info[1],
                q.device,
                out.nbytes + softmax_lse.nbytes,
                (out.detach(), softmax_lse.detach()),
            )
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        grads = _get_fa3_func_cls().backward(ctx, dout)
        return grads[0], grads[1], grads[2], None, None, None, None


def _fused_glu_mlp_class(original: type) -> type:
    """``original`` with the toolkit's fused GLU kernel, chosen by probing the instance's ``act_fn``; an activation the
    kernels do not compute falls back to the family's own forward."""

    class _FusedGluMLP(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if getattr(self, _GLU_MUL_ATTR) is None:
                return original.forward(self, x)
            return _fused_glu_forward(self, x)

    return _rebrand(_FusedGluMLP, original, "glu_mlp")


def _patch_mistral4_attention(module: ModuleType) -> None:
    """Fuse Mistral4Attention Q/K/V prep into 1 zero-copy Hopper PTX launch when cache is None."""
    attn_cls = getattr(module, "Mistral4Attention", None)
    all_attn_fns, eager_attn_fn = (
        getattr(module, "ALL_ATTENTION_FUNCTIONS", None),
        getattr(module, "eager_attention_forward", None),
    )
    if (
        not isinstance(attn_cls, type)
        or getattr(attn_cls, "_halo_ptx_mla_patched", False)
        or all_attn_fns is None
        or eager_attn_fn is None
    ):
        return
    orig_forward = attn_cls.forward

    @functools.wraps(orig_forward)
    def ptx_mistral4_attention_forward(
        self, hidden_states, position_embeddings, attention_mask, position_ids, cache=None, **kwargs
    ):
        if (
            cache is None
            and "past_key_values" not in kwargs
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float32)
            and getattr(self, "num_key_value_groups", 1) == 1
            and get_mistral4_ptx_ext() is not None
        ):
            bsz, seqlen = hidden_states.shape[:-1]
            n_tok = bsz * seqlen
            scope = active_recompute_scope() if replay_enabled_for(n_tok) else None
            use_rep = scope is not None
            slot = scope.slot(self, "mla_attn") if use_rep else None
            is_save = use_rep and scope.grad_enabled and not scope.is_recompute
            is_replay = use_rep and scope.is_recompute
            mla_has_cache = bool(is_replay and slot is not None and "mla_qkv" in slot)
            ac_dt = torch.get_autocast_dtype("cuda") if (use_rep and torch.is_autocast_enabled("cuda")) else None
            if self.q_lora_rank is not None:
                if use_rep and can_replay_linear(self.q_a_proj) and can_replay_linear(self.kv_a_proj_with_mqa):
                    qa_ri = (slot, "qakv", is_replay) if (slot is not None and (is_save or is_replay)) else None
                    q_a, kv_a = _FusedQAKVProjFn.apply(
                        hidden_states,
                        self.q_a_proj.weight,
                        self.q_a_proj.bias,
                        self.kv_a_proj_with_mqa.weight,
                        self.kv_a_proj_with_mqa.bias,
                        qa_ri,
                    )
                else:
                    q_a = self.q_a_proj(hidden_states)
                    kv_a = self.kv_a_proj_with_mqa(hidden_states)
                q_an = self.q_a_layernorm(q_a)
                if use_rep and can_replay_linear(self.q_b_proj):
                    q_shape = (bsz, seqlen, self.q_b_proj.out_features // self.qk_head_dim, self.qk_head_dim)
                    q_dt = (
                        ac_dt if (ac_dt is not None and q_an.dtype in (torch.bfloat16, torch.float32)) else q_an.dtype
                    )
                    q_bshd = replay_linear_apply(
                        self.q_b_proj,
                        q_an,
                        make_replay_dummy(q_an, q_shape, q_dt) if mla_has_cache else None,
                        q_shape,
                    )
                else:
                    q_bshd = self.q_b_proj(q_an).view(bsz, seqlen, -1, self.qk_head_dim)
            else:
                q_bshd = self.q_proj(hidden_states).view(bsz, seqlen, -1, self.qk_head_dim)
                kv_a = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(kv_a, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_an = self.kv_a_layernorm(kv_pass)
            kv_head_dim = self.qk_nope_head_dim + self.v_head_dim
            if use_rep and can_replay_linear(self.kv_b_proj):
                kv_shape = (bsz, seqlen, self.kv_b_proj.out_features // kv_head_dim, kv_head_dim)
                kv_dt = (
                    ac_dt if (ac_dt is not None and kv_an.dtype in (torch.bfloat16, torch.float32)) else kv_an.dtype
                )
                kv_bshd = replay_linear_apply(
                    self.kv_b_proj,
                    kv_an,
                    make_replay_dummy(kv_an, kv_shape, kv_dt) if mla_has_cache else None,
                    kv_shape,
                )
            else:
                kv_bshd = self.kv_b_proj(kv_an).view(bsz, seqlen, -1, kv_head_dim)
            if q_bshd.shape[2] == kv_bshd.shape[2]:
                cos, sin = position_embeddings
                attn_impl = getattr(self.config, "_attn_implementation", None)
                cfg = getattr(self, "_halo_mla_cfg", None)
                if cfg is None or cfg[0] != attn_impl:
                    rp = getattr(self.config, "rope_parameters", None) or {}
                    inter = bool(getattr(self.config, "rope_interleave", True))
                    is_flash = attn_impl in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
                    v_pad = self.qk_head_dim if (is_flash and self.v_head_dim < self.qk_head_dim) else self.v_head_dim
                    cfg = (
                        attn_impl,
                        inter,
                        is_flash,
                        v_pad,
                        float(rp.get("llama_4_scaling_beta") or 0.0),
                        float(rp.get("original_max_position_embeddings") or 0.0),
                        all_attn_fns.get_interface(attn_impl, eager_attn_fn),
                    )
                    self._halo_mla_cfg = cfg
                _, inter, is_flash, v_pad, beta, orig_max_pe, attn_fn = cfg
                mla_ri = (slot, "mla_qkv", is_replay) if (slot is not None and (is_save or is_replay)) else None
                q, k, v = ptx_mistral4_mla_prep_qkv(
                    q_bshd,
                    kv_bshd,
                    k_rot,
                    cos,
                    sin,
                    position_ids=position_ids,
                    nope_dim=self.qk_nope_head_dim,
                    rot_dim=self.qk_rope_head_dim,
                    v_dim=self.v_head_dim,
                    v_pad_dim=v_pad,
                    interleaved=inter,
                    deinterleave_out=inter,
                    out_bshd=is_flash,
                    beta=beta,
                    orig_max_pe=orig_max_pe,
                    replay_info=mla_ri,
                )
                if (
                    attn_impl == "flash_attention_3"
                    and attention_mask is None
                    and "cu_seq_lens_q" not in kwargs
                    and "cu_seqlens_q" not in kwargs
                    and (not self.training or self.attention_dropout == 0.0)
                    and getattr(self, "sliding_window", None) is None
                    and not kwargs.get("output_attentions", False)
                    and q.dtype in (torch.bfloat16, torch.float16)
                    and _get_fa3_func_cls() is not None
                ):
                    qb = q.transpose(1, 2)
                    kb = k.transpose(1, 2)
                    vb = v.transpose(1, 2)
                    if not qb.is_contiguous():
                        qb = qb.contiguous()
                    if not kb.is_contiguous():
                        kb = kb.contiguous()
                    if not vb.is_contiguous():
                        vb = vb.contiguous()
                    fa3_ri = (slot, "fa3", is_replay) if (slot is not None and (is_save or is_replay)) else None
                    det_fa = bool(
                        torch.are_deterministic_algorithms_enabled()
                        or os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1"
                    )
                    attn_out = _ReplayFA3Fn.apply(
                        qb,
                        kb,
                        vb,
                        float(self.scaling),
                        bool(getattr(self, "is_causal", True)) and seqlen > 1,
                        det_fa,
                        fa3_ri,
                    )
                    attn_w = None
                else:
                    attn_out, attn_w = attn_fn(
                        self,
                        q,
                        k,
                        v,
                        attention_mask,
                        dropout=0.0 if not self.training else self.attention_dropout,
                        scaling=self.scaling,
                        position_ids=position_ids,
                        **kwargs,
                    )
                if v_pad > self.v_head_dim and attn_out.shape[-1] == v_pad:
                    sp_ri = (slot, "v_unpad", is_replay) if (slot is not None and (is_save or is_replay)) else None
                    attn_out = ptx_slice_pad_last_dim(attn_out, self.v_head_dim, replay_info=sp_ri)
                out_flat = attn_out.reshape(bsz, seqlen, -1)
                out_c = out_flat if out_flat.is_contiguous() else out_flat.contiguous()
                if use_rep and can_replay_linear(self.o_proj):
                    o_dt = (
                        ac_dt
                        if (ac_dt is not None and out_c.dtype in (torch.bfloat16, torch.float32))
                        else out_c.dtype
                    )
                    skip_o = bool(is_replay and getattr(self, "_halo_skip_oproj_out", False))
                    return (
                        replay_linear_apply(
                            self.o_proj,
                            out_c,
                            make_replay_dummy(out_c, (bsz, seqlen, self.o_proj.out_features), o_dt)
                            if skip_o
                            else None,
                        ),
                        attn_w,
                    )
                return self.o_proj(out_c), attn_w
        return orig_forward(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
        )

    patch_layer_forward(attn_cls, ptx_mistral4_attention_forward)
    attn_cls._halo_ptx_mla_patched = True


def _patch_mistral4_decoder_layer(module: ModuleType) -> None:
    """Fuse Mistral4DecoderLayer post-attention add + RMSNorm preserving GradientCheckpointingLayer."""
    layer_cls = getattr(module, "Mistral4DecoderLayer", None)
    if not isinstance(layer_cls, type) or getattr(layer_cls, "_halo_ptx_add_norm_patched", False):
        return
    orig_forward = layer_cls.forward

    @functools.wraps(orig_forward)
    def ptx_mistral4_decoder_layer_forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        residual = hidden_states
        n_tok = hidden_states.numel() // max(1, hidden_states.shape[-1])
        scope = active_recompute_scope() if replay_enabled_for(n_tok) else None
        dec_slot = scope.slot(self, "dec_layer") if scope is not None else None
        is_save = scope is not None and scope.grad_enabled and not scope.is_recompute
        is_replay = scope is not None and scope.is_recompute
        post_replayed = bool(is_replay and dec_slot is not None and "post_norm" in dec_slot)
        self.self_attn._halo_skip_oproj_out = post_replayed
        try:
            hidden_states, _ = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kwargs)
        finally:
            self.self_attn._halo_skip_oproj_out = False
        pn = self.post_attention_layernorm
        if (
            hidden_states.is_cuda
            and residual.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float32)
            and hasattr(pn, "weight")
            and not (pn._forward_hooks or pn._forward_pre_hooks)
            and get_mistral4_ptx_ext() is not None
        ):
            rcfg = getattr(pn, "_halo_rms_cfg", None)
            if rcfg is None:
                rcfg = (
                    _norm_epsilon(pn),
                    float(getattr(pn, "ptx_rms_offset", 0.0)),
                    getattr(pn, "ptx_rms_casting_mode", "llama") == "gemma",
                )
                pn._halo_rms_cfg = rcfg
            pn_ri = (dec_slot, "post_norm", is_replay) if (dec_slot is not None and (is_save or is_replay)) else None
            hidden_states, residual = ptx_fused_add_rmsnorm(
                hidden_states,
                residual,
                pn.weight if getattr(pn, "with_scale", True) else None,
                rcfg[0],
                weight_offset=rcfg[1],
                mul_in_fp32=rcfg[2],
                replay_info=pn_ri,
            )
        else:
            residual = residual + hidden_states
            hidden_states = pn(residual)
        if scope is not None:
            self.mlp._halo_skip_mlp_add = is_replay
            try:
                mlp_out = self.mlp(hidden_states)
            finally:
                self.mlp._halo_skip_mlp_add = False
            return replay_add_apply(residual, mlp_out, is_replay)
        return residual + self.mlp(hidden_states)

    patch_layer_forward(layer_cls, ptx_mistral4_decoder_layer_forward)
    layer_cls._halo_ptx_add_norm_patched = True


def _patch_mistral3_causal_lm() -> None:
    """Install overlapped active-token Hopper PTX FLCE on Mistral3ForConditionalGeneration (Mistral4 tower)."""
    try:
        m3 = importlib.import_module("transformers.models.mistral3.modeling_mistral3")
    except ImportError:
        return
    cls, slice_logits, out_cls = (
        getattr(m3, "Mistral3ForConditionalGeneration", None),
        getattr(m3, "slice_logits_to_keep", None),
        getattr(m3, "Mistral3CausalLMOutputWithPast", None),
    )
    if (
        not isinstance(cls, type)
        or getattr(cls, "_halo_ptx_flce_patched", False)
        or slice_logits is None
        or out_cls is None
    ):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def ptx_mistral3_forward(self, *args, labels=None, logits_to_keep=0, **kwargs):
        shift_labels = kwargs.get("shift_labels")
        if (
            not args
            and getattr(getattr(self.config, "text_config", None), "model_type", None) == "mistral4"
            and self.training
            and (labels is not None or shift_labels is not None)
            and getattr(self.lm_head, "bias", None) is None
            and not (
                kwargs.get("output_logits", False)
                or kwargs.get("return_dict", True) is False
                or kwargs.get("label_smoothing", 0.0)
                or kwargs.get("z_loss", 0.0)
                or "past_key_values" in kwargs
            )
            and torch.cuda.is_available()
            and get_mistral4_ptx_ext() is not None
        ):
            ign = int(kwargs.get("ignore_index", -100))
            eff_lbl = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
            plan = (
                launch_async_active_labels(eff_lbl, self.lm_head.weight.shape[0], ign) if logits_to_keep == 0 else None
            )
            _skip_kw = {
                "shift_labels",
                "num_items_in_batch",
                "ignore_index",
                "return_token_accuracy",
                "label_smoothing",
                "z_loss",
                "output_logits",
                "skip_logits",
            }
            outputs = self.model(**{k: v for k, v in kwargs.items() if k not in _skip_kw})
            hidden_states = slice_logits(outputs[0], logits_to_keep)
            if hidden_states.is_cuda:
                loss, token_acc = causal_lm_ptx_softcap_loss(
                    hidden_states,
                    self.lm_head.weight,
                    labels=labels,
                    shift_labels=shift_labels,
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    ignore_index=ign,
                    return_accuracy=True,
                    active_plan=plan,
                )
                ck = "past_key_values" if hasattr(outputs, "past_key_values") else "cache"
                out = out_cls(
                    loss=loss,
                    logits=None,
                    **{ck: getattr(outputs, ck, None)},
                    hidden_states=outputs.hidden_states,
                    attentions=outputs.attentions,
                    image_outputs=getattr(outputs, "image_outputs", None),
                )
                out.token_accuracy = token_acc
                return out
        return orig_forward(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

    patch_layer_forward(cls, ptx_mistral3_forward)
    cls._halo_ptx_flce_patched = True


def apply_fused_modules(module: ModuleType, spec: LigerFamilySpec, flags: dict) -> list[str]:
    """Swap every role the spec fills and the flags enable; idempotent, returns the roles patched."""
    patched: list[str] = []

    if flags.get("rms_norm") and (spec.rms_norm or spec.gated_rms_norm):
        for name in spec.rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "rms_norm":
                setattr(module, name, _rms_norm_class(original, spec))
        for name in spec.gated_rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "gated_rms_norm":
                setattr(module, name, _fused_gated_rms_norm_class(original))
        patched.append(f"RMSNorm({', '.join(spec.rms_norm + spec.gated_rms_norm)})")

    if _glu_flag_on(flags) and spec.glu_mlp:
        for name in spec.glu_mlp:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "glu_mlp":
                setattr(module, name, _fused_glu_mlp_class(original))
        patched.append(f"GLU({', '.join(spec.glu_mlp)})")

    # Only where the spec declares the rotary is Liger's; under delegation the role is upstream's.
    if flags.get("rope") and spec.rope:
        module.apply_rotary_pos_emb = liger_rotary_pos_emb
        patched.append("RoPE")
    elif "mistral4" in spec.model_types:
        get_mistral4_ptx_ext()
        _patch_mistral4_attention(module)
        if flags.get("rms_norm"):
            _patch_mistral4_decoder_layer(module)
        if flags.get("cross_entropy") or flags.get("fused_linear_cross_entropy"):
            _patch_mistral3_causal_lm()
        patched.append("PTXMistral4MLA+AddRMSNorm")

    install_lce = flags.get("fused_linear_cross_entropy") or (
        "mistral4" in spec.model_types and flags.get("cross_entropy")
    )
    if install_lce and spec.causal_lm:
        lce_forward = build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits)
        for name in spec.causal_lm:
            patch_layer_forward(_named_class(module, name, spec), lce_forward)
        patched.append(f"FusedLinearCrossEntropy({', '.join(spec.causal_lm)})")

    return patched


def _bind_forward(module: nn.Module, forward: Callable) -> None:
    """Install the module-level ``forward`` on one instance as a partial, which pickles the function by
    reference where a bound method would unpickle to the class's own ``forward``."""
    module.forward = functools.partial(forward, module)


def apply_fused_modules_to_model(model, spec: LigerFamilySpec, flags: dict) -> None:
    """Apply the same roles to a built model, matched by class name. Every module binding survives
    ``torch.save``/``torch.load``; the fused-loss head's does not."""
    if flags.get("rms_norm"):
        for module in model.modules():
            name = type(module).__name__
            if name in spec.rms_norm:
                if spec.rms_norm_kernel == "ptx" or "mistral4" in spec.model_types:
                    module.ptx_rms_offset = spec.rms_norm_offset
                    module.ptx_rms_casting_mode = spec.rms_norm_casting_mode
                    _bind_forward(module, ptx_rms_norm_forward)
                elif spec.rms_norm_kernel == "native":
                    module.native_rms_casting_mode = spec.rms_norm_casting_mode
                    _bind_forward(module, native_rms_norm_forward)
                else:
                    _configure_liger_rms_norm(
                        module, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode
                    )
                    _bind_forward(module, LigerRMSNorm.forward)
            elif name in spec.gated_rms_norm and getattr(type(module), _PATCHED_MARKER, None) != "gated_rms_norm":
                _bridge_gated_norm(module)
                _bind_forward(module, fused_gated_rms_norm_forward)
    if _glu_flag_on(flags):
        for module in model.modules():
            if type(module).__name__ not in spec.glu_mlp:
                continue
            # The class swap already fuses this module unless something (upstream's instance patch)
            # bound a forward over it; re-binding puts the toolkit's patch last.
            if getattr(type(module), _PATCHED_MARKER, None) == "glu_mlp" and "forward" not in module.__dict__:
                continue
            fused_mul = getattr(module, _GLU_MUL_ATTR, None) or resolve_fused_glu_mul(getattr(module, "act_fn", None))
            if fused_mul is not None:
                setattr(module, _GLU_MUL_ATTR, fused_mul)
                _bind_forward(module, _fused_glu_forward)
    if flags.get("fused_linear_cross_entropy") and type(model).__name__ in spec.causal_lm:
        # A bound method, not `_bind_forward`: the closure cannot be pickled by reference anyway, and
        # `_liger_fused_head_installed` detects the head by the function's module, which a partial hides.
        model.forward = MethodType(build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits), model)
