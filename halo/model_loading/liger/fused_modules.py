"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable
from types import MethodType, ModuleType

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels import sm90_ptx_norms_and_loss as _g4
from halo.kernels.fused_glu import is_gelu_tanh_activation, is_silu_activation, resolve_fused_glu_mul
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
    """``x * rsqrt(mean(x²) + eps) * w`` through Hopper sm_90a PTX RMSNorm on CUDA, else torch's fused kernel."""
    weight, eps = (self.weight if getattr(self, "with_scale", True) else None), _norm_epsilon(self)
    if hidden_states.is_cuda and (weight is None or weight.dtype == hidden_states.dtype) and _g4.get_core_ptx_ext():
        return _g4.ptx_rmsnorm(hidden_states, weight, eps, mul_in_fp32=(self.native_rms_casting_mode == "gemma"))
    shape = (hidden_states.shape[-1],)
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


def _rms_norm_class(original: type, spec: LigerFamilySpec) -> type:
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


def _ptx_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _g4.ptx_fused_glu_act(gate, up, _g4.GLU_ACT_SWIGLU)


def _ptx_gelu_tanh_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _g4.ptx_fused_glu_act(gate, up, _g4.GLU_ACT_GEGLU)


def _resolve_ptx_or_fused_glu_mul(act_fn: object) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
    if is_silu_activation(act_fn):
        return _ptx_silu_mul
    if is_gelu_tanh_activation(act_fn):
        return _ptx_gelu_tanh_mul
    return resolve_fused_glu_mul(act_fn)


class _ReplayLinearFn(torch.autograd.Function):
    """Replays a Pass-1 nn.Linear output in Pass-2 GC recompute with exact dx/dw/db backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, y_cached: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.has_bias = b is not None
        return y_cached.view_as(y_cached)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w = ctx.saved_tensors
        nx, nw, nb = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        go = grad_out.to(w.dtype)
        dx = torch.matmul(go, w) if nx else None
        dw = torch.matmul(go.reshape(-1, go.shape[-1]).t(), x.reshape(-1, x.shape[-1]).to(go.dtype)) if nw else None
        db = go.reshape(-1, go.shape[-1]).sum(dim=0) if (ctx.has_bias and nb) else None
        return dx, dw, db, None


def _replay_linear(mod: nn.Module, x: torch.Tensor, name: str) -> torch.Tensor:
    """Plain nn.Linear with selective RecomputeScope.slot() GEMM replay (O(1) zero-mutex _ReplayLease)."""
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled or type(mod) is not nn.Linear:
        return mod(x)
    slot = scope.slot(mod, name)
    w, b = mod.weight, mod.bias
    eligible = (
        x.is_cuda
        and x.dtype == w.dtype == torch.bfloat16
        and (b is None or b.dtype == w.dtype)
        and not hasattr(w, "_local_tensor")
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not mod._backward_hooks
        and not mod._backward_pre_hooks
    )
    if not eligible:
        return mod(x)
    if scope.is_recompute and "y" in slot:
        y = slot.pop("y")
        _g4.release_replay_lease(slot, "_lin_lease")
    else:
        with torch.no_grad():
            y = torch.nn.functional.linear(x, w, b)
        n_tok = x.numel() // max(1, x.shape[-1])
        if (
            not scope.is_recompute
            and n_tok <= 4096
            and _g4.try_acquire_replay_lease(x.device, y.numel() * y.element_size(), 0.72, slot, "_lin_lease")
        ):
            slot["y"] = y.detach()
    return _ReplayLinearFn.apply(x, w, b, y)


class _FusedSharedInputLinearFn(torch.autograd.Function):
    """2- or 3-way biasless BF16 linear projections sharing `x`; fuses backward `dx` via cuBLAS `addmm` (beta=1)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor | None):
        ishape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        y1 = torch.mm(x2, w1.t()).view(*ishape, w1.shape[0])
        y2 = torch.mm(x2, w2.t()).view(*ishape, w2.shape[0])
        y3 = torch.mm(x2, w3.t()).view(*ishape, w3.shape[0]) if w3 is not None else x.new_empty(0)
        ctx.save_for_backward(x2, w1, w2, w3)
        ctx.ishape = ishape
        return y1, y2, y3

    @staticmethod
    def backward(ctx, g1: torch.Tensor, g2: torch.Tensor, g3: torch.Tensor):
        x2, w1, w2, w3 = ctx.saved_tensors
        g1_2 = g1.to(w1.dtype).reshape(-1, g1.shape[-1])
        g2_2 = g2.to(w2.dtype).reshape(-1, g2.shape[-1])
        g3_2 = g3.to(w3.dtype).reshape(-1, g3.shape[-1]) if w3 is not None else None
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(g1_2, w1)
            dx = torch.addmm(dx, g2_2, w2)
            if g3_2 is not None:
                dx = torch.addmm(dx, g3_2, w3)
            dx = dx.view(*ctx.ishape, -1)
        dw1 = torch.mm(g1_2.t(), x2) if ctx.needs_input_grad[1] else None
        dw2 = torch.mm(g2_2.t(), x2) if ctx.needs_input_grad[2] else None
        dw3 = torch.mm(g3_2.t(), x2) if (w3 is not None and ctx.needs_input_grad[3]) else None
        return dx, dw1, dw2, dw3


def _can_fuse_shared_linears(x: torch.Tensor, *mods: nn.Module | None) -> bool:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and torch.is_grad_enabled() and active_recompute_scope() is None):
        return False
    for m in mods:
        if m is None:
            continue
        if (
            type(m) is not nn.Linear
            or m.bias is not None
            or m.weight.dtype != torch.bfloat16
            or hasattr(m.weight, "_local_tensor")
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
        ):
            return False
    return True


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    if _can_fuse_shared_linears(x, self.gate_proj, self.up_proj):
        g, u, _ = _FusedSharedInputLinearFn.apply(x, self.gate_proj.weight, self.up_proj.weight, None)
    else:
        g = _replay_linear(self.gate_proj, x, "glu_g")
        u = _replay_linear(self.up_proj, x, "glu_u")
    return _replay_linear(self.down_proj, getattr(self, _GLU_MUL_ATTR)(g, u), "glu_d")


def _fused_glu_mlp_class(original: type) -> type:
    """``original`` with the toolkit's fused GLU kernel, chosen by probing the instance's ``act_fn``; an activation the
    kernels do not compute falls back to the family's own forward."""

    class _FusedGluMLP(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, _GLU_MUL_ATTR, _resolve_ptx_or_fused_glu_mul(getattr(self, "act_fn", None)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if getattr(self, _GLU_MUL_ATTR) is None:
                return original.forward(self, x)
            return _fused_glu_forward(self, x)

    return _rebrand(_FusedGluMLP, original, "glu_mlp")


_PTX_GEMMA4_HEAD_MARKER = "_halo_ptx_gemma4_head"
_GEMMA4_HEAD_DROP_KWARGS = frozenset(
    "labels shift_labels logits_to_keep num_items_in_batch skip_logits return_token_accuracy use_token_scaling".split()
)
_G4_BAD_HEAD_KEYS = ("pixel_values", "input_features", "use_token_scaling")
_G4_OUT_ATTRS = ("past_key_values", "hidden_states", "attentions", "image_hidden_states", "audio_hidden_states")


def _no_hooks_or_dtensor(mods: tuple, weights: tuple) -> bool:
    return all(not m._forward_hooks for m in mods) and all(
        w is None or not hasattr(w, "_local_tensor") for w in weights
    )


def _build_gemma4_ptx_head_forward(orig_fwd: Callable, output_cls: type) -> Callable:
    """Wrap Gemma-4 CausalLM/ConditionalGeneration with async active-token compaction + sm_90a PTX softcap CE."""
    sig, valid_out = inspect.signature(orig_fwd), frozenset(f.name for f in dataclasses.fields(output_cls))

    @functools.wraps(orig_fwd)
    def gemma4_ptx_head_forward(self, *args, **kwargs):
        params: dict = {}
        for pname, pval in sig.bind_partial(self, *args, **kwargs).arguments.items():
            if pname != "self":
                if sig.parameters[pname].kind is inspect.Parameter.VAR_KEYWORD:
                    params.update(pval)
                else:
                    params[pname] = pval
        y, sy, sk = params.get("labels"), params.get("shift_labels"), params.get("skip_logits")
        fuse = (y is not None or sy is not None) and (sk is True or (sk is None and self.training))
        ltk, head = params.get("logits_to_keep", 0), getattr(self, "lm_head", None)
        head_ok = isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward and head.bias is None
        head_ok = head_ok and head.weight.is_cuda and not hasattr(head.weight, "_local_tensor")
        if not (fuse and type(ltk) is int and ltk == 0 and head_ok and _g4.get_core_ptx_ext()) or any(
            params.get(k) for k in _G4_BAD_HEAD_KEYS
        ):
            return orig_fwd(self, *args, **kwargs)
        tcfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        vsz = getattr(tcfg, "vocab_size", None)
        if vsz is not None and head.weight.shape[0] != int(vsz):
            return orig_fwd(self, *args, **kwargs)
        act_h = _g4.launch_async_active_labels(y, sy, int(vsz or head.weight.shape[0]))
        outs = self.model(**{k: v for k, v in params.items() if k not in _GEMMA4_HEAD_DROP_KWARGS})
        ret_acc = bool(params.get("return_token_accuracy"))
        res = _g4.causal_lm_ptx_softcap_loss(
            outs[0],
            head.weight,
            labels=y,
            shift_labels=sy,
            active_indices=_g4.finish_async_active_labels(act_h),
            num_items_in_batch=params.get("num_items_in_batch"),
            softcap=getattr(tcfg, "final_logit_softcapping", None),
            return_accuracy=ret_acc,
        )
        loss, acc = res if ret_acc else (res, None)
        out = output_cls(
            loss=loss, logits=None, **{a: getattr(outs, a, None) for a in _G4_OUT_ATTRS if a in valid_out}
        )
        if acc is not None:
            out.token_accuracy = acc
        return out

    setattr(gemma4_ptx_head_forward, _PTX_GEMMA4_HEAD_MARKER, True)
    return gemma4_ptx_head_forward


def _patch_gemma4_ptx_heads(module: ModuleType) -> list[str]:
    """Install active-token PTX softcap LM head on Gemma4ForConditionalGeneration and Gemma4ForCausalLM."""
    patched_names: list[str] = []
    for cname, oname in (
        ("Gemma4ForConditionalGeneration", "Gemma4CausalLMOutputWithPast"),
        ("Gemma4ForCausalLM", "CausalLMOutputWithPast"),
    ):
        cls = getattr(module, cname, None)
        if isinstance(cls, type) and not getattr(cls.forward, _PTX_GEMMA4_HEAD_MARKER, False):
            patch_layer_forward(
                cls,
                _build_gemma4_ptx_head_forward(cls.forward, getattr(module, oname, None) or CausalLMOutputWithPast),
            )
            patched_names.append(cname)
    return patched_names


def _patch_gemma4_ptx_attention(module: ModuleType) -> bool:
    """Fuse Q/K/V RMSNorm + RoPE + BSHD->BHSD contiguous transpose inside Gemma4TextAttention."""
    cls, all_attn = getattr(module, "Gemma4TextAttention", None), getattr(module, "ALL_ATTENTION_FUNCTIONS", None)
    eager_fn = getattr(module, "eager_attention_forward", None)
    if not isinstance(cls, type) or all_attn is None or getattr(cls.forward, "_halo_ptx_gemma4_attn", False):
        return False
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def gemma4_ptx_attn_forward(
        self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs
    ):
        h = hidden_states
        cos, sin = position_embeddings
        d = self.head_dim
        cs_ok = (
            cos.is_cuda
            and sin.is_cuda
            and cos.ndim == 3
            and cos.shape == sin.shape
            and not cos.requires_grad
            and not sin.requires_grad
            and cos.shape[0] in (1, h.shape[0])
            and cos.shape[1] == h.shape[1]
            and cos.shape[2] == d
        )
        ok = (
            not self.is_kv_shared_layer
            and cache is None
            and cs_ok
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and d in (128, 256, 512)
            and _no_hooks_or_dtensor((self.q_norm, self.k_norm, self.v_norm), ())
            and bool(_g4.get_core_ptx_ext())
        )
        if not ok:
            return orig_fwd(self, h, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs)
        ishape = h.shape[:-1]
        if _can_fuse_shared_linears(h, self.q_proj, self.k_proj, self.v_proj):
            q_o, k_o, v_o = _FusedSharedInputLinearFn.apply(
                h, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight if self.v_proj is not None else None
            )
            q_raw, k_raw = q_o.view(*ishape, -1, d), k_o.view(*ishape, -1, d)
            v_raw = v_o.view(*ishape, -1, d) if self.v_proj is not None else None
        else:
            q_raw = _replay_linear(self.q_proj, h, "attn_q").view(*ishape, -1, d)
            k_raw = _replay_linear(self.k_proj, h, "attn_k").view(*ishape, -1, d)
            v_raw = _replay_linear(self.v_proj, h, "attn_v").view(*ishape, -1, d) if self.v_proj is not None else None
        qw, kw, vw = (
            m.weight if getattr(m, "with_scale", True) else None for m in (self.q_norm, self.k_norm, self.v_norm)
        )
        if (
            q_raw.dtype != torch.bfloat16
            or k_raw.dtype != torch.bfloat16
            or (v_raw is not None and v_raw.dtype != torch.bfloat16)
            or (v_raw is None and vw is not None and vw.requires_grad)
            or not _no_hooks_or_dtensor((), (qw, kw))
        ):
            return orig_fwd(self, h, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs)
        eps = (_norm_epsilon(self.q_norm), _norm_epsilon(self.k_norm), _norm_epsilon(self.v_norm))
        q_s, k_s, v_s = _g4.ptx_qkv_norm_rope_bshd_to_bhsd(q_raw, k_raw, v_raw, qw, kw, vw, cos, sin, *eps)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = k_s, v_s
        iface = all_attn.get_interface(self.config._attn_implementation, eager_fn)
        out, w = iface(
            self,
            q_s,
            k_s,
            v_s,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return _replay_linear(self.o_proj, out.reshape(*ishape, -1), "attn_o"), w

    gemma4_ptx_attn_forward._halo_ptx_gemma4_attn = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_attn_forward)
    return True


def _patch_gemma4_ptx_router(module: ModuleType) -> bool:
    """Replace softmax+topk+renorm+per_expert_scale in Gemma4TextRouter with 1-warp PTX router."""
    cls = getattr(module, "Gemma4TextRouter", None)
    if not isinstance(cls, type) or getattr(cls.forward, "_halo_ptx_gemma4_router", False):
        return False
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def gemma4_ptx_router_forward(self, hidden_states: torch.Tensor):
        h = hidden_states
        if (
            not h.is_cuda
            or int(self.config.num_experts) > 256
            or hasattr(self.per_expert_scale, "_local_tensor")
            or not _g4.get_core_ptx_ext()
        ):
            return orig_fwd(self, h)
        w, idx = _g4.ptx_moe_router_softmax_topk(
            self.proj(self.norm(h) * self.scale * self.scalar_root_size),
            int(self.config.top_k_experts),
            self.per_expert_scale,
        )
        return None, w, idx

    gemma4_ptx_router_forward._halo_ptx_gemma4_router = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_router_forward)
    return True


def _patch_gemma4_ptx_decoder_layer(module: ModuleType) -> bool:
    """Fuse Gemma4TextDecoderLayer post_attn_norm+res+triple_pre_norm and add2+post_ffn_norm+res+layer_scalar."""
    cls = getattr(module, "Gemma4TextDecoderLayer", None)
    if not isinstance(cls, type) or getattr(cls.forward, "_halo_ptx_gemma4_decoder", False):
        return False
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def gemma4_ptx_decoder_forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        h = hidden_states
        dim, rs, ls = (
            h.shape[-1],
            (getattr(self.router, "scalar_root_size", None) if self.enable_moe_block else None),
            getattr(self, "layer_scalar", None),
        )
        n_post, n_pre1, n_pre2 = (
            self.post_attention_layernorm,
            self.pre_feedforward_layernorm,
            self.pre_feedforward_layernorm_2,
        )
        n_pff, n_pff1, n_pff2 = (
            self.post_feedforward_layernorm,
            self.post_feedforward_layernorm_1,
            self.post_feedforward_layernorm_2,
        )
        sc_ok = (not isinstance(rs, torch.Tensor) or rs.is_cuda) and (not isinstance(ls, torch.Tensor) or ls.is_cuda)
        ok = (
            self.enable_moe_block
            and not self.hidden_size_per_layer_input
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and (dim % 8) == 0
            and dim <= 4096
            and int(self.router.config.num_experts) <= 256
            and sc_ok
            and getattr(n_pff1, "with_scale", True)
            and getattr(n_pff2, "with_scale", True)
            and _no_hooks_or_dtensor(
                (n_post, n_pre1, n_pre2, n_pff, n_pff1, n_pff2, self.router),
                (n_post.weight, n_pff1.weight, n_pff2.weight, self.router.scale, self.router.per_expert_scale),
            )
            and _norm_epsilon(n_pre1) == _norm_epsilon(n_pre2) == _norm_epsilon(self.router.norm)
            and bool(_g4.get_core_ptx_ext())
        )
        if not ok:
            return orig_fwd(
                self,
                h,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        attn_out, _ = self.self_attn(
            hidden_states=self.input_layernorm(h),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        rt = rs if isinstance(rs, torch.Tensor) else None
        res, mlp_in, rtr_in, moe_in = _g4.ptx_gemma4_post_attn_triple_norm(
            attn_out,
            h,
            n_post.weight,
            n_pre1.weight,
            self.router.scale,
            n_pre2.weight,
            rt,
            1.0 if rt is not None else float(rs),
            _norm_epsilon(n_post),
            _norm_epsilon(n_pre1),
        )
        tw, ti = _g4.ptx_moe_router_softmax_topk(
            self.router.proj(rtr_in), int(self.router.config.top_k_experts), self.router.per_expert_scale
        )
        if (ovl := getattr(self.experts, "forward_with_sibling_mlp", None)) is not None:
            h1_raw, h2_raw = ovl(moe_in, ti, tw, lambda: self.mlp(mlp_in))
            h2_raw = h2_raw.reshape(res.shape)
        else:
            h1_raw = self.mlp(mlp_in)
            h2_raw = self.experts(moe_in, ti, tw).reshape(res.shape)
        lt = ls if isinstance(ls, torch.Tensor) else None
        return _g4.ptx_gemma4_add2_post_norm_res_scale(
            h1_raw,
            h2_raw,
            res,
            n_pff1.weight,
            n_pff2.weight,
            n_pff.weight,
            lt,
            _norm_epsilon(n_pff1),
            _norm_epsilon(n_pff2),
            _norm_epsilon(n_pff),
        )

    gemma4_ptx_decoder_forward._halo_ptx_gemma4_decoder = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_decoder_forward)
    return True


def _patch_gemma4_ptx_experts(module: ModuleType) -> bool:
    """Replace non-EP Gemma4TextExperts with SonicMoE sm_90a PTX + Tier-2 RecomputeScope replay."""
    cls = getattr(module, "Gemma4TextExperts", None)
    if not isinstance(cls, type) or getattr(cls.forward, "_halo_ptx_gemma4_experts", False):
        return False
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def gemma4_ptx_experts_forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        h = hidden_states
        w_gu, w_dn = getattr(self, "gate_up_proj", None), getattr(self, "down_proj", None)
        act_fn = getattr(self, "act_fn", None)
        act_kind = (
            _g4.GLU_ACT_GEGLU
            if is_gelu_tanh_activation(act_fn)
            else (_g4.GLU_ACT_SWIGLU if is_silu_activation(act_fn) else -1)
        )
        ok = (
            act_kind >= 0
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and h.ndim == 2
            and h.shape[0] > 0
            and top_k_index.is_cuda
            and top_k_index.ndim == 2
            and top_k_weights.shape == top_k_index.shape
            and top_k_index.shape[0] == h.shape[0]
            and isinstance(w_gu, torch.Tensor)
            and isinstance(w_dn, torch.Tensor)
            and w_gu.ndim == 3
            and w_dn.ndim == 3
            and w_gu.dtype == w_dn.dtype == torch.bfloat16
            and w_gu.shape[0] == w_dn.shape[0] <= 256
            and w_gu.shape[2] == h.shape[1]
            and w_dn.shape[1] == h.shape[1]
            and w_gu.shape[1] == 2 * w_dn.shape[2]
            and (w_gu.shape[1] % 16) == 0
            and (w_gu.shape[2] % 16) == 0
            and (w_dn.shape[2] % 8) == 0
            and _no_hooks_or_dtensor((self,), (w_gu, w_dn))
            and not self._backward_hooks
            and not self._backward_pre_hooks
            and bool(_g4.get_core_ptx_ext())
        )
        if not ok:
            return orig_fwd(self, h, top_k_index, top_k_weights)
        scope = active_recompute_scope()
        use_slot = scope is not None and scope.grad_enabled
        rslot = scope.slot(self, "g4_experts") if use_slot else None
        is_rec = bool(scope is not None and scope.is_recompute)
        moe_bytes = top_k_index.numel() * (w_gu.shape[1] + h.shape[1]) * 2
        can_cache = bool(
            rslot is not None
            and not is_rec
            and h.shape[0] <= 4096
            and _g4.try_acquire_replay_lease(h.device, moe_bytes, 0.72, rslot, "_moe_lease")
        )
        out = _g4.ptx_gemma4_experts(
            h,
            top_k_index,
            top_k_weights,
            w_gu,
            w_dn,
            act_kind,
            replay_slot=rslot,
            is_recompute=is_rec,
            can_cache=can_cache,
        )
        if is_rec:
            _g4.release_replay_lease(rslot, "_moe_lease")
        return out

    gemma4_ptx_experts_forward._halo_ptx_gemma4_experts = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_experts_forward)
    return True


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

    if flags.get("fused_linear_cross_entropy") and spec.causal_lm:
        lce_forward = build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits)
        for name in spec.causal_lm:
            patch_layer_forward(_named_class(module, name, spec), lce_forward)
        patched.append(f"FusedLinearCrossEntropy({', '.join(spec.causal_lm)})")

    if module.__name__ == "transformers.models.gemma4.modeling_gemma4":
        if flags.get("cross_entropy") or flags.get("fused_linear_cross_entropy"):
            g4_heads = _patch_gemma4_ptx_heads(module)
            if g4_heads:
                patched.append(f"PTXSoftcapCE({', '.join(g4_heads)})")
        if _patch_gemma4_ptx_attention(module):
            patched.append("PTXQKVNormRoPE(Gemma4)")
        if _patch_gemma4_ptx_router(module):
            patched.append("PTXRouter(Gemma4)")
        if _patch_gemma4_ptx_decoder_layer(module):
            patched.append("PTXDecoderLayer(Gemma4)")
        if _patch_gemma4_ptx_experts(module):
            patched.append("PTXExperts(Gemma4)")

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
                if spec.rms_norm_kernel == "native":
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
            fused_mul = getattr(module, _GLU_MUL_ATTR, None) or _resolve_ptx_or_fused_glu_mul(
                getattr(module, "act_fn", None)
            )
            if fused_mul is not None:
                setattr(module, _GLU_MUL_ATTR, fused_mul)
                _bind_forward(module, _fused_glu_forward)
    if flags.get("fused_linear_cross_entropy") and type(model).__name__ in spec.causal_lm:
        # A bound method, not `_bind_forward`: the closure cannot be pickled by reference anyway, and
        # `_liger_fused_head_installed` detects the head by the function's module, which a partial hides.
        model.forward = MethodType(build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits), model)
