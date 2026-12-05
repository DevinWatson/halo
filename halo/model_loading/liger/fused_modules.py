"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable
from types import MethodType, ModuleType
from typing import Any

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels import sm90_ptx_norms_and_loss as _g4
from halo.kernels.fused_glu import is_gelu_tanh_activation, is_silu_activation, resolve_fused_glu_mul
from halo.kernels.gemma4_sm90_ptx_flash import get_sm90_ptx_extension
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LigerFamilySpec
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup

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
    """``x * rsqrt(mean(x²) + eps) * w`` through torch's fused kernel, which keeps the weight multiply in fp32
    whenever the weight is fp32 and avoids Liger's per-row graph breaks."""
    weight, eps = (self.weight if getattr(self, "with_scale", True) else None), _norm_epsilon(self)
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


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    if hasattr(self, "gate_up_proj"):
        gu = self.gate_up_proj(x)
        mul_fn = getattr(self, _GLU_MUL_ATTR)
        if mul_fn is _ptx_silu_mul:
            return self.down_proj(_g4.ptx_fused_packed_glu_act(gu, _g4.GLU_ACT_SWIGLU))
        if mul_fn is _ptx_gelu_tanh_mul:
            return self.down_proj(_g4.ptx_fused_packed_glu_act(gu, _g4.GLU_ACT_GEGLU))
        g, u = gu.split(self._halo_mlp_dims, dim=-1)
        return self.down_proj(mul_fn(g, u))
    g = self.gate_proj(x)
    u = self.up_proj(x)
    return self.down_proj(getattr(self, _GLU_MUL_ATTR)(g, u))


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
    {
        "labels",
        "shift_labels",
        "logits_to_keep",
        "num_items_in_batch",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
    }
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
            out["token_accuracy"] = acc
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


def _module_has_hooks(m: nn.Module) -> bool:
    return bool(m._forward_pre_hooks or m._forward_hooks or m._backward_hooks or m._backward_pre_hooks)


def _make_pack_state_dict_hook(packed_attr: str, dims_attr: str, names_attr: str) -> Callable:
    def _hook(module, state_dict, prefix, _local_metadata) -> None:
        dims = getattr(module, dims_attr, None)
        names = getattr(module, names_attr, None)
        if dims is None or names is None:
            return
        for suffix in ("weight", "bias"):
            k = f"{prefix}{packed_attr}.{suffix}"
            if k not in state_dict:
                continue
            t = state_dict.pop(k)
            if hasattr(t, "_local_tensor"):
                dim0_sharded = any(
                    getattr(p, "is_shard", lambda: False)() and getattr(p, "dim", None) == 0
                    for p in getattr(t, "placements", ())
                )
                src_t = t.full_tensor() if dim0_sharded else t
                parts = [x.clone() for x in src_t.split(dims, dim=0)]
            else:
                parts = [x.clone() for x in t.split(dims, dim=0)]
            for sub_name, part in zip(names, parts, strict=True):
                state_dict[f"{prefix}{sub_name}.{suffix}"] = part

    return _hook


def _make_pack_load_pre_hook(packed_attr: str, names: tuple[str, ...]) -> Callable:
    def _pre_hook(state_dict, prefix, *_args) -> None:
        for suffix in ("weight", "bias"):
            keys = tuple(f"{prefix}{n}.{suffix}" for n in names)
            if all(k in state_dict for k in keys):
                state_dict[f"{prefix}{packed_attr}.{suffix}"] = torch.cat([state_dict.pop(k) for k in keys], dim=0)

    return _pre_hook


def _sync_packed_optimizer(
    optimizer: Any, replaced: list[tuple[tuple[nn.Parameter, ...], nn.Parameter, str, str]]
) -> None:
    if optimizer is None or not replaced:
        return
    by_first = {id(olds[0]): (new_p, old_pfx, new_pfx) for olds, new_p, old_pfx, new_pfx in replaced}
    drop_ids = {id(p) for olds, *_ in replaced for p in olds[1:]}
    for group in getattr(optimizer, "param_groups", ()):
        params = group.get("params")
        if not isinstance(params, list):
            continue
        names = group.get("param_names")
        has_names = isinstance(names, list) and len(names) == len(params)
        new_params, new_names, changed = [], [], False
        for i, p in enumerate(params):
            pid = id(p)
            if pid in drop_ids:
                changed = True
                continue
            if pid in by_first:
                new_p, old_pfx, new_pfx = by_first[pid]
                new_params.append(new_p)
                if has_names:
                    new_names.append(names[i].replace(old_pfx, new_pfx))
                changed = True
            else:
                new_params.append(p)
                if has_names:
                    new_names.append(names[i])
        if changed:
            group["params"] = new_params
            if has_names:
                group["param_names"] = new_names


def pack_gemma4_linears(model: nn.Module, *, optimizer: Any = None, allow_cpu: bool = False) -> int:
    """Pack Gemma-4 ``(q_proj, k_proj[, v_proj])`` and dense ``(gate_proj, up_proj)`` before FSDP2/optimizer."""
    if not allow_cpu and (not any(p.is_cuda for p in model.parameters()) or _g4.get_core_ptx_ext() is None):
        return 0
    opt_state = getattr(optimizer, "state", {}) if optimizer is not None else {}
    packed, replaced = 0, []
    for m in model.modules():
        cls_name = type(m).__name__
        if (
            cls_name == "Gemma4TextAttention"
            and not hasattr(m, "qkv_proj")
            and not getattr(m, "is_kv_shared_layer", False)
            and getattr(type(m).forward, "_halo_ptx_gemma4_attn", False)
        ):
            has_v = getattr(m, "v_proj", None) is not None
            names = ("q_proj", "k_proj", "v_proj") if has_v else ("q_proj", "k_proj")
            if not all(hasattr(m, a) for a in names):
                continue
            projs = tuple(getattr(m, a) for a in names)
            if not all(
                type(p) is nn.Linear and not _module_has_hooks(p) and not hasattr(p.weight, "_local_tensor")
                for p in projs
            ):
                continue
            p0 = projs[0]
            has_bias = p0.bias is not None
            old_ps = tuple(p.weight for p in projs) + (tuple(p.bias for p in projs) if has_bias else ())
            if opt_state and any(opt_state.get(p) for p in old_ps if p is not None):
                continue
            if any(
                p.in_features != p0.in_features
                or (p.bias is not None) != has_bias
                or p.weight.dtype != p0.weight.dtype
                or p.weight.device != p0.weight.device
                or p.weight.requires_grad != p0.weight.requires_grad
                for p in projs[1:]
            ):
                continue
            dims = tuple(p.out_features for p in projs)
            qkv = nn.Linear(p0.in_features, sum(dims), bias=has_bias, device=p0.weight.device, dtype=p0.weight.dtype)
            with torch.no_grad():
                qkv.weight.copy_(torch.cat([p.weight.data for p in projs], dim=0))
                if has_bias and qkv.bias is not None:
                    qkv.bias.copy_(torch.cat([p.bias.data for p in projs], dim=0))
            qkv.weight.requires_grad_(p0.weight.requires_grad)
            if has_bias and qkv.bias is not None:
                qkv.bias.requires_grad_(p0.bias.requires_grad)
            replaced.append((tuple(p.weight for p in projs), qkv.weight, "q_proj.", "qkv_proj."))
            if has_bias and qkv.bias is not None:
                replaced.append((tuple(p.bias for p in projs), qkv.bias, "q_proj.", "qkv_proj."))
            m._halo_qkv_dims = dims
            m._halo_qkv_names = names
            m.qkv_proj = qkv
            for a in names:
                delattr(m, a)
            m._register_state_dict_hook(_make_pack_state_dict_hook("qkv_proj", "_halo_qkv_dims", "_halo_qkv_names"))
            m._register_load_state_dict_pre_hook(_make_pack_load_pre_hook("qkv_proj", names))
            packed += 1
        elif (
            cls_name == "Gemma4TextMLP"
            and not hasattr(m, "gate_up_proj")
            and getattr(m, _GLU_MUL_ATTR, None) is not None
            and all(hasattr(m, a) for a in ("gate_proj", "up_proj"))
        ):
            gp, up = m.gate_proj, m.up_proj
            if not all(
                type(p) is nn.Linear and not _module_has_hooks(p) and not hasattr(p.weight, "_local_tensor")
                for p in (gp, up)
            ):
                continue
            if gp.bias is not None or up.bias is not None:
                continue
            if opt_state and (opt_state.get(gp.weight) or opt_state.get(up.weight)):
                continue
            if (
                gp.in_features != up.in_features
                or gp.out_features != up.out_features
                or gp.weight.dtype != up.weight.dtype
                or gp.weight.device != up.weight.device
                or gp.weight.requires_grad != up.weight.requires_grad
            ):
                continue
            dims = (gp.out_features, up.out_features)
            gu = nn.Linear(gp.in_features, sum(dims), bias=False, device=gp.weight.device, dtype=gp.weight.dtype)
            with torch.no_grad():
                gu.weight.copy_(torch.cat((gp.weight.data, up.weight.data), dim=0))
            gu.weight.requires_grad_(gp.weight.requires_grad)
            replaced.append(((gp.weight, up.weight), gu.weight, "gate_proj.", "gate_up_proj."))
            m._halo_mlp_dims = dims
            m._halo_mlp_names = ("gate_proj", "up_proj")
            m.gate_up_proj = gu
            del m.gate_proj, m.up_proj
            m._register_state_dict_hook(
                _make_pack_state_dict_hook("gate_up_proj", "_halo_mlp_dims", "_halo_mlp_names")
            )
            m._register_load_state_dict_pre_hook(_make_pack_load_pre_hook("gate_up_proj", ("gate_proj", "up_proj")))
            packed += 1
    _sync_packed_optimizer(optimizer, replaced)
    return packed


def _patch_gemma4_ptx_attention(module: ModuleType) -> bool:
    """Support packed ``qkv_proj`` inside Gemma4TextAttention while preserving bit-exact norms and RoPE."""
    cls, all_attn = getattr(module, "Gemma4TextAttention", None), getattr(module, "ALL_ATTENTION_FUNCTIONS", None)
    eager_fn = getattr(module, "eager_attention_forward", None)
    rot_fn = getattr(module, "apply_rotary_pos_emb", None)
    if (
        not isinstance(cls, type)
        or all_attn is None
        or rot_fn is None
        or getattr(cls.forward, "_halo_ptx_gemma4_attn", False)
    ):
        return False
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def gemma4_ptx_attn_forward(
        self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs
    ):
        if not hasattr(self, "qkv_proj") or self.is_kv_shared_layer:
            return orig_fwd(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )
        ishape = hidden_states.shape[:-1]
        hshape = (*ishape, -1, self.head_dim)
        cos, sin = position_embeddings
        parts = self.qkv_proj(hidden_states).split(self._halo_qkv_dims, dim=-1)
        q_s = _g4.ptx_gemma4_rope_bf16(self.q_norm(parts[0].view(hshape)), cos, sin, rot_fn).transpose(1, 2)
        k_raw = parts[1].view(hshape)
        v_raw = parts[2].view(hshape) if len(parts) == 3 else k_raw
        k_s = _g4.ptx_gemma4_rope_bf16(self.k_norm(k_raw), cos, sin, rot_fn).transpose(1, 2)
        v_s = self.v_norm(v_raw).transpose(1, 2)
        if cache is not None:
            k_s, v_s = cache.update(k_s, v_s, self.layer_idx, kwargs=kwargs)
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
        return self.o_proj(out.reshape(*ishape, -1).contiguous()), w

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
    """Overlap dense Gemma4TextMLP behind async DeepEP combine in Gemma4TextDecoderLayer while keeping stock norms."""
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
        ovl = getattr(self.experts, "forward_with_sibling_mlp", None) if self.enable_moe_block else None
        if ovl is None or self.hidden_size_per_layer_input or not hidden_states.is_cuda:
            return orig_fwd(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        mlp_in = self.pre_feedforward_layernorm(residual)
        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
        mlp_out, hidden_states_2 = ovl(hidden_states_2, top_k_index, top_k_weights, lambda: self.mlp(mlp_in))
        hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)
        hidden_states_2 = hidden_states_2.reshape(residual.shape)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
        hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        hidden_states *= self.layer_scalar
        return hidden_states

    gemma4_ptx_decoder_forward._halo_ptx_gemma4_decoder = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_decoder_forward)
    return True


def _patch_gemma4_ptx_experts(module: ModuleType) -> bool:
    """Replace non-EP Gemma4TextExperts with the sm_90a PTX grouped expert kernels."""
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
        return _g4.ptx_gemma4_experts(h, top_k_index, top_k_weights, w_gu, w_dn, act_kind)

    gemma4_ptx_experts_forward._halo_ptx_gemma4_experts = True  # type: ignore[attr-defined]
    patch_layer_forward(cls, gemma4_ptx_experts_forward)
    return True


_GEMMA4_PTX_MARKERS = (
    "_halo_ptx_gemma4_attn",
    "_halo_ptx_gemma4_router",
    "_halo_ptx_gemma4_decoder",
    "_halo_ptx_gemma4_experts",
)


def warm_gemma4_ptx_extensions(model: nn.Module) -> None:
    """Build the two Hopper extensions at load, so the first training step compiles nothing. Only a model with a
    Gemma-4 module this file patched builds them."""
    if any(getattr(type(m).forward, marker, False) for m in model.modules() for marker in _GEMMA4_PTX_MARKERS):
        _g4.get_core_ptx_ext()
        get_sm90_ptx_extension()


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
        register_kernel_warmup(warm_gemma4_ptx_extensions)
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
