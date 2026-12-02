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

from halo.kernels.fused_glu import is_gelu_tanh_activation, is_silu_activation, resolve_fused_glu_mul
from halo.kernels.sm90_ptx_norms_and_loss import (
    GLU_ACT_GEGLU,
    GLU_ACT_SWIGLU,
    causal_lm_ptx_softcap_loss,
    get_core_ptx_ext,
    ptx_fused_glu_act,
    ptx_rmsnorm,
    ptx_rope_single,
    ptx_rotary_pos_emb,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LigerFamilySpec
from halo.models.gradient_checkpointing import patch_layer_forward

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
    """``x * rsqrt(mean(x²) + eps) * w`` through our persistent Hopper sm_90a PTX RMSNorm on CUDA (or torch's fused
    kernel on CPU / mismatched weight dtype). Gemma mode multiplies the weight inside it in fp32; llama mode casts the
    normalized activations back first and multiplies in the activation dtype."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    eps = _norm_epsilon(self)
    if (
        hidden_states.is_cuda
        and (weight is None or weight.dtype == hidden_states.dtype)
        and get_core_ptx_ext() is not None
    ):
        return ptx_rmsnorm(
            hidden_states,
            weight,
            eps,
            weight_offset=0.0,
            mul_in_fp32=(self.native_rms_casting_mode == "gemma"),
        )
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


def ptx_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Persistent 128-bit vectorized Hopper PTX RMSNorm (llama or gemma casting mode, optional weight offset)."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    eps = _norm_epsilon(self)
    return ptx_rmsnorm(
        hidden_states,
        weight,
        eps,
        weight_offset=self.ptx_rms_offset,
        mul_in_fp32=(self.ptx_rms_casting_mode == "gemma"),
    )


def _ptx_rms_norm_class(original: type, *, offset: float, casting_mode: str) -> type:
    class _PtxRMSNorm(original):
        ptx_rms_offset = offset
        ptx_rms_casting_mode = casting_mode
        forward = ptx_rms_norm_forward

    return _rebrand(_PtxRMSNorm, original, "rms_norm")


def _rms_norm_class(original: type, spec: LigerFamilySpec) -> type:
    if spec.rms_norm_kernel == "ptx":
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


def _ptx_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ptx_fused_glu_act(gate, up, GLU_ACT_SWIGLU)


def _ptx_gelu_tanh_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ptx_fused_glu_act(gate, up, GLU_ACT_GEGLU)


def _resolve_ptx_or_fused_glu_mul(act_fn: object) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
    if is_silu_activation(act_fn):
        return _ptx_silu_mul
    if is_gelu_tanh_activation(act_fn):
        return _ptx_gelu_tanh_mul
    return resolve_fused_glu_mul(act_fn)


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    return self.down_proj(getattr(self, _GLU_MUL_ATTR)(self.gate_proj(x), self.up_proj(x)))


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


def _build_gemma4_ptx_head_forward(original_forward: Callable, output_cls: type) -> Callable:
    """Wrap Gemma-4 CausalLM / ConditionalGeneration forward with active-token cuBLAS + sm_90a PTX softcap CE.
    Eliminates materializing the ``[B, S, 262144]`` logits plane and skips ``-100`` prompt tokens during training."""
    sig = inspect.signature(original_forward)
    valid_out_fields = frozenset(f.name for f in dataclasses.fields(output_cls))

    @functools.wraps(original_forward)
    def gemma4_ptx_head_forward(self, *args, **kwargs):
        bound = sig.bind_partial(self, *args, **kwargs)
        params: dict = {}
        for pname, pval in bound.arguments.items():
            if pname == "self":
                continue
            if sig.parameters[pname].kind is inspect.Parameter.VAR_KEYWORD:
                params.update(pval)
            else:
                params[pname] = pval

        labels = params.get("labels")
        shift_labels = params.get("shift_labels")
        has_labels = (labels is not None) or (shift_labels is not None)
        skip_logits = params.get("skip_logits")
        should_fuse = has_labels and (skip_logits is True or (skip_logits is None and self.training))
        logits_to_keep = params.get("logits_to_keep", 0)
        lm_head = getattr(self, "lm_head", None)
        if (
            not should_fuse
            or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
            or params.get("pixel_values") is not None
            or params.get("input_features") is not None
            or params.get("use_token_scaling", False)
            or params.get("return_token_accuracy", False)
            or not isinstance(lm_head, nn.Linear)
            or type(lm_head).forward is not nn.Linear.forward
            or lm_head.bias is not None
            or not lm_head.weight.is_cuda
            or hasattr(lm_head.weight, "_local_tensor")
            or get_core_ptx_ext() is None
        ):
            return original_forward(self, *args, **kwargs)

        text_cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        vocab_size = getattr(text_cfg, "vocab_size", None)
        if vocab_size is not None and lm_head.weight.shape[0] != int(vocab_size):
            return original_forward(self, *args, **kwargs)

        num_items_in_batch = params.get("num_items_in_batch")
        model_kwargs = {k: v for k, v in params.items() if k not in _GEMMA4_HEAD_DROP_KWARGS}
        outputs = self.model(**model_kwargs)
        hidden_states = outputs[0]
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        loss = causal_lm_ptx_softcap_loss(
            hidden_states,
            lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            softcap=softcap,
        )
        out_kwargs: dict = {"loss": loss, "logits": None}
        for attr in ("past_key_values", "hidden_states", "attentions", "image_hidden_states", "audio_hidden_states"):
            if attr in valid_out_fields:
                out_kwargs[attr] = getattr(outputs, attr, None)
        return output_cls(**out_kwargs)

    setattr(gemma4_ptx_head_forward, _PTX_GEMMA4_HEAD_MARKER, True)
    return gemma4_ptx_head_forward


def _patch_gemma4_ptx_heads(module: ModuleType) -> list[str]:
    """Install active-token PTX softcap LM head on Gemma4ForConditionalGeneration and Gemma4ForCausalLM."""
    patched_names: list[str] = []
    for cls_name, out_name in (
        ("Gemma4ForConditionalGeneration", "Gemma4CausalLMOutputWithPast"),
        ("Gemma4ForCausalLM", "CausalLMOutputWithPast"),
    ):
        cls = getattr(module, cls_name, None)
        out_cls = getattr(module, out_name, None)
        if out_cls is None:
            out_cls = CausalLMOutputWithPast
        if not isinstance(cls, type) or getattr(cls.forward, _PTX_GEMMA4_HEAD_MARKER, False):
            continue
        patch_layer_forward(cls, _build_gemma4_ptx_head_forward(cls.forward, out_cls))
        patched_names.append(cls_name)
    return patched_names


def _patch_gemma4_ptx_rope(module: ModuleType) -> bool:
    """Replace eager PyTorch Gemma-4 apply_rotary_pos_emb with 128-bit Hopper sm_90a PTX RoPE.
    Supports Gemma-4's 3-arg single-tensor signature ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)``
    as well as standard 4-arg ``(q, k, cos, sin, position_ids=None, unsqueeze_dim=1)`` calls."""
    orig = getattr(module, "apply_rotary_pos_emb", None)
    if orig is None or getattr(orig, "_halo_ptx_gemma4_rope", False):
        return False

    def gemma4_ptx_apply_rotary_pos_emb(*args, **kwargs):
        # Fast path 1: Gemma-4 single-tensor call: apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
        is_single = (
            ("x" in kwargs) or (len(args) == 3 and "k" not in kwargs) or (len(args) == 4 and isinstance(args[3], int))
        )
        if is_single:
            x = args[0] if len(args) >= 1 else kwargs.get("x")
            cos = args[1] if len(args) >= 2 else kwargs.get("cos")
            sin = args[2] if len(args) >= 3 else kwargs.get("sin")
            unsqueeze_dim = args[3] if len(args) >= 4 else kwargs.get("unsqueeze_dim", 1)
            if (
                isinstance(x, torch.Tensor)
                and isinstance(cos, torch.Tensor)
                and isinstance(sin, torch.Tensor)
                and isinstance(unsqueeze_dim, int)
                and unsqueeze_dim in (1, 2)
                and x.is_cuda
                and cos.is_cuda
                and sin.is_cuda
                and x.ndim == 4
                and cos.ndim == 3
                and sin.ndim == 3
                and cos.shape == sin.shape
                and cos.shape[0] in (1, x.shape[0])
                and cos.shape[1] == (x.shape[1] if unsqueeze_dim == 2 else x.shape[2])
                and cos.shape[2] == x.shape[3]
                and (x.shape[3] % 2) == 0
                and x.stride(-1) == 1
                and cos.dtype == sin.dtype
                and cos.dtype in (x.dtype, torch.float32)
                and not cos.requires_grad
                and not sin.requires_grad
                and get_core_ptx_ext() is not None
            ):
                return ptx_rope_single(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
            return orig(*args, **kwargs)

        # Fast path 2: standard 2-tensor call: apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1)
        if len(args) >= 4 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            q, k, cos, sin = args[0], args[1], args[2], args[3]
            position_ids = args[4] if len(args) >= 5 else kwargs.get("position_ids")
            unsqueeze_dim = args[5] if len(args) >= 6 else kwargs.get("unsqueeze_dim", 1)
            if (
                isinstance(cos, torch.Tensor)
                and isinstance(sin, torch.Tensor)
                and q.is_cuda
                and k.is_cuda
                and q.dtype == k.dtype
                and cos.dtype == q.dtype
                and sin.dtype == q.dtype
                and q.stride(-1) == 1
                and k.stride(-1) == 1
                and cos.shape[-1] <= q.shape[-1]
                and unsqueeze_dim in (1, 2)
                and get_core_ptx_ext() is not None
            ):
                return ptx_rotary_pos_emb(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
        return orig(*args, **kwargs)

    gemma4_ptx_apply_rotary_pos_emb._halo_ptx_gemma4_rope = True  # type: ignore[attr-defined]
    module.apply_rotary_pos_emb = gemma4_ptx_apply_rotary_pos_emb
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
        module.apply_rotary_pos_emb = (
            ptx_rotary_pos_emb
            if (torch.cuda.is_available() and get_core_ptx_ext() is not None)
            else liger_rotary_pos_emb
        )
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
        if _patch_gemma4_ptx_rope(module):
            patched.append("PTXRoPE(Gemma4)")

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
                if spec.rms_norm_kernel == "ptx":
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
