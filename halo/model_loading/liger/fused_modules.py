"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import MethodType, ModuleType

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb

from halo.kernels.fused_glu import resolve_fused_glu_mul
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
    from halo.kernels.sm90_ptx_norms_and_loss import ptx_rmsnorm

    weight = self.weight if getattr(self, "with_scale", True) else None
    eps = _norm_epsilon(self)
    offset = float(getattr(self, "ptx_rms_offset", 0.0))
    mul_in_fp32 = getattr(self, "ptx_rms_casting_mode", "llama") == "gemma"
    return ptx_rmsnorm(hidden_states, weight, eps, weight_offset=offset, mul_in_fp32=mul_in_fp32)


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


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    return self.down_proj(getattr(self, _GLU_MUL_ATTR)(self.gate_proj(x), self.up_proj(x)))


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
    """Fuse Mistral4Attention's Q/K/V prep (view+transpose+split+interleaved YARN RoPE+Llama-4
    log-scale+k_rot broadcast+expand_kv) into 1 zero-copy Hopper PTX launch when cache is None."""
    attn_cls = getattr(module, "Mistral4Attention", None)
    if not isinstance(attn_cls, type) or getattr(attn_cls, "_halo_ptx_mla_patched", False):
        return
    orig_forward = attn_cls.forward
    all_attn_fns = getattr(module, "ALL_ATTENTION_FUNCTIONS", None)
    eager_attn_fn = getattr(module, "eager_attention_forward", None)
    if all_attn_fns is None or eager_attn_fn is None:
        return

    @functools.wraps(orig_forward)
    def ptx_mistral4_attention_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache=None,
        **kwargs,
    ):
        if (
            cache is None
            and "past_key_values" not in kwargs
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and getattr(self, "num_key_value_groups", 1) == 1
        ):
            from halo.kernels.sm90_mistral4_ptx import get_mistral4_ptx_ext, ptx_mistral4_mla_prep_qkv

            if get_mistral4_ptx_ext() is not None:
                batch_size, seq_length = hidden_states.shape[:-1]
                if self.q_lora_rank is None:
                    q_raw = self.q_proj(hidden_states)
                else:
                    q_raw = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
                q_bshd = q_raw.view(batch_size, seq_length, -1, self.qk_head_dim)

                compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
                kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                kv_bshd = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(
                    batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
                )

                if q_bshd.shape[2] == kv_bshd.shape[2]:
                    cos, sin = position_embeddings
                    rope_params = getattr(self.config, "rope_parameters", None) or {}
                    beta = rope_params.get("llama_4_scaling_beta")
                    orig_max_pe = rope_params.get("original_max_position_embeddings")
                    interleaved = bool(getattr(self.config, "rope_interleave", True))
                    attn_impl = getattr(self.config, "_attn_implementation", None)
                    out_bshd = attn_impl == "flash_attention_2"

                    query_states, key_states, value_states = ptx_mistral4_mla_prep_qkv(
                        q_bshd,
                        kv_bshd,
                        k_rot,
                        cos,
                        sin,
                        position_ids=position_ids,
                        nope_dim=self.qk_nope_head_dim,
                        rot_dim=self.qk_rope_head_dim,
                        v_dim=self.v_head_dim,
                        interleaved=interleaved,
                        deinterleave_out=interleaved,
                        pad_v_to_qk=False,
                        out_bshd=out_bshd,
                        beta=float(beta) if beta is not None else 0.0,
                        orig_max_pe=float(orig_max_pe) if orig_max_pe is not None else 0.0,
                    )

                    attention_interface = all_attn_fns.get_interface(attn_impl, eager_attn_fn)
                    attn_output, attn_weights = attention_interface(
                        self,
                        query_states,
                        key_states,
                        value_states,
                        attention_mask,
                        dropout=0.0 if not self.training else self.attention_dropout,
                        scaling=self.scaling,
                        position_ids=position_ids,
                        **kwargs,
                    )
                    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
                    attn_output = self.o_proj(attn_output)
                    return attn_output, attn_weights

        return orig_forward(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    attn_cls.forward = ptx_mistral4_attention_forward
    attn_cls._halo_ptx_mla_patched = True


def _patch_mistral4_decoder_layer(module: ModuleType) -> None:
    """Fuse Mistral4DecoderLayer's post-attention residual add + post_attention_layernorm into 1 PTX launch,
    preserving GradientCheckpointingLayer via `patch_layer_forward`."""
    layer_cls = getattr(module, "Mistral4DecoderLayer", None)
    if not isinstance(layer_cls, type) or getattr(layer_cls, "_halo_ptx_add_norm_patched", False):
        return
    orig_forward = layer_cls.forward

    @functools.wraps(orig_forward)
    def ptx_mistral4_decoder_layer_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        post_norm = self.post_attention_layernorm
        if (
            hidden_states.is_cuda
            and residual.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and hasattr(post_norm, "weight")
            and not post_norm._forward_hooks
            and not post_norm._forward_pre_hooks
        ):
            from halo.kernels.sm90_ptx_norms_and_loss import get_core_ptx_ext, ptx_fused_add_rmsnorm

            if get_core_ptx_ext() is not None:
                weight = post_norm.weight if getattr(post_norm, "with_scale", True) else None
                hidden_states, residual = ptx_fused_add_rmsnorm(
                    hidden_states,
                    residual,
                    weight,
                    _norm_epsilon(post_norm),
                    weight_offset=float(getattr(post_norm, "ptx_rms_offset", 0.0)),
                    mul_in_fp32=(getattr(post_norm, "ptx_rms_casting_mode", "llama") == "gemma"),
                )
            else:
                hidden_states = residual + hidden_states
                residual = hidden_states
                hidden_states = post_norm(hidden_states)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    patch_layer_forward(layer_cls, ptx_mistral4_decoder_layer_forward)
    layer_cls._halo_ptx_add_norm_patched = True


def _patch_mistral3_causal_lm() -> None:
    """Install active-token Hopper PTX FLCE on Mistral3ForConditionalGeneration when wrapping a Mistral4 tower
    during training with labels (skips materializing [B, S, 131072] logits & skips ignored prompt tokens)."""
    try:
        import transformers.models.mistral3.modeling_mistral3 as m3
    except ImportError:
        return
    cls = getattr(m3, "Mistral3ForConditionalGeneration", None)
    if not isinstance(cls, type) or getattr(cls, "_halo_ptx_flce_patched", False):
        return
    orig_forward = cls.forward
    slice_logits = getattr(m3, "slice_logits_to_keep", None)
    out_cls = getattr(m3, "Mistral3CausalLMOutputWithPast", None)
    if slice_logits is None or out_cls is None:
        return

    @functools.wraps(orig_forward)
    def ptx_mistral3_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        image_sizes: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        text_cfg = getattr(self.config, "text_config", None)
        shift_labels = kwargs.get("shift_labels")
        if (
            getattr(text_cfg, "model_type", None) == "mistral4"
            and self.training
            and (labels is not None or shift_labels is not None)
            and getattr(self.lm_head, "bias", None) is None
            and not kwargs.get("output_logits", False)
            and kwargs.get("return_dict", True) is not False
            and not kwargs.get("label_smoothing", 0.0)
            and not kwargs.get("z_loss", 0.0)
            and "past_key_values" not in kwargs
            and torch.cuda.is_available()
        ):
            from halo.kernels.sm90_ptx_norms_and_loss import causal_lm_ptx_softcap_loss, get_core_ptx_ext

            if get_core_ptx_ext() is not None:
                fwd_kwargs = {k: v for k, v in kwargs.items() if k != "shift_labels"}
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    image_sizes=image_sizes,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **fwd_kwargs,
                )
                hidden_states = slice_logits(outputs[0], logits_to_keep)
                if hidden_states.is_cuda:
                    loss = causal_lm_ptx_softcap_loss(
                        hidden_states,
                        self.lm_head.weight,
                        labels=labels,
                        shift_labels=shift_labels,
                        num_items_in_batch=kwargs.get("num_items_in_batch"),
                        ignore_index=int(kwargs.get("ignore_index", -100)),
                    )
                    return out_cls(
                        loss=loss,
                        logits=None,
                        cache=outputs.cache,
                        hidden_states=outputs.hidden_states,
                        attentions=outputs.attentions,
                        image_outputs=outputs.image_outputs,
                    )

        return orig_forward(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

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
        from halo.kernels.sm90_mistral4_ptx import ptx_apply_rotary_pos_emb, ptx_apply_rotary_pos_emb_interleave

        if hasattr(module, "apply_rotary_pos_emb_interleave"):
            module.apply_rotary_pos_emb_interleave = ptx_apply_rotary_pos_emb_interleave
        if hasattr(module, "apply_rotary_pos_emb"):
            module.apply_rotary_pos_emb = ptx_apply_rotary_pos_emb
        _patch_mistral4_attention(module)
        if flags.get("rms_norm"):
            _patch_mistral4_decoder_layer(module)
        if flags.get("cross_entropy") or flags.get("fused_linear_cross_entropy"):
            _patch_mistral3_causal_lm()
        patched.append("PTXMistral4MLA+AddRMSNorm")

    if flags.get("fused_linear_cross_entropy") and spec.causal_lm:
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
            fused_mul = getattr(module, _GLU_MUL_ATTR, None) or resolve_fused_glu_mul(getattr(module, "act_fn", None))
            if fused_mul is not None:
                setattr(module, _GLU_MUL_ATTR, fused_mul)
                _bind_forward(module, _fused_glu_forward)
    if flags.get("fused_linear_cross_entropy") and type(model).__name__ in spec.causal_lm:
        # A bound method, not `_bind_forward`: the closure cannot be pickled by reference anyway, and
        # `_liger_fused_head_installed` detects the head by the function's module, which a partial hides.
        model.forward = MethodType(build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits), model)
