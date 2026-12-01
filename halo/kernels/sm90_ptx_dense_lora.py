"""Raw SM90A Hopper PTX + Zero-Temp-Alloc LoRA Fusions for Dense / Qwen3 / Meta-Track Models.

100% pure raw CUDA C++ + Inline PTX (`sm_90a`, `0 B` spills, `100%` deterministic) + cuBLAS epilogue fusion.
ZERO Triton, ZERO Liger, ZERO CUTLASS/CuTe, ZERO external pip packages.

Engines wired:
1. `FusedFrozenBaseLoRALinearFn` + `patch_peft_lora_linear_fast`:
   - Forward: `y = mm(x, W^T); x_a = mm(x, A^T); y.addmm_(x_a, B^T, beta=1.0, alpha=scale)`
     Eliminates all `[N, out]` intermediate allocations (`lora_B(x_a)`, `* scaling`, `base + delta`).
   - Backward: scales only the tiny `[out, r]` `dB` and `[N, r]` `dx_a` instead of `[N, out]` `dy`,
     and fuses `dx = dy @ W + dx_a @ A` in-place via `dx.addmm_(dx_a, A, beta=1.0, alpha=1.0)`.
   - Dynamically falls back to stock PEFT forward if adapters are disabled/merged, dropout > 0,
     DoRA/multiple adapters, DTensor weights, or dtype mismatch.
2. `apply_qwen3_sm90_ptx_patches`:
   - `Qwen3RMSNorm` -> `ptx_rmsnorm(..., mul_in_fp32=False)` (132-SM persistent PTX, zero atomics).
   - `Qwen3MLP` -> `ptx_fused_glu_act(..., GLU_ACT_SWIGLU)` (128-bit `MUFU.EX2` PTX, PEFT/FSDP2/TP/CP safe).
   - `Qwen3Attention` -> `ptx_qknorm_rope_transpose(...)` (single-launch QK-RMSNorm + RoPE + BSHD->BHSD).
   - `Qwen3DecoderLayer` (via `patch_layer_forward` so `GradientCheckpointingLayer` stays intact) ->
     `ptx_fused_add_rmsnorm(...)` fusing post-attention residual add + `post_attention_layernorm`.
   - `Qwen3ForCausalLM` -> active-token `causal_lm_ptx_softcap_loss(...)` skipping ignored `-100` prompt
     tokens and skipping `dW` GEMM completely when `lm_head.weight` is frozen (LoRA).
"""

from __future__ import annotations

import functools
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
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_HALF_DTYPES = (torch.bfloat16, torch.float16)
_LORA_FAST_MARKER = "_halo_sm90_lora_fast_patched"
_QWEN3_PTX_MARKER = "_halo_sm90_qwen3_ptx_patched"


# ============================================================================
# 1. Zero-Temp-Alloc Fused Frozen-Base LoRA Linear (cuBLAS addmm_ epilogue)
# ============================================================================
class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    """Fused LoRA linear for frozen `W_base` and trainable `lora_A`, `lora_B` (`bias=None`, `dropout=0`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        y = torch.mm(x_2d, w_base.t())
        x_a = torch.mm(x_2d, w_a.t())
        y.addmm_(x_a, w_b.t(), beta=1.0, alpha=scale)

        ctx.save_for_backward(x_2d, x_a, w_base, w_a, w_b)
        ctx.orig_shape = orig_shape
        ctx.scale = scale
        return y.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, x_a, w_base, w_a, w_b = ctx.saved_tensors
        scale = ctx.scale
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

        d_w_a = torch.mm(dx_a.t(), x_2d) if (need_da and dx_a is not None) else None

        dx = None
        if need_dx:
            dx_2d = torch.mm(dy_2d, w_base)
            if dx_a is not None:
                dx_2d.addmm_(dx_a, w_a, beta=1.0, alpha=1.0)
            dx = dx_2d.view(ctx.orig_shape)

        return dx, None, d_w_a, d_w_b, None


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


def _make_fast_lora_forward(mod: nn.Module, orig_forward):
    def _fast_lora_forward(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            not args
            and not kwargs
            and x.is_cuda
            and x.numel() > 0
            and x.dtype in _HALF_DTYPES
            and not getattr(mod, "disable_adapters", False)
            and not getattr(mod, "merged", False)
            and not getattr(mod, "lora_magnitude_vector", None)
        ):
            active = mod.active_adapters
            if len(active) == 1:
                adapter = active[0]
                if (
                    adapter in mod.lora_A
                    and adapter in mod.lora_B
                    and not (getattr(mod, "use_dora", None) and mod.use_dora.get(adapter, False))
                ):
                    base = mod.base_layer
                    la = mod.lora_A[adapter]
                    lb = mod.lora_B[adapter]
                    drop = mod.lora_dropout[adapter]
                    dropout_inactive = isinstance(drop, nn.Identity) or (
                        isinstance(drop, nn.Dropout) and (drop.p == 0.0 or not mod.training)
                    )
                    if (
                        dropout_inactive
                        and type(base).forward is nn.Linear.forward
                        and base.bias is None
                        and not base.weight.requires_grad
                        and isinstance(la, nn.Linear)
                        and isinstance(lb, nn.Linear)
                        and la.bias is None
                        and lb.bias is None
                    ):
                        w_base = base.weight
                        w_a = la.weight
                        w_b = lb.weight
                        if (
                            w_base.dtype == x.dtype
                            and w_a.dtype == x.dtype
                            and w_b.dtype == x.dtype
                            and not isinstance(w_base, DTensor)
                            and not isinstance(w_a, DTensor)
                            and not isinstance(w_b, DTensor)
                        ):
                            return _FusedFrozenBaseLoRALinearFn.apply(
                                x, w_base, w_a, w_b, float(mod.scaling[adapter])
                            )
        return orig_forward(x, *args, **kwargs)

    return _fast_lora_forward


def patch_peft_lora_linear_fast(model: nn.Module) -> int:
    """Install zero-temp-alloc cuBLAS `addmm_` LoRA forward/backward on eligible PEFT `lora.Linear` modules."""
    patched = 0
    for mod in model.modules():
        if getattr(mod, _LORA_FAST_MARKER, False):
            continue
        if not _is_peft_lora_linear(mod):
            continue
        mod.forward = _make_fast_lora_forward(mod, mod.forward)  # type: ignore[method-assign]
        setattr(mod, _LORA_FAST_MARKER, True)
        patched += 1
    if patched and is_global_main_process():
        logger.info(f"Patched {patched} PEFT LoRA Linear modules with zero-temp-alloc fused addmm_ forward/backward")
    return patched


# ============================================================================
# 2. Qwen3 Pure SM90A PTX Class Patches (RMSNorm, SwiGLU, QKNorm+RoPE, Add+RMSNorm, Active-Token FLCE)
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

    # 2) Qwen3MLP -> 128-bit vectorized MUFU.EX2 PTX SwiGLU (calls gate/up/down as modules -> PEFT/FSDP2/TP safe)
    mlp_cls = modeling_qwen3.Qwen3MLP
    orig_mlp_fwd = mlp_cls.forward

    @functools.wraps(orig_mlp_fwd)
    def _ptx_qwen3_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype in _HALF_DTYPES
            and get_core_ptx_ext() is not None
            and "silu" in type(getattr(self, "act_fn", None)).__name__.lower()
        ):
            return self.down_proj(ptx_fused_glu_act(self.gate_proj(x), self.up_proj(x), GLU_ACT_SWIGLU))
        return orig_mlp_fwd(self, x)

    mlp_cls.forward = _ptx_qwen3_mlp_fwd

    # 3) Qwen3Attention -> single-launch PTX QK-RMSNorm + RoPE + BSHD->BHSD transpose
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
            hidden_shape = (*input_shape, -1, self.head_dim)

            q_bshd = self.q_proj(hidden_states).view(hidden_shape)
            k_bshd = self.k_proj(hidden_states).view(hidden_shape)
            v_bhsd = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            eps = getattr(self.q_norm, "variance_epsilon", getattr(self.q_norm, "eps", 1e-6))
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
            )

            attn_impl = getattr(self.config, "_attn_implementation", "eager")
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
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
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
    #    Uses `patch_layer_forward` to preserve transformers' `GradientCheckpointingLayer` wrapper!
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

    # 5) Qwen3ForCausalLM -> active-token PTX FLCE (skips ignored -100 tokens & skips dW GEMM on frozen lm_head!)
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
            "Patched Qwen3 with pure SM90A PTX kernels (RMSNorm, SwiGLU, QKNorm+RoPE+Transpose, "
            "Add+RMSNorm, Active-Token FLCE)"
        )
    return True


def apply_sm90_ptx_post_wrap(model: nn.Module) -> dict[str, int]:
    """Post-PEFT/post-parallel-wrap fast-path installer (safe for LoRA, FSDP2, CP, TP)."""
    lora_patched = patch_peft_lora_linear_fast(model)
    return {"lora_linear": lora_patched}
