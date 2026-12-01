"""Pure SM90A PTX end-to-end fusions for dense Qwen3 (Qwen3-4B / Qwen3-8B / etc.):

1. Fused Qwen3MLP: packs gate_proj + up_proj into a single contiguous weight (`[2*I, H]`),
   runs 1 GEMM + 128-bit PTX packed SwiGLU + down GEMM, and recomputes H inside the
   backward SwiGLU kernel (0 extra HBM reads, saves `[M, I]` activation VRAM per layer =
   2.87 GiB at 4096x1, 11.5 GiB at 4096x4 / 16384x1).
2. Fused Qwen3Attention: packs q_proj + k_proj + v_proj into a single contiguous weight,
   runs 1 GEMM + single-launch register-resident PTX QKV-split + QK-RMSNorm + RoPE directly
   to contiguous BSHD + direct FlashAttention-3 BSHD call (eliminating all BSHD<->BHSD
   transposes, contiguous copies, and 4 kernel launches per layer).
3. Fused Qwen3DecoderLayer + final RMSNorm: chains `ptx_fused_add_rmsnorm` across all
   72 ResidualAdd + RMSNorm pairs (eliminating 72 fwd + 72 bwd kernels and 2.88 GB HBM
   traffic per step).

State-dict hooks transparently unpack `gate_up_weight` and `qkv_weight` back to stock
HF checkpoint keys (`gate_proj.weight`, `up_proj.weight`, `q_proj.weight`, `k_proj.weight`,
`v_proj.weight`) on any `state_dict()` call.
"""
from __future__ import annotations

import functools
import inspect
import logging
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.sm90_ptx_norms_and_loss import (
    get_core_ptx_ext,
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    ptx_rmsnorm,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FUSED_MARKER = "_halo_qwen3_sm90_ptx_fused"


@functools.lru_cache(maxsize=2)
def _get_fa3_bshd_fn():
    """Return a thin wrapper around FA3's `flash_attn_func` (direct BSHD, unwrapping tuple outputs)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=False)
    except Exception:
        return None
    params = set(inspect.signature(fn).parameters)
    has_det = "deterministic" in params

    def _call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, deterministic: bool) -> torch.Tensor:
        if has_det:
            out = fn(q, k, v, softmax_scale=scaling, causal=True, deterministic=deterministic)
        else:
            out = fn(q, k, v, softmax_scale=scaling, causal=True)
        return out[0] if isinstance(out, tuple) else out

    return _call


def _is_plain_linear_no_bias(mod: object) -> bool:
    if type(mod) is not nn.Linear:
        return False
    if mod.bias is not None:
        return False
    w = mod.weight
    return type(w) is nn.Parameter and type(w.data) is torch.Tensor and w.is_floating_point()


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", 1e-6)
    return float(eps)


def _fused_mlp_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    key = f"{prefix}gate_up_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        half = w.shape[0] // 2
        state_dict[f"{prefix}gate_proj.weight"] = w[:half].contiguous()
        state_dict[f"{prefix}up_proj.weight"] = w[half:].contiguous()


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
    if gw.shape != uw.shape or gw.dtype != uw.dtype or gw.dtype != dw.dtype:
        return False
    if gw.requires_grad != uw.requires_grad:
        return False

    packed = torch.cat([gw.data, uw.data], dim=0).contiguous()
    mlp.gate_up_weight = nn.Parameter(packed, requires_grad=gw.requires_grad)
    del mlp.gate_proj
    del mlp.up_proj
    mlp._register_state_dict_hook(_fused_mlp_state_dict_hook)
    mlp.forward = MethodType(_fused_mlp_forward, mlp)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fused_attn_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    key = f"{prefix}qkv_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        q_dim = module._halo_num_q_heads * module._halo_head_dim
        kv_dim = module._halo_num_kv_heads * module._halo_head_dim
        state_dict[f"{prefix}q_proj.weight"] = w[:q_dim].contiguous()
        state_dict[f"{prefix}k_proj.weight"] = w[q_dim : q_dim + kv_dim].contiguous()
        state_dict[f"{prefix}v_proj.weight"] = w[q_dim + kv_dim :].contiguous()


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
    B, S, _ = hidden_states.shape
    cos, sin = position_embeddings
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

    has_cache = (past_key_values is not None) or (cache is not None)
    use_fast_fa3 = (
        self._halo_fa3_fn is not None
        and attention_mask is None
        and not has_cache
        and not kwargs.get("output_attentions", False)
        and TREE_ATTENTION_KEY not in kwargs
        and "cu_seq_lens_q" not in kwargs
        and "cu_seqlens_q" not in kwargs
        and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
    )
    if use_fast_fa3:
        attn_out = self._halo_fa3_fn(q, k, v, self.scaling, self._halo_fa_det)
        return F.linear(attn_out.reshape(B, S, -1), self.o_proj.weight), None

    # General fallback for masked / cached / non-FA3 calls (converts BSHD -> BHSD for HF interface)
    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)
    active_cache = cache if cache is not None else past_key_values
    if active_cache is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        k_bhsd, v_bhsd = active_cache.update(k_bhsd, v_bhsd, self.layer_idx, cache_kwargs)

    from transformers.models.qwen3 import modeling_qwen3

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
    return F.linear(attn_out.reshape(B, S, -1), self.o_proj.weight), attn_weights


def _fuse_qwen3_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    o_proj = getattr(attn, "o_proj", None)
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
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
    if getattr(attn, "sliding_window", None) is not None:
        return False
    if float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0:
        return False
    qw, kw, vw = q_proj.weight, k_proj.weight, v_proj.weight
    if not (qw.dtype == kw.dtype == vw.dtype and qw.shape[1] == kw.shape[1] == vw.shape[1]):
        return False
    if not (qw.requires_grad == kw.requires_grad == vw.requires_grad):
        return False
    head_dim = int(getattr(attn, "head_dim", 0) or 0)
    if head_dim <= 0 or (qw.shape[0] % head_dim) != 0 or (kw.shape[0] % head_dim) != 0 or kw.shape[0] != vw.shape[0]:
        return False
    q_eps = _norm_eps(q_norm)
    k_eps = _norm_eps(k_norm)
    if q_eps != k_eps:
        return False

    packed = torch.cat([qw.data, kw.data, vw.data], dim=0).contiguous()
    attn.qkv_weight = nn.Parameter(packed, requires_grad=qw.requires_grad)
    attn._halo_num_q_heads = qw.shape[0] // head_dim
    attn._halo_num_kv_heads = kw.shape[0] // head_dim
    attn._halo_head_dim = head_dim
    attn._halo_qk_eps = q_eps
    attn._halo_fa3_fn = _get_fa3_bshd_fn()
    attn._halo_fa_det = flash_attention_deterministic()
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj
    attn._register_state_dict_hook(_fused_attn_state_dict_hook)
    attn.forward = MethodType(_fused_attn_forward, attn)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_residual_norms(backbone: nn.Module) -> int:
    """Fuse all 72 ResidualAdd + RMSNorm pairs across Qwen3DecoderLayer and final backbone.norm."""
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

    # Shared single-slot residual handoff box between adjacent layers and final norm.
    # Safe because Qwen3Model runs layers 0..N-1 strictly sequentially followed by self.norm.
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
            in_eps = _norm_eps(self.input_layernorm)
            post_eps = _norm_eps(self.post_attention_layernorm)

            if is_first:
                residual_box[0] = None
                residual = hidden_states
                normed = ptx_rmsnorm(hidden_states, self.input_layernorm.weight, in_eps, mul_in_fp32=False)
            else:
                prev_res = residual_box[0]
                residual_box[0] = None
                if prev_res is not None:
                    normed, residual = ptx_fused_add_rmsnorm(
                        hidden_states, prev_res, self.input_layernorm.weight, in_eps, mul_in_fp32=False
                    )
                else:
                    residual = hidden_states
                    normed = ptx_rmsnorm(hidden_states, self.input_layernorm.weight, in_eps, mul_in_fp32=False)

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
                attn_out, residual, self.post_attention_layernorm.weight, post_eps, mul_in_fp32=False
            )
            mlp_out = self.mlp(mlp_in)

            # Defer final residual add to next layer's input_layernorm (or backbone.norm) when safe
            if not kwargs.get("output_hidden_states", False) and not getattr(self, "gradient_checkpointing", False):
                residual_box[0] = residual
                return mlp_out
            return residual + mlp_out

        return _fused_layer_forward

    def _fused_final_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        eps = _norm_eps(self)
        prev_res = residual_box[0]
        residual_box[0] = None
        if prev_res is not None:
            normed, _ = ptx_fused_add_rmsnorm(hidden_states, prev_res, self.weight, eps, mul_in_fp32=False)
            return normed
        return ptx_rmsnorm(hidden_states, self.weight, eps, mul_in_fp32=False)

    for idx, layer in enumerate(layers):
        layer.forward = MethodType(_make_layer_fwd(is_first=(idx == 0)), layer)
        setattr(layer, _FUSED_MARKER, True)
    final_norm.forward = MethodType(_fused_final_norm_forward, final_norm)
    setattr(final_norm, _FUSED_MARKER, True)
    return len(layers)


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Install Qwen3 dense SM90A PTX fusions (packed MLP, packed QKV+QKNorm+RoPE+FA3, Add+RMSNorm chain)."""
    if not (torch.cuda.is_available() and get_core_ptx_ext() is not None):
        return {}
    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    if getattr(cfg, "model_type", None) != "qwen3":
        return {}
    backbone = getattr(base, "model", None)
    if backbone is None or not isinstance(getattr(backbone, "layers", None), nn.ModuleList):
        return {}

    mlps = 0
    attns = 0
    for layer in backbone.layers:
        if hasattr(layer, "mlp") and _fuse_qwen3_mlp(layer.mlp):
            mlps += 1
        if hasattr(layer, "self_attn") and _fuse_qwen3_attention(layer.self_attn):
            attns += 1
    layers = _fuse_qwen3_residual_norms(backbone)

    if is_global_main_process() and (mlps or attns or layers):
        logger.info(
            f"✓ Qwen3 SM90A PTX fusions installed: {mlps} packed SwiGLU MLPs (recompute-H), "
            f"{attns} packed QKV+QKNorm+RoPE+FA3 BSHD attentions, {layers} fused Add+RMSNorm layers"
        )
    return {"mlps": mlps, "attns": attns, "layers": layers}
