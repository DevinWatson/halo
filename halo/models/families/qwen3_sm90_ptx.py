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
import os
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast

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
_CUDAGRAPH_MIN_FREE_BYTES = 24 * (1024**3)


def _is_single_doc_varlen(B: int, S: int, kwargs: dict) -> bool:
    """True when the collator emitted single_row_varlen_kwargs for an unpadded [1, S] document (0 GPU sync)."""
    if B != 1:
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    return (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.numel() == 2
        and cu_k.numel() == 2
        and kwargs.get("max_length_q") == S
        and kwargs.get("max_length_k") == S
    )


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
    no_varlen = (
        ("cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs)
        or _is_single_doc_varlen(B, S, kwargs)
    )
    use_fast_fa3 = (
        self._halo_fa3_fn is not None
        and attention_mask is None
        and not has_cache
        and not kwargs.get("output_attentions", False)
        and TREE_ATTENTION_KEY not in kwargs
        and no_varlen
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
        layer._halo_in_eps = _norm_eps(layer.input_layernorm)
        layer._halo_post_eps = _norm_eps(layer.post_attention_layernorm)
        layer.forward = MethodType(_make_layer_fwd(is_first=(idx == 0)), layer)
        setattr(layer, _FUSED_MARKER, True)
    final_norm._halo_final_eps = _norm_eps(final_norm)
    final_norm.forward = MethodType(_fused_final_norm_forward, final_norm)
    setattr(final_norm, _FUSED_MARKER, True)
    return len(layers)


def _fast_attn_bshd(attn: nn.Module, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    B, S, _ = hidden_states.shape
    qkv = F.linear(hidden_states, attn.qkv_weight)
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
    attn_out = attn._halo_fa3_fn(q, k, v, attn.scaling, attn._halo_fa_det)
    return F.linear(attn_out.reshape(B, S, -1), attn.o_proj.weight)


class _Qwen3FastBackbone(nn.Module):
    """Tight 36-layer + final-norm runner (zero per-layer Python dispatch, CUDA-graph capturable)."""

    def __init__(self, layers: nn.ModuleList, final_norm: nn.Module) -> None:
        super().__init__()
        self.layers = layers
        self.norm = final_norm
        self._final_eps = float(getattr(final_norm, "_halo_final_eps", _norm_eps(final_norm)))

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        layers = self.layers
        residual = hidden_states
        normed = ptx_rmsnorm(hidden_states, layers[0].input_layernorm.weight, layers[0]._halo_in_eps, mul_in_fp32=False)
        mlp_out = hidden_states
        for idx, layer in enumerate(layers):
            if idx > 0:
                normed, residual = ptx_fused_add_rmsnorm(
                    mlp_out, residual, layer.input_layernorm.weight, layer._halo_in_eps, mul_in_fp32=False
                )
            attn_out = _fast_attn_bshd(layer.self_attn, normed, cos, sin)
            mlp_in, residual = ptx_fused_add_rmsnorm(
                attn_out, residual, layer.post_attention_layernorm.weight, layer._halo_post_eps, mul_in_fp32=False
            )
            mlp_out = ptx_fused_packed_swiglu_mlp(mlp_in, layer.mlp.gate_up_weight, layer.mlp.down_proj.weight)
        final_normed, _ = ptx_fused_add_rmsnorm(mlp_out, residual, self.norm.weight, self._final_eps, mul_in_fp32=False)
        return final_normed


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    )


def _install_qwen3_backbone_fastpath(backbone: nn.Module) -> bool:
    """Wrap Qwen3Model.forward with a tight fused-layer loop + optional static CUDA Graph replay."""
    if getattr(backbone, _FUSED_MARKER, False):
        return False
    layers = getattr(backbone, "layers", None)
    final_norm = getattr(backbone, "norm", None)
    embed_tokens = getattr(backbone, "embed_tokens", None)
    rotary_emb = getattr(backbone, "rotary_emb", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or len(layers) == 0
        or final_norm is None
        or embed_tokens is None
        or rotary_emb is None
    ):
        return False
    for layer in layers:
        if not (
            getattr(layer, _FUSED_MARKER, False)
            and getattr(layer.mlp, _FUSED_MARKER, False)
            and getattr(layer.self_attn, _FUSED_MARKER, False)
            and getattr(layer.self_attn, "_halo_fa3_fn", None) is not None
        ):
            return False

    orig_forward = backbone.forward
    # Keep runner in closure (never attach as submodule attribute so state_dict() keys remain untouched).
    runner = _Qwen3FastBackbone(layers, final_norm)
    runner_params = tuple(runner.parameters())
    pos_ids_cache: dict[tuple[int, int], torch.Tensor] = {}
    seen_steps: dict[tuple[int, int, torch.dtype, int], int] = {}
    graph_cache: dict[tuple[int, int, torch.dtype, int], object] = {}
    graph_disabled: set[tuple[int, int, torch.dtype, int]] = set()
    enable_cudagraph = os.environ.get("HALO_QWEN3_CUDAGRAPH", "1") != "0"

    def _layers_have_hooks() -> bool:
        if _has_module_hooks(final_norm):
            return True
        for layer in layers:
            if _has_module_hooks(layer) or _has_module_hooks(layer.self_attn) or _has_module_hooks(layer.mlp):
                return True
        return False

    def _fused_backbone_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        eff_use_cache = bool(use_cache) if use_cache is not None else bool(getattr(self.config, "use_cache", False))
        can_fast = (
            input_ids is not None
            and inputs_embeds is None
            and position_ids is None
            and past_key_values is None
            and kwargs.get("cache") is None
            and not eff_use_cache
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_hidden_states", False)
            and TREE_ATTENTION_KEY not in kwargs
            and not getattr(self, "gradient_checkpointing", False)
            and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
            and input_ids.is_cuda
            and not _layers_have_hooks()
        )
        if can_fast:
            B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
            if _is_single_doc_varlen(B, S, kwargs):
                unpadded = True
            elif "cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs:
                if attention_mask is None:
                    unpadded = True
                elif isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and attention_mask.shape == (B, S):
                    unpadded = bool(attention_mask.all().item())
                else:
                    unpadded = False
            else:
                unpadded = False
        else:
            unpadded = False

        if not unpadded:
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.embed_tokens(input_ids)
        dev_idx = hidden_states.device.index
        pos_key = (S, dev_idx)
        pos_ids = pos_ids_cache.get(pos_key)
        if pos_ids is None:
            pos_ids = torch.arange(S, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
            pos_ids_cache[pos_key] = pos_ids
        cos, sin = self.rotary_emb(hidden_states, pos_ids)

        if (
            enable_cudagraph
            and self.training
            and torch.is_grad_enabled()
            and hidden_states.requires_grad
            and not torch.cuda.is_current_stream_capturing()
        ):
            gkey = (B, S, hidden_states.dtype, dev_idx)
            graphed = graph_cache.get(gkey)
            if graphed is not None:
                out = graphed(hidden_states, cos, sin)
                return BaseModelOutputWithPast(last_hidden_state=out)

            step_seen = seen_steps.get(gkey, 0)
            seen_steps[gkey] = step_seen + 1
            # Step 0 runs eager (fast TTFS + cuBLAS/FA3 warmup + optimizer state allocation);
            # Step 1 attempts static 36-layer CUDA Graph capture when ample VRAM headroom exists.
            if step_seen == 1 and gkey not in graph_disabled and len(graph_cache) == 0:
                free_bytes, _ = torch.cuda.mem_get_info(hidden_states.device)
                if free_bytes >= _CUDAGRAPH_MIN_FREE_BYTES and all(p.grad is None for p in runner_params):
                    try:
                        torch.cuda.synchronize(hidden_states.device)
                        torch.cuda.empty_cache()
                        h_s = hidden_states.detach().clone().requires_grad_(True)
                        c_s = cos.detach().clone()
                        s_s = sin.detach().clone()
                        graphed_fn = torch.cuda.make_graphed_callables(
                            runner,
                            (h_s, c_s, s_s),
                            num_warmup_iters=2,
                            allow_unused_input=True,
                        )
                        del h_s, c_s, s_s
                        graph_cache[gkey] = graphed_fn
                        if is_global_main_process():
                            logger.info(
                                f"✓ Qwen3 SM90A static 36-layer CUDA Graph captured for shape=({B}, {S}) "
                                f"(free_vram={free_bytes / (1024**3):.1f} GiB)"
                            )
                        out = graphed_fn(hidden_states, cos, sin)
                        return BaseModelOutputWithPast(last_hidden_state=out)
                    except Exception as exc:
                        graph_disabled.add(gkey)
                        if is_global_main_process():
                            logger.info(f"Qwen3 CUDA Graph capture skipped for ({B}, {S}): {exc}")
                else:
                    graph_disabled.add(gkey)

        out = runner(hidden_states, cos, sin)
        return BaseModelOutputWithPast(last_hidden_state=out)

    backbone.forward = MethodType(_fused_backbone_forward, backbone)
    setattr(backbone, _FUSED_MARKER, True)
    return True


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Install Qwen3 dense SM90A PTX fusions (packed MLP, packed QKV+QKNorm+RoPE+FA3, Add+RMSNorm chain, fast backbone)."""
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
    fast_backbone = int(_install_qwen3_backbone_fastpath(backbone))

    if is_global_main_process() and (mlps or attns or layers):
        logger.info(
            f"✓ Qwen3 SM90A PTX fusions installed: {mlps} packed SwiGLU MLPs (recompute-H), "
            f"{attns} packed QKV+QKNorm+RoPE+FA3 BSHD attentions, {layers} fused Add+RMSNorm layers, "
            f"fast_backbone={fast_backbone}"
        )
    return {"mlps": mlps, "attns": attns, "layers": layers, "fast_backbone": fast_backbone}
