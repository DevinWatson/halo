"""Hopper SM90A PTX fusions for dense Qwen3 (packed MLP/QKV, BSHD FA3 dense/varlen, Add+RMSNorm)."""

from __future__ import annotations

import functools
import inspect
import logging
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.sm90_ptx_norms_and_loss import (
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    ptx_rmsnorm,
    warm_core_ptx_ext,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FUSED_MARKER = "_halo_qwen3_sm90_ptx_fused"


@functools.lru_cache(maxsize=2)
def _get_fa3_bshd_fn():
    """Return a thin wrapper around FA3's dense `flash_attn_func` (direct BSHD)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=False)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, deterministic: bool) -> torch.Tensor:
        out = (
            fn(q, k, v, softmax_scale=scaling, causal=True, deterministic=deterministic)
            if has_det
            else fn(q, k, v, softmax_scale=scaling, causal=True)
        )
        return out[0] if isinstance(out, tuple) else out

    return _call


@functools.lru_cache(maxsize=2)
def _get_fa3_varlen_fn():
    """Return a thin wrapper around FA3's `flash_attn_varlen_func` (direct BSHD for packed docs)."""
    try:
        fn = flash_kernel("flash_attention_3", varlen=True)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        scaling: float,
        deterministic: bool,
    ) -> torch.Tensor:
        out = (
            fn(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_q,
                max_k,
                softmax_scale=scaling,
                causal=True,
                deterministic=deterministic,
            )
            if has_det
            else fn(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=scaling, causal=True)
        )
        return out[0] if isinstance(out, tuple) else out

    return _call


def _extract_varlen_args(bsz: int, kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    if bsz != 1:
        return None
    cu_q = kwargs.get("cu_seq_lens_q", kwargs.get("cu_seqlens_q"))
    cu_k = kwargs.get("cu_seq_lens_k", kwargs.get("cu_seqlens_k"))
    max_q = kwargs.get("max_length_q", kwargs.get("max_seqlen_q"))
    max_k = kwargs.get("max_length_k", kwargs.get("max_seqlen_k"))
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and isinstance(max_q, int)
        and isinstance(max_k, int)
    ):
        return cu_q, cu_k, max_q, max_k
    return None


def _is_single_doc_varlen(bsz: int, seq_len: int, kwargs: dict) -> bool:
    vargs = _extract_varlen_args(bsz, kwargs)
    if vargs is None:
        return False
    cu_q, cu_k, max_q, max_k = vargs
    return cu_q.numel() == 2 and cu_k.numel() == 2 and max_q == seq_len and max_k == seq_len


def _is_plain_linear_no_bias(mod: object) -> bool:
    if type(mod) is not nn.Linear or mod.bias is not None:
        return False
    w = mod.weight
    return type(w) is nn.Parameter and type(w.data) is torch.Tensor and w.is_floating_point()


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", 1e-6)
    return float(eps)


def _fused_mlp_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    del module, local_metadata
    key = f"{prefix}gate_up_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        half = w.shape[0] // 2
        state_dict[f"{prefix}gate_proj.weight"] = w[:half].contiguous()
        state_dict[f"{prefix}up_proj.weight"] = w[half:].contiguous()


def _fused_mlp_load_pre_hook(
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    gk, uk = f"{prefix}gate_proj.weight", f"{prefix}up_proj.weight"
    if gk in state_dict and uk in state_dict:
        state_dict[f"{prefix}gate_up_weight"] = torch.cat((state_dict.pop(gk), state_dict.pop(uk)), dim=0).contiguous()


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
    if gw.shape != uw.shape or gw.dtype != uw.dtype or gw.dtype != dw.dtype or gw.requires_grad != uw.requires_grad:
        return False

    mlp.gate_up_weight = nn.Parameter(
        torch.cat((gw.data, uw.data), dim=0).contiguous(), requires_grad=gw.requires_grad
    )
    del mlp.gate_proj
    del mlp.up_proj
    mlp._register_state_dict_hook(_fused_mlp_state_dict_hook)
    mlp._register_load_state_dict_pre_hook(_fused_mlp_load_pre_hook)
    mlp.forward = MethodType(_fused_mlp_forward, mlp)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fused_attn_state_dict_hook(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    del local_metadata
    key = f"{prefix}qkv_weight"
    if key in state_dict:
        w = state_dict.pop(key)
        q_dim = module._halo_num_q_heads * module._halo_head_dim
        kv_dim = module._halo_num_kv_heads * module._halo_head_dim
        state_dict[f"{prefix}q_proj.weight"] = w[:q_dim].contiguous()
        state_dict[f"{prefix}k_proj.weight"] = w[q_dim : q_dim + kv_dim].contiguous()
        state_dict[f"{prefix}v_proj.weight"] = w[q_dim + kv_dim :].contiguous()


def _fused_attn_load_pre_hook(
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    qk, kk, vk = f"{prefix}q_proj.weight", f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"
    if qk in state_dict and kk in state_dict and vk in state_dict:
        state_dict[f"{prefix}qkv_weight"] = torch.cat(
            (state_dict.pop(qk), state_dict.pop(kk), state_dict.pop(vk)), dim=0
        ).contiguous()


def _fast_attn_bshd(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    varlen_args: tuple[torch.Tensor, torch.Tensor, int, int] | None = None,
) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape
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
    if varlen_args is not None:
        cu_q, cu_k, max_q, max_k = varlen_args
        attn_out = attn._halo_fa3_varlen_fn(
            q.view(seq_len, attn._halo_num_q_heads, attn._halo_head_dim),
            k.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
            v.view(seq_len, attn._halo_num_kv_heads, attn._halo_head_dim),
            cu_q,
            cu_k,
            max_q,
            max_k,
            attn.scaling,
            attn._halo_fa_det,
        )
    else:
        attn_out = attn._halo_fa3_fn(q, k, v, attn.scaling, attn._halo_fa_det)
    return F.linear(attn_out.reshape(bsz, seq_len, -1), attn.o_proj.weight)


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
    bsz, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    has_cache = (past_key_values is not None) or (cache is not None)
    can_fa3 = (
        attention_mask is None
        and not has_cache
        and not kwargs.get("output_attentions", False)
        and TREE_ATTENTION_KEY not in kwargs
        and getattr(self.config, "_attn_implementation", None) == "flash_attention_3"
    )
    if can_fa3:
        single_doc = _is_single_doc_varlen(bsz, seq_len, kwargs)
        no_varlen = ("cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs) or single_doc
        if no_varlen and self._halo_fa3_fn is not None:
            return _fast_attn_bshd(self, hidden_states, cos, sin, varlen_args=None), None
        vargs = _extract_varlen_args(bsz, kwargs)
        if vargs is not None and self._halo_fa3_varlen_fn is not None:
            return _fast_attn_bshd(self, hidden_states, cos, sin, varlen_args=vargs), None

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
    q_bhsd, k_bhsd, v_bhsd = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    active_cache = cache if cache is not None else past_key_values
    if active_cache is not None:
        k_bhsd, v_bhsd = active_cache.update(
            k_bhsd, v_bhsd, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
        )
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
    return F.linear(attn_out.reshape(bsz, seq_len, -1), self.o_proj.weight), attn_weights


def _fuse_qwen3_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_MARKER, False):
        return False
    q_proj, k_proj, v_proj, o_proj = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(attn, "o_proj", None),
    )
    q_norm, k_norm = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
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
    if (
        getattr(attn, "sliding_window", None) is not None
        or float(getattr(attn, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        return False
    qw, kw, vw = q_proj.weight, k_proj.weight, v_proj.weight
    if not (qw.dtype == kw.dtype == vw.dtype and qw.shape[1] == kw.shape[1] == vw.shape[1]):
        return False
    if not (qw.requires_grad == kw.requires_grad == vw.requires_grad):
        return False
    head_dim = int(getattr(attn, "head_dim", 0) or 0)
    if head_dim <= 0 or (qw.shape[0] % head_dim) != 0 or (kw.shape[0] % head_dim) != 0 or kw.shape[0] != vw.shape[0]:
        return False
    q_eps, k_eps = _norm_eps(q_norm), _norm_eps(k_norm)
    if q_eps != k_eps:
        return False

    attn.qkv_weight = nn.Parameter(
        torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous(), requires_grad=qw.requires_grad
    )
    attn._halo_num_q_heads = qw.shape[0] // head_dim
    attn._halo_num_kv_heads = kw.shape[0] // head_dim
    attn._halo_head_dim = head_dim
    attn._halo_qk_eps = q_eps
    attn._halo_fa3_fn = _get_fa3_bshd_fn()
    attn._halo_fa3_varlen_fn = _get_fa3_varlen_fn()
    attn._halo_fa_det = flash_attention_deterministic()
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj
    attn._register_state_dict_hook(_fused_attn_state_dict_hook)
    attn._register_load_state_dict_pre_hook(_fused_attn_load_pre_hook)
    attn.forward = MethodType(_fused_attn_forward, attn)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_qwen3_residual_norms(backbone: nn.Module) -> int:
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
            if is_first:
                residual_box[0] = None
                residual = hidden_states
                normed = ptx_rmsnorm(hidden_states, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False)
            else:
                prev_res = residual_box[0]
                residual_box[0] = None
                if prev_res is not None:
                    normed, residual = ptx_fused_add_rmsnorm(
                        hidden_states, prev_res, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False
                    )
                else:
                    residual = hidden_states
                    normed = ptx_rmsnorm(
                        hidden_states, self.input_layernorm.weight, self._halo_in_eps, mul_in_fp32=False
                    )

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
                attn_out, residual, self.post_attention_layernorm.weight, self._halo_post_eps, mul_in_fp32=False
            )
            mlp_out = self.mlp(mlp_in)
            if not kwargs.get("output_hidden_states", False) and not getattr(self, "gradient_checkpointing", False):
                residual_box[0] = residual
                return mlp_out
            return residual + mlp_out

        return _fused_layer_forward

    def _fused_final_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        prev_res = residual_box[0]
        residual_box[0] = None
        if prev_res is not None:
            normed, _ = ptx_fused_add_rmsnorm(
                hidden_states, prev_res, self.weight, self._halo_final_eps, mul_in_fp32=False
            )
            return normed
        return ptx_rmsnorm(hidden_states, self.weight, self._halo_final_eps, mul_in_fp32=False)

    for idx, layer in enumerate(layers):
        layer._halo_in_eps = _norm_eps(layer.input_layernorm)
        layer._halo_post_eps = _norm_eps(layer.post_attention_layernorm)
        layer.forward = MethodType(_make_layer_fwd(is_first=(idx == 0)), layer)
        setattr(layer, _FUSED_MARKER, True)
    final_norm._halo_final_eps = _norm_eps(final_norm)
    final_norm.forward = MethodType(_fused_final_norm_forward, final_norm)
    setattr(final_norm, _FUSED_MARKER, True)
    return len(layers)


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    )


def _install_qwen3_backbone_fastpath(backbone: nn.Module) -> bool:
    """Wrap Qwen3Model.forward with a tight fused-layer loop for dense and packed FA3 batches."""
    if getattr(backbone, _FUSED_MARKER, False):
        return False
    layers = getattr(backbone, "layers", None)
    final_norm = getattr(backbone, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or len(layers) == 0
        or final_norm is None
        or getattr(backbone, "embed_tokens", None) is None
        or getattr(backbone, "rotary_emb", None) is None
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
    pos_ids_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _layers_have_hooks() -> bool:
        if _has_module_hooks(final_norm):
            return True
        return any(
            _has_module_hooks(layer) or _has_module_hooks(layer.self_attn) or _has_module_hooks(layer.mlp)
            for layer in layers
        )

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
        fast_varlen: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
        use_fast = False
        if can_fast:
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            if _is_single_doc_varlen(bsz, seq_len, kwargs) and position_ids is None:
                use_fast = True
            else:
                vargs = _extract_varlen_args(bsz, kwargs)
                if (
                    vargs is not None
                    and attention_mask is None
                    and layers[0].self_attn._halo_fa3_varlen_fn is not None
                ):
                    use_fast = True
                    fast_varlen = vargs
                elif "cu_seq_lens_q" not in kwargs and "cu_seqlens_q" not in kwargs and position_ids is None:
                    if attention_mask is None or (
                        isinstance(attention_mask, torch.Tensor)
                        and attention_mask.ndim == 2
                        and attention_mask.shape == (bsz, seq_len)
                        and bool(attention_mask.all().item())
                    ):
                        use_fast = True

        if not use_fast:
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
        if position_ids is None:
            seq_len = int(input_ids.shape[1])
            pos_key = (seq_len, int(hidden_states.device.index or 0))
            pos_ids = pos_ids_cache.get(pos_key)
            if pos_ids is None:
                pos_ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
                pos_ids_cache[pos_key] = pos_ids
        else:
            pos_ids = position_ids
        cos, sin = self.rotary_emb(hidden_states, pos_ids)

        residual = hidden_states
        normed = ptx_rmsnorm(
            hidden_states, layers[0].input_layernorm.weight, layers[0]._halo_in_eps, mul_in_fp32=False
        )
        mlp_out = hidden_states
        for idx, layer in enumerate(layers):
            if idx > 0:
                normed, residual = ptx_fused_add_rmsnorm(
                    mlp_out, residual, layer.input_layernorm.weight, layer._halo_in_eps, mul_in_fp32=False
                )
            attn_out = _fast_attn_bshd(layer.self_attn, normed, cos, sin, varlen_args=fast_varlen)
            mlp_in, residual = ptx_fused_add_rmsnorm(
                attn_out, residual, layer.post_attention_layernorm.weight, layer._halo_post_eps, mul_in_fp32=False
            )
            mlp_out = ptx_fused_packed_swiglu_mlp(mlp_in, layer.mlp.gate_up_weight, layer.mlp.down_proj.weight)
        final_normed, _ = ptx_fused_add_rmsnorm(
            mlp_out, residual, final_norm.weight, final_norm._halo_final_eps, mul_in_fp32=False
        )
        return BaseModelOutputWithPast(last_hidden_state=final_normed)

    backbone.forward = MethodType(_fused_backbone_forward, backbone)
    setattr(backbone, _FUSED_MARKER, True)
    return True


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Pre-warm Hopper PTX extension and install dense Qwen3 fusions."""
    if warm_core_ptx_ext() is None:
        return {}
    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    if getattr(cfg, "model_type", None) != "qwen3":
        return {}
    backbone = getattr(base, "model", None)
    if backbone is None or not isinstance(getattr(backbone, "layers", None), nn.ModuleList):
        return {}

    mlps = sum(1 for layer in backbone.layers if hasattr(layer, "mlp") and _fuse_qwen3_mlp(layer.mlp))
    attns = sum(
        1 for layer in backbone.layers if hasattr(layer, "self_attn") and _fuse_qwen3_attention(layer.self_attn)
    )
    layers = _fuse_qwen3_residual_norms(backbone)
    fast_backbone = int(_install_qwen3_backbone_fastpath(backbone))

    if is_global_main_process() and (mlps or attns or layers):
        logger.info(
            f"✓ Qwen3 SM90A PTX fusions installed: {mlps} packed SwiGLU MLPs, "
            f"{attns} packed QKV+QKNorm+RoPE+FA3 BSHD attentions, {layers} fused Add+RMSNorm layers, "
            f"fast_backbone={fast_backbone}"
        )
    return {"mlps": mlps, "attns": attns, "layers": layers, "fast_backbone": fast_backbone}
