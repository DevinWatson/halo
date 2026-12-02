"""GptOss Hopper sm_90a PTX model-level fusions:
1. Fused ResidualAdd + PostAttentionRMSNorm (`ptx_fused_add_rmsnorm`) in `GptOssDecoderLayer`,
   eliminating 24 HBM read/write round-trips in fwd + 24 in bwd (0 B spills, 0 atomics).
2. Zero-Transpose Direct BSHD (`seq_first=True`) PTX Q+K RoPE + Zero-Copy Strided Fused KV/QKV GEMM
   + Direct Hopper FA3 in `GptOssAttention` when sinks are neutralized (`reset_sinks: true`) and mask
   is dense causal, eliminating 144 BHSD<->BSHD transpose copies/step and skinny KV GEMM launches.
3. 1-Warp-Per-Token Pure sm_90a PTX `GptOssTopKRouter` (`sm90_gptoss_topk_softmax`), preserving all
   PyTorch router forward hooks while eliminating PyTorch topk + softmax launches per MoE layer.
"""
from __future__ import annotations

import functools
import inspect
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_sm90_ptx_flash import sm90_gptoss_topk_softmax
from halo.kernels.sm90_ptx_norms_and_loss import ptx_fused_add_rmsnorm, ptx_rope_qk
from halo.models.gradient_checkpointing import patch_layer_forward

_FA3_FUNC = None
_FA3_VARLEN_FUNC = None
_FA3_CHECKED = False
_FA3_SUPPORTS_DET = False
_FA3_VARLEN_SUPPORTS_DET = False


def _get_fa3_funcs():
    global _FA3_FUNC, _FA3_VARLEN_FUNC, _FA3_CHECKED, _FA3_SUPPORTS_DET, _FA3_VARLEN_SUPPORTS_DET
    if _FA3_CHECKED:
        return _FA3_FUNC, _FA3_SUPPORTS_DET, _FA3_VARLEN_FUNC, _FA3_VARLEN_SUPPORTS_DET
    _FA3_CHECKED = True
    for mod_name in ("flash_attn_interface", "flash_attn_3"):
        try:
            mod = __import__(mod_name)
            fn = getattr(mod, "flash_attn_func", None)
            vfn = getattr(mod, "flash_attn_varlen_func", None)
            if fn is not None:
                _FA3_FUNC = fn
                _FA3_VARLEN_FUNC = vfn
                try:
                    _FA3_SUPPORTS_DET = "deterministic" in inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    _FA3_SUPPORTS_DET = False
                if vfn is not None:
                    try:
                        _FA3_VARLEN_SUPPORTS_DET = "deterministic" in inspect.signature(vfn).parameters
                    except (TypeError, ValueError):
                        _FA3_VARLEN_SUPPORTS_DET = False
                break
        except ImportError:
            continue
    return _FA3_FUNC, _FA3_SUPPORTS_DET, _FA3_VARLEN_FUNC, _FA3_VARLEN_SUPPORTS_DET


def _is_plain_local_linear(mod: object) -> bool:
    if type(mod) is not nn.Linear:
        return False
    if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks:
        return False
    w = mod.weight
    if hasattr(w, "_local_tensor"):
        return False
    b = mod.bias
    if b is not None and hasattr(b, "_local_tensor"):
        return False
    return True


def _patch_gpt_oss_attention() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssAttention", None)
    if cls is None or getattr(cls, "_halo_gptoss_bshd_attn_patched", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def fast_bshd_attention_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        **kwargs,
    ):
        past_kv = past_key_values if past_key_values is not None else kwargs.get("past_key_value")
        fa3_func, supports_det, fa3_varlen_func, varlen_supports_det = _get_fa3_funcs()
        cu_q = kwargs.get("cu_seq_lens_q")
        cu_k = kwargs.get("cu_seq_lens_k")
        max_q = kwargs.get("max_length_q")
        max_k = kwargs.get("max_length_k")
        bsz, q_len, _ = hidden_states.shape
        is_single_doc_varlen = (
            cu_q is not None
            and bsz == 1
            and cu_q.numel() == 2
            and max_q == q_len
            and (max_k is None or max_k == q_len)
        )
        is_packed_varlen = (
            cu_q is not None
            and not is_single_doc_varlen
            and bsz == 1
            and fa3_varlen_func is not None
            and cu_k is not None
            and max_q is not None
            and max_k is not None
        )
        can_fast_fa3 = (
            fa3_func is not None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and past_kv is None
            and attention_mask is None
            and not kwargs.get("output_attentions", False)
            and (cu_q is None or is_single_doc_varlen or is_packed_varlen)
            and getattr(self, "_halo_sinks_neutralized", False)
            and getattr(getattr(self, "config", None), "_attn_implementation", None) == "flash_attention_3"
        )
        if can_fast_fa3:
            head_dim = int(self.head_dim)
            n_tokens = bsz * q_len
            qp, kp, vp = self.q_proj, self.k_proj, self.v_proj
            # Zero-copy strided BSHD [B, S, H, D] fused projections:
            # - M >= 8192: fuse Q+K+V (saves 2x hidden_states HBM round-trips + 2 GEMM launches)
            # - M < 8192: fuse skinny K+V (N=512+512->1024, only 5.9 MB weight concat vs 47+ MB saved)
            if (
                _is_plain_local_linear(kp)
                and _is_plain_local_linear(vp)
                and kp.weight.dtype == vp.weight.dtype == hidden_states.dtype
                and (kp.bias is None) == (vp.bias is None)
            ):
                kv_dim = kp.out_features
                if (
                    n_tokens >= 8192
                    and _is_plain_local_linear(qp)
                    and qp.weight.dtype == hidden_states.dtype
                    and (qp.bias is None) == (kp.bias is None)
                ):
                    q_dim = qp.out_features
                    w_qkv = torch.cat((qp.weight, kp.weight, vp.weight), dim=0)
                    b_qkv = (
                        torch.cat((qp.bias, kp.bias, vp.bias), dim=0)
                        if qp.bias is not None
                        else None
                    )
                    qkv = F.linear(hidden_states, w_qkv, b_qkv)
                    q = qkv[..., :q_dim].view(bsz, q_len, -1, head_dim)
                    k = qkv[..., q_dim : q_dim + kv_dim].view(bsz, q_len, -1, head_dim)
                    v = qkv[..., q_dim + kv_dim :].view(bsz, q_len, -1, head_dim)
                else:
                    q = qp(hidden_states).view(bsz, q_len, -1, head_dim)
                    w_kv = torch.cat((kp.weight, vp.weight), dim=0)
                    b_kv = torch.cat((kp.bias, vp.bias), dim=0) if kp.bias is not None else None
                    kv = F.linear(hidden_states, w_kv, b_kv)
                    k = kv[..., :kv_dim].view(bsz, q_len, -1, head_dim)
                    v = kv[..., kv_dim:].view(bsz, q_len, -1, head_dim)
            else:
                q = qp(hidden_states).view(bsz, q_len, -1, head_dim)
                k = kp(hidden_states).view(bsz, q_len, -1, head_dim)
                v = vp(hidden_states).view(bsz, q_len, -1, head_dim)
            cos, sin = position_embeddings
            q, k = ptx_rope_qk(q, k, cos, sin, seq_first=True)

            win = getattr(self, "sliding_window", None)
            window_size = (int(win) - 1, 0) if (isinstance(win, int) and win > 0) else (-1, -1)
            fa_kwargs = {
                "softmax_scale": float(self.scaling),
                "causal": True,
                "window_size": window_size,
            }
            if is_packed_varlen:
                if varlen_supports_det and os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1":
                    fa_kwargs["deterministic"] = True
                res = fa3_varlen_func(
                    q.squeeze(0),
                    k.squeeze(0),
                    v.squeeze(0),
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=int(max_q),
                    max_seqlen_k=int(max_k),
                    **fa_kwargs,
                )
            else:
                if supports_det and os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1":
                    fa_kwargs["deterministic"] = True
                res = fa3_func(q, k, v, **fa_kwargs)
            attn_out = res[0] if isinstance(res, tuple) else res
            return self.o_proj(attn_out.reshape(bsz, q_len, -1)), None

        return orig_forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    cls.forward = fast_bshd_attention_forward
    cls._halo_gptoss_bshd_attn_patched = True


def _patch_gpt_oss_decoder_layer() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssDecoderLayer", None)
    if cls is None or getattr(cls, "_halo_gptoss_fused_norm_patched", False):
        return
    orig_forward = cls.forward
    try:
        ret_ann = str(inspect.signature(orig_forward).return_annotation).lower()
        returns_tuple = "tuple" in ret_ann
    except (TypeError, ValueError):
        returns_tuple = False

    @functools.wraps(orig_forward)
    def fused_decoder_layer_forward(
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
        past_kv = past_key_values if past_key_values is not None else kwargs.get("past_key_value")
        if (
            not hidden_states.is_cuda
            or past_kv is not None
            or use_cache
            or kwargs.get("output_attentions", False)
            or position_embeddings is None
        ):
            return orig_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        post_norm = self.post_attention_layernorm
        eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
        hidden_states, residual = ptx_fused_add_rmsnorm(
            hidden_states,
            residual,
            post_norm.weight,
            eps,
            mul_in_fp32=True,
        )
        mlp = self.mlp
        if (
            getattr(mlp, "ep_size", 0) == 1
            and getattr(mlp, "expert_tp_size", 0) == 1
            and getattr(mlp, "_use_grouped_mm", False)
            and hasattr(mlp, "gate_up_proj")
        ):
            mlp_out = mlp(hidden_states, _fused_residual=residual)
            hidden_states = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
        else:
            mlp_out = mlp(hidden_states)
            hidden_states = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
            hidden_states = residual + hidden_states
        return (hidden_states,) if returns_tuple else hidden_states

    patch_layer_forward(cls, fused_decoder_layer_forward)
    cls._halo_gptoss_fused_norm_patched = True


def _patch_gpt_oss_router() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssTopKRouter", None)
    if cls is None or getattr(cls, "_halo_gptoss_ptx_router_patched", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def ptx_router_forward(self, hidden_states: torch.Tensor):
        w = getattr(self, "weight", None)
        top_k = int(getattr(self, "top_k", 0) or 0)
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and isinstance(w, torch.Tensor)
            and not hasattr(w, "_local_tensor")
            and not hasattr(self, "lora_A")
            and w.dim() == 2
            and w.shape[0] <= 64
            and 1 <= top_k <= min(8, int(w.shape[0]))
        ):
            flat = hidden_states.reshape(-1, int(w.shape[1]))
            b = getattr(self, "bias", None)
            if b is not None and hasattr(b, "_local_tensor"):
                return orig_forward(self, hidden_states)
            if w.dtype != flat.dtype:
                flat = flat.to(w.dtype)
            b_arg = None if b is None else (b if b.dtype == flat.dtype else b.to(flat.dtype))
            router_logits = F.linear(flat, w, b_arg)
            router_scores, router_indices = sm90_gptoss_topk_softmax(router_logits, top_k)
            return router_logits, router_scores, router_indices
        return orig_forward(self, hidden_states)

    cls.forward = ptx_router_forward
    cls._halo_gptoss_ptx_router_patched = True


def apply_gpt_oss_patches() -> None:
    """Install GptOss Hopper sm_90a PTX decoder-layer, router, and BSHD attention fusions (idempotent)."""
    _patch_gpt_oss_attention()
    _patch_gpt_oss_decoder_layer()
    _patch_gpt_oss_router()
