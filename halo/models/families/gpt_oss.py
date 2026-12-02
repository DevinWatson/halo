"""GptOss Hopper sm_90a PTX model-level fusions: fused Add+RMSNorm decoder layer,
zero-transpose BSHD PTX RoPE + direct/live-sink FA3 attention, and 1-warp PTX TopK router."""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
from typing import Any

import torch
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_sm90_ptx_flash import (
    _load_sm90_ext,
    sm90_gptoss_topk_softmax,
    sm90_live_sink_grad_bwd,
    sm90_live_sink_rescale_fwd,
)
from halo.kernels.sm90_ptx_norms_and_loss import get_core_ptx_ext, ptx_fused_add_rmsnorm, ptx_rope_qk
from halo.models.gradient_checkpointing import patch_layer_forward

_fa3_state: dict[str, Any] = {"checked": False}


def _get_fa3_state() -> dict[str, Any]:
    if _fa3_state["checked"]:
        return _fa3_state
    _fa3_state["checked"] = True
    _fa3_state.update(
        {
            "func": None,
            "varlen_func": None,
            "bwd_func": None,
            "varlen_bwd_func": None,
            "supports_det": False,
            "varlen_supports_det": False,
            "bwd_params": frozenset(),
            "varlen_bwd_params": frozenset(),
        }
    )
    for mod_name in ("flash_attn_interface", "flash_attn_3"):
        try:
            mod = __import__(mod_name)
            fn = getattr(mod, "flash_attn_func", None)
            vfn = getattr(mod, "flash_attn_varlen_func", None)
            bfn = getattr(mod, "_flash_attn_backward", None)
            vbfn = getattr(mod, "_flash_attn_varlen_backward", None)
            if fn is not None:
                _fa3_state["func"] = fn
                _fa3_state["varlen_func"] = vfn
                _fa3_state["bwd_func"] = bfn
                _fa3_state["varlen_bwd_func"] = vbfn
                with contextlib.suppress(TypeError, ValueError):
                    _fa3_state["supports_det"] = "deterministic" in inspect.signature(fn).parameters
                if vfn is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        _fa3_state["varlen_supports_det"] = "deterministic" in inspect.signature(vfn).parameters
                if bfn is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        bparams = frozenset(inspect.signature(bfn).parameters)
                        _fa3_state["bwd_params"] = bparams
                        if vbfn is None and "cu_seqlens_q" in bparams:
                            _fa3_state["varlen_bwd_func"] = bfn
                            _fa3_state["varlen_bwd_params"] = bparams
                if vbfn is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        _fa3_state["varlen_bwd_params"] = frozenset(inspect.signature(vbfn).parameters)
                break
        except ImportError:
            continue
    return _fa3_state


def _call_fa3_backward(
    bwd_fn,
    params: frozenset[str],
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    softmax_scale: float,
    window_size: tuple[int, int],
    deterministic: bool,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    kw: dict[str, Any] = {}
    if "cu_seqlens_q" in params:
        kw["cu_seqlens_q"] = cu_seqlens_q
    if "cu_seqlens_k" in params:
        kw["cu_seqlens_k"] = cu_seqlens_k
    if "seqused_q" in params:
        kw["seqused_q"] = None
    if "seqused_k" in params:
        kw["seqused_k"] = None
    if "max_seqlen_q" in params:
        kw["max_seqlen_q"] = int(max_seqlen_q) if max_seqlen_q is not None else None
    if "max_seqlen_k" in params:
        kw["max_seqlen_k"] = int(max_seqlen_k) if max_seqlen_k is not None else None
    if "dq" in params:
        kw["dq"] = dq
    if "dk" in params:
        kw["dk"] = dk
    if "dv" in params:
        kw["dv"] = dv
    if "softmax_scale" in params:
        kw["softmax_scale"] = softmax_scale
    if "causal" in params:
        kw["causal"] = True
    if "window_size" in params:
        kw["window_size"] = window_size
    elif "window_size_left" in params and "window_size_right" in params:
        kw["window_size_left"] = window_size[0]
        kw["window_size_right"] = window_size[1]
    if "softcap" in params:
        kw["softcap"] = 0.0
    if "deterministic" in params:
        kw["deterministic"] = deterministic

    res = bwd_fn(dout, q, k, v, out_sink, lse_sink, **kw)
    if isinstance(res, tuple) and len(res) >= 3 and isinstance(res[0], torch.Tensor):
        return res[0], res[1], res[2]
    return dq, dk, dv


class _SM90GptOssLiveSinkFA3Fn(torch.autograd.Function):
    """Exact ``(O_sink, LSE_sink)`` Hopper FA3 wrapper for live & trainable attention sinks (v_0 = 0 identity)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor,
        softmax_scale: float,
        window_size: tuple[int, int],
        deterministic: bool,
        is_varlen: bool,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
    ) -> torch.Tensor:
        fa3 = _get_fa3_state()
        fa_kwargs: dict[str, Any] = {
            "softmax_scale": float(softmax_scale),
            "causal": True,
            "window_size": window_size,
            "return_attn_probs": True,
        }
        with torch.no_grad():
            if is_varlen:
                if fa3["varlen_supports_det"] and deterministic:
                    fa_kwargs["deterministic"] = True
                res = fa3["varlen_func"](
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=int(max_seqlen_q),
                    max_seqlen_k=int(max_seqlen_k),
                    **fa_kwargs,
                )
            else:
                if fa3["supports_det"] and deterministic:
                    fa_kwargs["deterministic"] = True
                res = fa3["func"](q, k, v, **fa_kwargs)
            o_nosink, lse_nosink = res[0], res[1]
            o_sink, lse_sink = sm90_live_sink_rescale_fwd(o_nosink, lse_nosink, sinks, lse_is_varlen=is_varlen)
        ctx.save_for_backward(q, k, v, o_sink, lse_sink, sinks, cu_seqlens_q, cu_seqlens_k)
        ctx.meta = (
            float(softmax_scale),
            window_size,
            bool(deterministic),
            bool(is_varlen),
            max_seqlen_q,
            max_seqlen_k,
        )
        return o_sink

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, o_sink, lse_sink, sinks, cu_q, cu_k = ctx.saved_tensors
        softmax_scale, window_size, deterministic, is_varlen, max_q, max_k = ctx.meta
        fa3 = _get_fa3_state()
        dout_c = dout.contiguous()
        bwd_fn = fa3["varlen_bwd_func"] if is_varlen else fa3["bwd_func"]
        bwd_params = fa3["varlen_bwd_params"] if is_varlen else fa3["bwd_params"]
        dq, dk, dv = _call_fa3_backward(
            bwd_fn,
            bwd_params,
            dout_c,
            q,
            k,
            v,
            o_sink,
            lse_sink,
            softmax_scale,
            window_size,
            deterministic,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
        ds = (
            sm90_live_sink_grad_bwd(dout_c, o_sink, lse_sink, sinks, lse_is_varlen=is_varlen)
            if ctx.needs_input_grad[3]
            else None
        )
        return dq, dk, dv, ds, None, None, None, None, None, None, None, None


def _unwrap_replicated_sinks(sinks: Any) -> torch.Tensor | None:
    if not isinstance(sinks, torch.Tensor):
        return None
    to_local = getattr(sinks, "to_local", None)
    if callable(to_local):
        placements = getattr(sinks, "placements", ())
        if any(getattr(p, "is_shard", lambda: False)() for p in placements):
            return None
        return to_local()
    return sinks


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
        fa3 = _get_fa3_state()
        fa3_func = fa3["func"]
        fa3_varlen_func = fa3["varlen_func"]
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
        attn_impl = getattr(getattr(self, "config", None), "_attn_implementation", None)
        sinks_neutralized = bool(getattr(self, "_halo_sinks_neutralized", False))
        sinks_t = None if sinks_neutralized else _unwrap_replicated_sinks(getattr(self, "sinks", None))
        bwd_ok = (not torch.is_grad_enabled()) or (
            (fa3["varlen_bwd_func"] is not None) if is_packed_varlen else (fa3["bwd_func"] is not None)
        )
        base_ok = (
            fa3_func is not None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and past_kv is None
            and attention_mask is None
            and not kwargs.get("output_attentions", False)
            and (cu_q is None or is_single_doc_varlen or is_packed_varlen)
        )
        can_neutralized_fa3 = base_ok and sinks_neutralized and attn_impl == "flash_attention_3"
        can_live_sink_fa3 = (
            base_ok
            and (not sinks_neutralized)
            and sinks_t is not None
            and bwd_ok
            and attn_impl in ("flash_attention_3", "flex_attention")
        )
        if can_neutralized_fa3 or can_live_sink_fa3:
            head_dim = int(self.head_dim)
            q = self.q_proj(hidden_states).view(bsz, q_len, -1, head_dim)
            k = self.k_proj(hidden_states).view(bsz, q_len, -1, head_dim)
            v = self.v_proj(hidden_states).view(bsz, q_len, -1, head_dim)
            cos, sin = position_embeddings
            q, k = ptx_rope_qk(q, k, cos, sin, seq_first=True)

            win = getattr(self, "sliding_window", None)
            window_size = (int(win) - 1, 0) if (isinstance(win, int) and win > 0) else (-1, -1)
            det = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"

            if can_live_sink_fa3 and sinks_t is not None:
                if is_packed_varlen:
                    attn_out = _SM90GptOssLiveSinkFA3Fn.apply(
                        q.squeeze(0),
                        k.squeeze(0),
                        v.squeeze(0),
                        sinks_t,
                        float(self.scaling),
                        window_size,
                        det,
                        True,
                        cu_q,
                        cu_k,
                        int(max_q),
                        int(max_k),
                    )
                else:
                    attn_out = _SM90GptOssLiveSinkFA3Fn.apply(
                        q,
                        k,
                        v,
                        sinks_t,
                        float(self.scaling),
                        window_size,
                        det,
                        False,
                        None,
                        None,
                        None,
                        None,
                    )
            else:
                fa_kwargs: dict[str, Any] = {
                    "softmax_scale": float(self.scaling),
                    "causal": True,
                    "window_size": window_size,
                }
                if is_packed_varlen:
                    if fa3["varlen_supports_det"] and det:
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
                    if fa3["supports_det"] and det:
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
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
        _load_sm90_ext()
        get_core_ptx_ext()
