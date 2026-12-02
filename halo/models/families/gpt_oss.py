"""GptOss Hopper sm_90a PTX model-level fusions: zero-transpose BSHD PTX RoPE + direct & exact
live/trainable-sink Hopper FA3 attention (dense, packed varlen, and 2D padded DPO/SMPO/GRPO)."""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
from typing import Any

import torch
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_sm90_ptx import (
    get_gpt_oss_ptx_ext,
    ptx_rope_qk,
    sm90_live_sink_grad_bwd,
    sm90_live_sink_rescale_fwd,
)

_fa3_state: dict[str, Any] = {
    "checked": False,
    "func": None,
    "varlen_func": None,
    "bwd_func": None,
    "varlen_bwd_func": None,
    "supports_det": False,
    "varlen_supports_det": False,
    "bwd_params": frozenset(),
    "varlen_bwd_params": frozenset(),
}


def _sig_params(fn) -> frozenset[str]:
    if fn is None:
        return frozenset()
    if (schema := getattr(getattr(fn, "_opoverload", None) or fn, "_schema", None)) is not None:
        return frozenset(a.name for a in schema.arguments)
    with contextlib.suppress(TypeError, ValueError):
        return frozenset(inspect.signature(fn).parameters)
    return frozenset()


def _unpad_2d_qkv(q, k, v, mask):
    bsz, q_len = mask.shape
    seqlens = mask.sum(dim=-1, dtype=torch.int32)
    idx = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    max_s = int(seqlens.max().item()) if idx.numel() > 0 else 0
    cu = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    qu, ku, vu = (t.reshape(bsz * q_len, t.shape[2], t.shape[3]).index_select(0, idx) for t in (q, k, v))
    return qu, ku, vu, idx, cu, max_s


def _pad_2d_out(out_u, idx, bsz: int, q_len: int):
    return (
        out_u.new_zeros((bsz * q_len, out_u.shape[1], out_u.shape[2]))
        .index_copy_(0, idx, out_u)
        .view(bsz, q_len, out_u.shape[1], out_u.shape[2])
    )


def _get_fa3_state() -> dict[str, Any]:
    if _fa3_state["checked"]:
        return _fa3_state
    _fa3_state["checked"] = True
    for mod_name in ("flash_attn_interface", "flash_attn_3"):
        with contextlib.suppress(ImportError):
            mod = __import__(mod_name)
            if (fn := getattr(mod, "flash_attn_func", None)) is None:
                continue
            vfn, bfn = getattr(mod, "flash_attn_varlen_func", None), getattr(mod, "_flash_attn_backward", None)
            vbfn, bp = getattr(mod, "_flash_attn_varlen_backward", None), _sig_params(bfn)
            vbfn, vp = (bfn, bp) if (vbfn is None and "cu_seqlens_q" in bp) else (vbfn, _sig_params(vbfn))
            _fa3_state.update(
                func=fn,
                varlen_func=vfn,
                bwd_func=bfn,
                varlen_bwd_func=vbfn,
                supports_det="deterministic" in _sig_params(fn),
                varlen_supports_det="deterministic" in _sig_params(vfn),
                bwd_params=bp,
                varlen_bwd_params=vp,
            )
            break
    return _fa3_state


def _call_fa3_fwd(fa3, q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, return_probs: bool):
    kw: dict[str, Any] = {"softmax_scale": float(scale), "causal": True, "window_size": win}
    if return_probs:
        kw["return_attn_probs"] = True
    if is_varlen:
        if fa3["varlen_supports_det"] and det:
            kw["deterministic"] = True
        return fa3["varlen_func"](
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=int(max_q), max_seqlen_k=int(max_k), **kw
        )
    if fa3["supports_det"] and det:
        kw["deterministic"] = True
    return fa3["func"](q, k, v, **kw)


def _call_fa3_bwd(bwd_fn, params, dout, q, k, v, out_sink, lse_sink, scale, win, det, cu_q, cu_k, max_q, max_k):
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    pm = {
        "dout": dout,
        "q": q,
        "k": k,
        "v": v,
        "out": out_sink,
        "softmax_lse": lse_sink,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "seqused_q": None,
        "seqused_k": None,
        "sequed_q": None,
        "sequed_k": None,
        "max_seqlen_q": int(max_q) if max_q is not None else None,
        "max_seqlen_k": int(max_k) if max_k is not None else None,
        "dq": dq,
        "dk": dk,
        "dv": dv,
        "softmax_scale": scale,
        "causal": True,
        "is_causal": True,
        "window_size": win,
        "window_size_left": win[0],
        "window_size_right": win[1],
        "softcap": 0.0,
        "deterministic": det,
    }
    if (schema := getattr(getattr(bwd_fn, "_opoverload", None) or bwd_fn, "_schema", None)) is not None:
        res = bwd_fn(*[pm.get(a.name, a.default_value) for a in schema.arguments])
    else:
        kw = {k: v for k, v in pm.items() if k in params and k not in ("dout", "q", "k", "v", "out", "softmax_lse")}
        res = bwd_fn(dout, q, k, v, out_sink, lse_sink, **kw)
    if isinstance(res, tuple) and len(res) >= 3 and isinstance(res[0], torch.Tensor):
        return res[0], res[1], res[2]
    return dq, dk, dv


class _SM90GptOssLiveSinkFA3Fn(torch.autograd.Function):
    """Exact ``(O_sink, LSE_sink)`` Hopper FA3 wrapper for live & trainable attention sinks (v_0 = 0 identity)."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k) -> torch.Tensor:
        with torch.no_grad():
            res = _call_fa3_fwd(_get_fa3_state(), q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, True)
            o_sink, lse_sink = sm90_live_sink_rescale_fwd(res[0], res[1], sinks, lse_is_varlen=is_varlen)
        ctx.save_for_backward(q, k, v, o_sink, lse_sink, sinks, cu_q, cu_k)
        ctx.meta = (float(scale), win, bool(det), bool(is_varlen), max_q, max_k)
        return o_sink

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, o_sink, lse_sink, sinks, cu_q, cu_k = ctx.saved_tensors
        scale, win, det, is_varlen, max_q, max_k = ctx.meta
        fa3, dout_c = _get_fa3_state(), dout.contiguous()
        bfn = fa3["varlen_bwd_func"] if is_varlen else fa3["bwd_func"]
        bp = fa3["varlen_bwd_params"] if is_varlen else fa3["bwd_params"]
        dq, dk, dv = _call_fa3_bwd(
            bfn, bp, dout_c, q, k, v, o_sink, lse_sink, scale, win, det, cu_q, cu_k, max_q, max_k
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
        if any(getattr(p, "is_shard", lambda: False)() for p in getattr(sinks, "placements", ())):
            return None
        return to_local()
    return sinks


def _prepare_packed_varlen(pos: Any, bsz: int, q_len: int):
    if bsz != 1 or not isinstance(pos, torch.Tensor) or pos.ndim != 2 or pos.shape != (bsz, q_len) or q_len <= 1:
        return False
    resets = pos[:, 1:] <= pos[:, :-1]
    if not bool(resets.any().item()):
        return False
    is_start = torch.zeros((bsz, q_len), dtype=torch.bool, device=pos.device)
    is_start[:, 0] = True
    is_start[:, 1:] = resets
    starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).flatten().to(torch.int32)
    cu = torch.cat((starts, torch.tensor([bsz * q_len], dtype=torch.int32, device=pos.device)))
    return cu, int(cu.diff().max().item())


def _patch_gpt_oss_model_raw_mask() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssModel", None)
    if cls is None or getattr(cls, "_halo_gptoss_raw_mask_patched", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def forward_with_raw_mask(self, *args, **kwargs):
        attn_impl = getattr(getattr(self, "config", None), "_attn_implementation", None)
        if attn_impl == "flex_attention" and "_halo_raw_attn_mask" not in kwargs:
            kwargs["_halo_raw_attn_mask"] = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        if attn_impl in ("flash_attention_3", "flex_attention") and "_halo_packed_varlen" not in kwargs:
            pos = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
            if isinstance(pos, torch.Tensor) and pos.ndim == 2:
                kwargs["_halo_packed_varlen"] = _prepare_packed_varlen(pos, pos.shape[0], pos.shape[1])
        return orig_forward(self, *args, **kwargs)

    cls.forward = forward_with_raw_mask
    cls._halo_gptoss_raw_mask_patched = True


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
        raw_mask = kwargs.pop("_halo_raw_attn_mask", None)
        pvl = kwargs.pop("_halo_packed_varlen", None)
        past_kv = past_key_values if past_key_values is not None else kwargs.get("past_key_value")
        fa3 = _get_fa3_state()
        cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
        max_q, max_k = kwargs.get("max_length_q"), kwargs.get("max_length_k")
        bsz, q_len, _ = hidden_states.shape
        attn_impl = getattr(getattr(self, "config", None), "_attn_implementation", None)
        eff_mask = raw_mask if (attn_impl == "flex_attention" and attention_mask is not None) else attention_mask
        if cu_q is None and eff_mask is None:
            if isinstance(pvl, tuple):
                cu_q = cu_k = pvl[0]
                max_q = max_k = pvl[1]
            elif pvl is None:
                pvl2 = _prepare_packed_varlen(kwargs.get("position_ids"), bsz, q_len)
                if isinstance(pvl2, tuple):
                    cu_q = cu_k = pvl2[0]
                    max_q = max_k = pvl2[1]
        single_doc = (
            cu_q is not None
            and bsz == 1
            and cu_q.numel() == 2
            and max_q == q_len
            and (max_k is None or max_k == q_len)
        )
        packed_vl = (
            cu_q is not None
            and not single_doc
            and fa3["varlen_func"] is not None
            and cu_k is not None
            and max_q is not None
            and max_k is not None
        )
        sinks_neutral = bool(getattr(self, "_halo_sinks_neutralized", False))
        sinks_t = None if sinks_neutral else _unwrap_replicated_sinks(getattr(self, "sinks", None))
        padded_2d = (
            isinstance(eff_mask, torch.Tensor)
            and eff_mask.ndim == 2
            and eff_mask.shape == (bsz, q_len)
            and fa3["varlen_func"] is not None
        )
        need_vl = packed_vl or padded_2d
        bwd_ok = (not torch.is_grad_enabled()) or (
            (fa3["varlen_bwd_func"] is not None) if need_vl else (fa3["bwd_func"] is not None)
        )
        base_ok = (
            fa3["func"] is not None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and past_kv is None
            and not kwargs.get("output_attentions", False)
            and (eff_mask is None or padded_2d)
            and (cu_q is None or single_doc or packed_vl)
        )
        can_neutral = base_ok and sinks_neutral and attn_impl == "flash_attention_3" and not padded_2d
        can_live = (
            base_ok
            and not sinks_neutral
            and sinks_t is not None
            and bwd_ok
            and attn_impl in ("flash_attention_3", "flex_attention")
        )
        if can_neutral or can_live:
            hd = int(self.head_dim)
            q = self.q_proj(hidden_states).view(bsz, q_len, -1, hd)
            k = self.k_proj(hidden_states).view(bsz, q_len, -1, hd)
            v = self.v_proj(hidden_states).view(bsz, q_len, -1, hd)
            q, k = ptx_rope_qk(q, k, position_embeddings[0], position_embeddings[1], seq_first=True)
            win = getattr(self, "sliding_window", None)
            window_size = (int(win) - 1, 0) if (isinstance(win, int) and win > 0) else (-1, -1)
            det = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"
            scale = float(self.scaling)
            if can_live and sinks_t is not None:
                if padded_2d:
                    qu, ku, vu, idx_q, cu, max_s = _unpad_2d_qkv(q, k, v, eff_mask)
                    if idx_q.numel() == 0:
                        attn_out = q.new_zeros(q.shape)
                    else:
                        out_u = _SM90GptOssLiveSinkFA3Fn.apply(
                            qu, ku, vu, sinks_t, scale, window_size, det, True, cu, cu, max_s, max_s
                        )
                        attn_out = _pad_2d_out(out_u, idx_q, bsz, q_len)
                elif packed_vl:
                    q0, k0, v0 = (
                        q.reshape(-1, q.shape[2], hd),
                        k.reshape(-1, k.shape[2], hd),
                        v.reshape(-1, v.shape[2], hd),
                    )
                    attn_out = _SM90GptOssLiveSinkFA3Fn.apply(
                        q0, k0, v0, sinks_t, scale, window_size, det, True, cu_q, cu_k, int(max_q), int(max_k)
                    )
                else:
                    attn_out = _SM90GptOssLiveSinkFA3Fn.apply(
                        q, k, v, sinks_t, scale, window_size, det, False, None, None, None, None
                    )
            else:
                q0, k0, v0 = (
                    (q.reshape(-1, q.shape[2], hd), k.reshape(-1, k.shape[2], hd), v.reshape(-1, v.shape[2], hd))
                    if packed_vl
                    else (q, k, v)
                )
                res = _call_fa3_fwd(
                    fa3, q0, k0, v0, scale, window_size, det, packed_vl, cu_q, cu_k, max_q, max_k, False
                )
                attn_out = res[0] if isinstance(res, tuple) else res
            return self.o_proj(attn_out.reshape(bsz, q_len, -1)), None

        return orig_forward(
            self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs
        )

    cls.forward = fast_bshd_attention_forward
    cls._halo_gptoss_bshd_attn_patched = True


def _patch_gpt_oss_rmsnorm() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssRMSNorm", None)
    if (
        cls is None
        or getattr(cls, "_halo_gptoss_rmsnorm_patched", False)
        or getattr(cls, "_halo_liger_patched_role", None)
    ):
        return

    def fast_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w, eps, shp = self.weight, float(self.variance_epsilon), (hidden_states.shape[-1],)
        if w.dtype != hidden_states.dtype:
            return F.rms_norm(hidden_states.float(), shp, w.float(), eps).type_as(hidden_states)
        return F.rms_norm(hidden_states, shp, w, eps)

    cls.forward = fast_rmsnorm_forward
    cls._halo_gptoss_rmsnorm_patched = True


def apply_gpt_oss_patches() -> None:
    """Install GptOss Hopper sm_90a PTX BSHD, RMSNorm, & live-sink FA3 attention fusions (idempotent)."""
    _patch_gpt_oss_rmsnorm()
    _patch_gpt_oss_model_raw_mask()
    _patch_gpt_oss_attention()
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
        get_gpt_oss_ptx_ext()
