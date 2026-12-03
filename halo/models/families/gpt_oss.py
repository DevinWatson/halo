"""GptOss Hopper sm_90a PTX model-level fusions: zero-transpose BSHD PTX RoPE + direct & exact
live/trainable-sink Hopper FA3 attention (dense, packed varlen, and 2D padded DPO/SMPO/GRPO)."""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_sm90_ptx import (
    get_gpt_oss_ptx_ext,
    ptx_add_rmsnorm,
    ptx_rmsnorm,
    ptx_rope_qk,
    replay_linear,
    replay_qkv_linear_rope,
    replay_slot_pop,
    replay_slot_store,
    sm90_live_sink_grad_bwd,
    sm90_live_sink_rescale_fwd,
)
from halo.models.gradient_checkpointing import active_recompute_scope

_fa3_state: dict[str, Any] = {"checked": False}
_FA3_BWD_KEYS = (
    "dout q k v out softmax_lse cu_seqlens_q cu_seqlens_k seqused_q seqused_k sequed_q sequed_k "
    "max_seqlen_q max_seqlen_k dq dk dv softmax_scale causal is_causal window_size window_size_left "
    "window_size_right softcap deterministic"
).split()
_FA3_BWD_POS = frozenset(_FA3_BWD_KEYS[:6])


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
    return *(t.reshape(bsz * q_len, t.shape[2], t.shape[3]).index_select(0, idx) for t in (q, k, v)), idx, cu, max_s


def _pad_2d_out(out_u, idx, bsz: int, q_len: int):
    z = out_u.new_zeros((bsz * q_len, out_u.shape[1], out_u.shape[2]))
    return z.index_copy_(0, idx, out_u).view(bsz, q_len, out_u.shape[1], out_u.shape[2])


def _get_fa3_state() -> dict[str, Any]:
    if _fa3_state["checked"]:
        return _fa3_state
    _fa3_state.update(dict.fromkeys(("func", "varlen_func", "bwd_func", "varlen_bwd_func"), None), checked=True, supports_det=False, varlen_supports_det=False, bwd_params=frozenset(), varlen_bwd_params=frozenset())  # fmt: skip
    for mod_name in ("flash_attn_interface", "flash_attn_3"):
        with contextlib.suppress(ImportError):
            mod = __import__(mod_name)
            if (fn := getattr(mod, "flash_attn_func", None)) is None:
                continue
            vfn, bfn = getattr(mod, "flash_attn_varlen_func", None), getattr(mod, "_flash_attn_backward", None)
            vbfn, bp = getattr(mod, "_flash_attn_varlen_backward", None), _sig_params(bfn)
            vbfn, vp = (bfn, bp) if (vbfn is None and "cu_seqlens_q" in bp) else (vbfn, _sig_params(vbfn))
            _fa3_state.update(func=fn, varlen_func=vfn, bwd_func=bfn, varlen_bwd_func=vbfn, supports_det="deterministic" in _sig_params(fn), varlen_supports_det="deterministic" in _sig_params(vfn), bwd_params=bp, varlen_bwd_params=vp)  # fmt: skip
            break
    return _fa3_state


def _call_fa3_fwd(fa3, q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, return_probs: bool):
    kw: dict[str, Any] = {"softmax_scale": float(scale), "causal": True, "window_size": win}
    if return_probs:
        kw["return_attn_probs"] = True
    if is_varlen:
        if fa3["varlen_supports_det"] and det:
            kw["deterministic"] = True
        return fa3["varlen_func"](q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=int(max_q), max_seqlen_k=int(max_k), **kw)  # fmt: skip
    if fa3["supports_det"] and det:
        kw["deterministic"] = True
    return fa3["func"](q, k, v, **kw)


def _call_fa3_bwd(bwd_fn, params, dout, q, k, v, out_sink, lse_sink, scale, win, det, cu_q, cu_k, max_q, max_k):
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    mq, mk = (int(max_q) if max_q is not None else None), (int(max_k) if max_k is not None else None)
    vals = (
        dout, q, k, v, out_sink, lse_sink, cu_q, cu_k, None, None, None, None, mq, mk,
        dq, dk, dv, scale, True, True, win, win[0], win[1], 0.0, det,
    )  # fmt: skip
    pm = dict(zip(_FA3_BWD_KEYS, vals, strict=True))
    if (schema := getattr(getattr(bwd_fn, "_opoverload", None) or bwd_fn, "_schema", None)) is not None:
        res = bwd_fn(*[pm.get(a.name, a.default_value) for a in schema.arguments])
    else:
        kw = {k: v for k, v in pm.items() if k in params and k not in _FA3_BWD_POS}
        res = bwd_fn(dout, q, k, v, out_sink, lse_sink, **kw)
    ok = isinstance(res, tuple) and len(res) >= 3 and isinstance(res[0], torch.Tensor)
    return (res[0], res[1], res[2]) if ok else (dq, dk, dv)


class _SM90GptOssLiveSinkFA3Fn(torch.autograd.Function):
    """Exact ``(O_sink, LSE_sink)`` Hopper FA3 wrapper for live & trainable attention sinks (v_0 = 0 identity)."""

    @staticmethod
    def forward(
        ctx, q, k, v, sinks, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, replay=None
    ) -> torch.Tensor:
        if replay is not None and replay[1] and "o" in replay[0]:
            o_sink, lse_sink = replay_slot_pop(replay[0])
        else:
            with torch.no_grad():
                res = _call_fa3_fwd(
                    _get_fa3_state(), q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, True
                )
                o_sink, lse_sink = sm90_live_sink_rescale_fwd(res[0], res[1], sinks, lse_is_varlen=is_varlen)
            if replay is not None and replay[2] and not replay[1]:
                replay_slot_store(replay[0], (o_sink.detach(), lse_sink.detach()), o_sink.device)
        ctx.save_for_backward(q, k, v, o_sink, lse_sink, sinks, cu_q, cu_k)
        ctx.meta = (float(scale), win, bool(det), bool(is_varlen), max_q, max_k)
        return o_sink.view_as(o_sink)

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
        return dq, dk, dv, ds, None, None, None, None, None, None, None, None, None


class _SM90ReplayFA3Fn(torch.autograd.Function):
    """Checkpoint-replayable neutralized Hopper FA3 preserving exact saved_tensors across Pass 1 & Pass 2."""

    @staticmethod
    def forward(ctx, q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, replay) -> torch.Tensor:
        if replay is not None and replay[1] and "o" in replay[0]:
            out, lse = replay_slot_pop(replay[0])
        else:
            with torch.no_grad():
                res = _call_fa3_fwd(
                    _get_fa3_state(), q, k, v, scale, win, det, is_varlen, cu_q, cu_k, max_q, max_k, True
                )
                out, lse = res[0], res[1]
            if replay is not None and replay[2] and not replay[1]:
                replay_slot_store(replay[0], (out.detach(), lse.detach()), out.device)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.meta = (float(scale), win, bool(det), bool(is_varlen), max_q, max_k)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        scale, win, det, is_varlen, max_q, max_k = ctx.meta
        fa3 = _get_fa3_state()
        bfn = fa3["varlen_bwd_func"] if is_varlen else fa3["bwd_func"]
        bp = fa3["varlen_bwd_params"] if is_varlen else fa3["bwd_params"]
        dq, dk, dv = _call_fa3_bwd(
            bfn, bp, dout.contiguous(), q, k, v, out, lse, scale, win, det, cu_q, cu_k, max_q, max_k
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def _unwrap_replicated_sinks(sinks: Any) -> torch.Tensor | None:
    if not isinstance(sinks, torch.Tensor):
        return None
    if callable(to_local := getattr(sinks, "to_local", None)):
        sharded = any(getattr(p, "is_shard", lambda: False)() for p in getattr(sinks, "placements", ()))
        return None if sharded else to_local()
    return sinks


def _prepare_packed_varlen(pos: Any, bsz: int, q_len: int):
    if bsz != 1 or not isinstance(pos, torch.Tensor) or pos.ndim != 2 or pos.shape != (bsz, q_len) or q_len <= 1:
        return False
    resets = pos[:, 1:] <= pos[:, :-1]
    if not bool(resets.any().item()):
        return False
    is_start = torch.zeros((bsz, q_len), dtype=torch.bool, device=pos.device)
    is_start[:, 0], is_start[:, 1:] = True, resets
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
            kwargs["_halo_packed_varlen"] = (
                _prepare_packed_varlen(pos, pos.shape[0], pos.shape[1])
                if (isinstance(pos, torch.Tensor) and pos.ndim == 2)
                else False
            )
        return orig_forward(self, *args, **kwargs)

    cls.forward, cls._halo_gptoss_raw_mask_patched = forward_with_raw_mask, True


def _patch_gpt_oss_attention() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssAttention", None)
    if cls is None or getattr(cls, "_halo_gptoss_bshd_attn_patched", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def fast_bshd_attention_forward(
        self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs
    ):
        raw_mask, pvl = kwargs.pop("_halo_raw_attn_mask", None), kwargs.pop("_halo_packed_varlen", None)
        past_kv = past_key_values if past_key_values is not None else kwargs.get("past_key_value")
        fa3, (bsz, q_len, _) = _get_fa3_state(), hidden_states.shape
        cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
        max_q, max_k = kwargs.get("max_length_q"), kwargs.get("max_length_k")
        attn_impl = getattr(getattr(self, "config", None), "_attn_implementation", None)
        eff_mask = raw_mask if (attn_impl == "flex_attention" and attention_mask is not None) else attention_mask
        if cu_q is None and eff_mask is None:
            pv = pvl if isinstance(pvl, tuple) else (_prepare_packed_varlen(kwargs.get("position_ids"), bsz, q_len) if pvl is None else False)  # fmt: skip
            if isinstance(pv, tuple):
                cu_q, cu_k, max_q, max_k = pv[0], pv[0], pv[1], pv[1]
        single_doc = cu_q is not None and bsz == 1 and cu_q.numel() == 2 and max_q == q_len and (max_k is None or max_k == q_len)  # fmt: skip
        vl_ok = fa3["varlen_func"] is not None
        packed_vl = bool(cu_q is not None and not single_doc and vl_ok and cu_k is not None and max_q is not None and max_k is not None)  # fmt: skip
        sinks_neutral = bool(getattr(self, "_halo_sinks_neutralized", False))
        sinks_t = None if sinks_neutral else _unwrap_replicated_sinks(getattr(self, "sinks", None))
        padded_2d = isinstance(eff_mask, torch.Tensor) and eff_mask.ndim == 2 and eff_mask.shape == (bsz, q_len) and vl_ok  # fmt: skip
        bwd_ok = (not torch.is_grad_enabled()) or (fa3["varlen_bwd_func" if (packed_vl or padded_2d) else "bwd_func"] is not None)  # fmt: skip
        base_ok = (
            fa3["func"] is not None and hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and past_kv is None and not kwargs.get("output_attentions", False) and (eff_mask is None or padded_2d)
            and (cu_q is None or single_doc or packed_vl)
        )  # fmt: skip
        can_neutral = base_ok and sinks_neutral and attn_impl == "flash_attention_3" and not padded_2d
        can_live = base_ok and not sinks_neutral and sinks_t is not None and bwd_ok and attn_impl in ("flash_attention_3", "flex_attention")  # fmt: skip
        if can_neutral or can_live:
            hd = int(self.head_dim)
            scope = active_recompute_scope()
            can_c = scope is not None and scope.grad_enabled and not scope.is_recompute
            if hasattr(self, "qkv_proj"):
                q_out, k_out, _ = self._halo_qkv_dims
                r_qkv = (scope.slot(self, "qkv"), scope.is_recompute, can_c) if scope is not None else None
                q, k, v = replay_qkv_linear_rope(
                    hidden_states,
                    self.qkv_proj,
                    position_embeddings[0],
                    position_embeddings[1],
                    q_out // hd,
                    k_out // hd,
                    hd,
                    r_qkv,
                )
            else:
                if scope is not None:
                    q, k, v = (
                        replay_linear(hidden_states, p, (scope.slot(self, n), scope.is_recompute, can_c)).view(
                            bsz, q_len, -1, hd
                        )
                        for n, p in (("q", self.q_proj), ("k", self.k_proj), ("v", self.v_proj))
                    )
                else:
                    q, k, v = (
                        p(hidden_states).view(bsz, q_len, -1, hd) for p in (self.q_proj, self.k_proj, self.v_proj)
                    )
                q, k = ptx_rope_qk(q, k, position_embeddings[0], position_embeddings[1], seq_first=True)
            win = getattr(self, "sliding_window", None)
            window_size = (int(win) - 1, 0) if (isinstance(win, int) and win > 0) else (-1, -1)
            det, scale = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1", float(self.scaling)
            r_fa3 = (scope.slot(self, "fa3"), scope.is_recompute, can_c) if scope is not None else None
            if can_live and sinks_t is not None:
                if padded_2d:
                    qu, ku, vu, idx_q, cu, max_s = _unpad_2d_qkv(q, k, v, eff_mask)
                    attn_out = q.new_zeros(q.shape) if idx_q.numel() == 0 else _pad_2d_out(_SM90GptOssLiveSinkFA3Fn.apply(qu, ku, vu, sinks_t, scale, window_size, det, True, cu, cu, max_s, max_s, r_fa3), idx_q, bsz, q_len)  # fmt: skip
                else:
                    q0, k0, v0 = (t.reshape(-1, t.shape[2], hd) for t in (q, k, v)) if packed_vl else (q, k, v)
                    mq, mk = (int(max_q), int(max_k)) if packed_vl else (None, None)
                    attn_out = _SM90GptOssLiveSinkFA3Fn.apply(q0, k0, v0, sinks_t, scale, window_size, det, packed_vl, cu_q if packed_vl else None, cu_k if packed_vl else None, mq, mk, r_fa3)  # fmt: skip
            else:
                q0, k0, v0 = (t.reshape(-1, t.shape[2], hd) for t in (q, k, v)) if packed_vl else (q, k, v)
                fa3_bwd_avail = fa3["varlen_bwd_func" if packed_vl else "bwd_func"] is not None
                if r_fa3 is not None and fa3_bwd_avail:
                    mq, mk = (int(max_q), int(max_k)) if packed_vl else (None, None)
                    attn_out = _SM90ReplayFA3Fn.apply(q0, k0, v0, scale, window_size, det, packed_vl, cu_q if packed_vl else None, cu_k if packed_vl else None, mq, mk, r_fa3)  # fmt: skip
                else:
                    res = _call_fa3_fwd(fa3, q0, k0, v0, scale, window_size, det, packed_vl, cu_q, cu_k, max_q, max_k, False)  # fmt: skip
                    attn_out = res[0] if isinstance(res, tuple) else res
            r_o = (scope.slot(self, "o_proj"), scope.is_recompute, can_c) if scope is not None else None
            return replay_linear(attn_out.reshape(bsz, q_len, -1), self.o_proj, r_o), None

        return orig_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)  # fmt: skip

    cls.forward, cls._halo_gptoss_bshd_attn_patched = fast_bshd_attention_forward, True


def _is_dtensor(t: Any) -> bool:
    return callable(getattr(t, "to_local", None))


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

    cls.forward, cls._halo_gptoss_rmsnorm_patched = fast_rmsnorm_forward, True


def _module_has_hooks(m: nn.Module) -> bool:
    return bool(
        getattr(m, "_forward_pre_hooks", None)
        or getattr(m, "_forward_hooks", None)
        or getattr(m, "_backward_hooks", None)
        or getattr(m, "_backward_pre_hooks", None)
    )


def _qkv_state_dict_hook(module, state_dict, prefix, _local_metadata) -> None:
    dims = getattr(module, "_halo_qkv_dims", None)
    if dims is None:
        return
    for suffix in ("weight", "bias"):
        k = f"{prefix}qkv_proj.{suffix}"
        if k not in state_dict:
            continue
        t = state_dict.pop(k)
        if _is_dtensor(t):
            dim0_sharded = any(
                getattr(p, "is_shard", lambda: False)() and getattr(p, "dim", None) == 0
                for p in getattr(t, "placements", ())
            )
            src_t = t.full_tensor() if dim0_sharded else t
            q_t, k_t, v_t = (x.clone() for x in src_t.split(dims, dim=0))
        else:
            q_t, k_t, v_t = (x.clone() for x in t.split(dims, dim=0))
        state_dict[f"{prefix}q_proj.{suffix}"] = q_t
        state_dict[f"{prefix}k_proj.{suffix}"] = k_t
        state_dict[f"{prefix}v_proj.{suffix}"] = v_t


def _qkv_load_state_dict_pre_hook(state_dict, prefix, *_args) -> None:
    for suffix in ("weight", "bias"):
        keys = (f"{prefix}q_proj.{suffix}", f"{prefix}k_proj.{suffix}", f"{prefix}v_proj.{suffix}")
        if all(k in state_dict for k in keys):
            state_dict[f"{prefix}qkv_proj.{suffix}"] = torch.cat([state_dict.pop(k) for k in keys], dim=0)


def _sync_packed_qkv_optimizer(optimizer: Any, replaced: list[tuple[tuple[nn.Parameter, ...], nn.Parameter]]) -> None:
    if optimizer is None or not replaced:
        return
    by_first = {id(olds[0]): new_p for olds, new_p in replaced}
    drop_ids = {id(p) for olds, _ in replaced for p in olds[1:]}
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
                new_params.append(by_first[pid])
                if has_names:
                    new_names.append(names[i].replace("q_proj.", "qkv_proj."))
                changed = True
            else:
                new_params.append(p)
                if has_names:
                    new_names.append(names[i])
        if changed:
            group["params"] = new_params
            if has_names:
                group["param_names"] = new_names


def pack_gpt_oss_qkv(model: nn.Module, *, optimizer: Any = None) -> int:
    """Pack plain GptOssAttention ``(q_proj, k_proj, v_proj)`` into one ``qkv_proj`` before FSDP2/optimizer."""
    if get_gpt_oss_ptx_ext() is None:
        return 0
    opt_state = getattr(optimizer, "state", {}) if optimizer is not None else {}
    packed, replaced = 0, []
    for m in model.modules():
        if type(m).__name__ != "GptOssAttention" or hasattr(m, "qkv_proj"):
            continue
        if getattr(getattr(m, "config", None), "_attn_implementation", None) not in (
            "flash_attention_3",
            "flex_attention",
        ):
            continue
        if not all(hasattr(m, a) for a in ("q_proj", "k_proj", "v_proj")):
            continue
        projs = (m.q_proj, m.k_proj, m.v_proj)
        if not all(type(p) is nn.Linear and not _module_has_hooks(p) for p in projs):
            continue
        if any(_is_dtensor(p.weight) for p in projs):
            continue
        qp, kp, vp = projs
        has_bias = qp.bias is not None
        old_ps = (qp.weight, kp.weight, vp.weight) + ((qp.bias, kp.bias, vp.bias) if has_bias else ())
        if opt_state and any(opt_state.get(p) for p in old_ps if p is not None):
            continue
        if (
            qp.in_features != kp.in_features
            or qp.in_features != vp.in_features
            or (kp.bias is not None) != has_bias
            or (vp.bias is not None) != has_bias
            or qp.weight.dtype != kp.weight.dtype
            or qp.weight.dtype != vp.weight.dtype
            or qp.weight.device != kp.weight.device
            or qp.weight.device != vp.weight.device
            or qp.weight.requires_grad != kp.weight.requires_grad
            or qp.weight.requires_grad != vp.weight.requires_grad
        ):
            continue
        dims = (qp.out_features, kp.out_features, vp.out_features)
        qkv = nn.Linear(qp.in_features, sum(dims), bias=has_bias, device=qp.weight.device, dtype=qp.weight.dtype)
        with torch.no_grad():
            qkv.weight.copy_(torch.cat((qp.weight.data, kp.weight.data, vp.weight.data), dim=0))
            if has_bias:
                qkv.bias.copy_(torch.cat((qp.bias.data, kp.bias.data, vp.bias.data), dim=0))
        qkv.weight.requires_grad_(qp.weight.requires_grad)
        if has_bias and qkv.bias is not None:
            qkv.bias.requires_grad_(qp.bias.requires_grad)
        replaced.append(((qp.weight, kp.weight, vp.weight), qkv.weight))
        if has_bias and qkv.bias is not None:
            replaced.append(((qp.bias, kp.bias, vp.bias), qkv.bias))
        m._halo_qkv_dims = dims
        m.qkv_proj = qkv
        del m.q_proj, m.k_proj, m.v_proj
        m._register_state_dict_hook(_qkv_state_dict_hook)
        m._register_load_state_dict_pre_hook(_qkv_load_state_dict_pre_hook)
        packed += 1
    _sync_packed_qkv_optimizer(optimizer, replaced)
    return packed


def _patch_gpt_oss_decoder_layer() -> None:
    cls = getattr(gpt_oss_modeling, "GptOssDecoderLayer", None)
    if cls is None or getattr(cls, "_halo_gptoss_decoder_fused", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def fused_decoder_layer_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ):
        if (
            kwargs.get("output_attentions", False)
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or _module_has_hooks(self.post_attention_layernorm)
            or _is_dtensor(self.post_attention_layernorm.weight)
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
        in_norm = self.input_layernorm
        in_out = (
            ptx_rmsnorm(hidden_states, in_norm.weight, float(getattr(in_norm, "variance_epsilon", 1e-5)))
            if not _module_has_hooks(in_norm) and not _is_dtensor(in_norm.weight)
            else None
        )
        hidden_states = in_out if in_out is not None else in_norm(hidden_states)
        attn_out = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        attn_h = attn_out[0] if isinstance(attn_out, tuple) else attn_out
        eps = float(getattr(self.post_attention_layernorm, "variance_epsilon", 1e-5))
        fused = ptx_add_rmsnorm(residual, attn_h, self.post_attention_layernorm.weight, eps)
        if fused is not None:
            residual, hidden_states = fused
        else:
            hidden_states = residual + attn_h
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(hidden_states)
        mlp_h = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
        return residual + mlp_h

    cls.forward, cls._halo_gptoss_decoder_fused = fused_decoder_layer_forward, True


def apply_gpt_oss_patches() -> None:
    """Install GptOss Hopper sm_90a PTX BSHD, RMSNorm, Add+RMSNorm, live-sink FA3, & replay fusions (idempotent)."""
    _patch_gpt_oss_rmsnorm()
    _patch_gpt_oss_model_raw_mask()
    _patch_gpt_oss_attention()
    _patch_gpt_oss_decoder_layer()
    get_gpt_oss_ptx_ext()
