"""Compact Hopper SM90A PTX fusions for dense and PEFT LoRA Qwen3 (packed MLP/QKV, direct BSHD FA3)."""

from __future__ import annotations

import functools
import inspect
import logging
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.sm90_ptx_norms_and_loss import (
    get_core_ptx_ext,
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    warm_core_ptx_ext,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_FUSED_MARKER = "_halo_qwen3_sm90_ptx_fused"
_HALF_DTYPES = (torch.bfloat16, torch.float16)


def _bind_instance_forward(module: nn.Module, fn) -> None:
    module.forward = MethodType(fn, module)


@functools.lru_cache(maxsize=2)
def _get_fa3_fn(varlen: bool):
    try:
        fn = flash_kernel("flash_attention_3", varlen=varlen)
    except Exception:
        return None
    has_det = "deterministic" in inspect.signature(fn).parameters

    def _call(*args, scaling: float, det: bool) -> torch.Tensor:
        kw = {"softmax_scale": scaling, "causal": True, **({"deterministic": det} if has_det else {})}
        out = fn(*args, **kw)
        return out[0] if isinstance(out, tuple) else out

    return _call


def _extract_varlen_args(bsz: int, kw: dict):
    if bsz != 1:
        return None
    cq, ck = kw.get("cu_seq_lens_q", kw.get("cu_seqlens_q")), kw.get("cu_seq_lens_k", kw.get("cu_seqlens_k"))
    mq, mk = kw.get("max_length_q", kw.get("max_seqlen_q")), kw.get("max_length_k", kw.get("max_seqlen_k"))
    ok = isinstance(cq, torch.Tensor) and isinstance(ck, torch.Tensor) and isinstance(mq, int) and isinstance(mk, int)
    return (cq, ck, mq, mk) if ok else None


def _is_plain_linear(m: object) -> bool:
    if type(m) is not nn.Linear or m.bias is not None:
        return False
    w = m.weight
    return type(w) is nn.Parameter and type(w.data) is torch.Tensor and w.is_floating_point()


def _is_peft_lora(m: object) -> bool:
    return isinstance(m, nn.Module) and all(hasattr(m, k) for k in ("base_layer", "lora_A", "lora_B", "scaling"))


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return float(getattr(norm, "eps", 1e-6) if eps is None else eps)


def _unalias_state_dict_hook(_mod, destination, prefix, _meta):
    """Clone aliased views on ``state_dict()`` export so ``safetensors`` never sees shared storage."""
    val = destination.get(f"{prefix}weight")
    if isinstance(val, torch.Tensor) and val._base is not None:
        destination[f"{prefix}weight"] = val.clone()
    return destination


def _extract_lora_parts(mod: nn.Module, x_dt: torch.dtype):
    act = getattr(mod, "active_adapters", None)
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False) or not act or len(act) != 1:
        return None
    ad, dora, dmap = act[0], getattr(mod, "use_dora", None), getattr(mod, "lora_dropout", None)
    if getattr(mod, "lora_magnitude_vector", None) or (isinstance(dora, dict) and dora.get(ad, False)):
        return None
    if ad not in mod.lora_A or ad not in mod.lora_B:
        return None
    dm = dmap[ad] if (dmap is not None and ad in dmap) else None
    if isinstance(dm, nn.Dropout) and mod.training and float(dm.p) > 0.0:
        return None
    b, la, lb = mod.base_layer, mod.lora_A[ad], mod.lora_B[ad]
    if not (type(b) is nn.Linear and b.bias is None and not b.weight.requires_grad):
        return None
    if not (type(la) is nn.Linear and type(lb) is nn.Linear and la.bias is None and lb.bias is None):
        return None
    wb, wa, w_b = b.weight, la.weight, lb.weight
    ok_dt = (
        wb.is_cuda and wb.dtype == x_dt and wa.dtype in (x_dt, torch.float32) and w_b.dtype in (x_dt, torch.float32)
    )
    if not (ok_dt and all(type(w.data) is torch.Tensor for w in (wb, wa, w_b))):
        return None
    return wb, wa, w_b, float(mod.scaling[ad])


def _pack_frozen_bases(projs: tuple[nn.Module, ...]) -> torch.Tensor | None:
    meta = []
    for p in projs:
        if not _is_peft_lora(p):
            return None
        b = p.base_layer
        if type(b) is not nn.Linear or b.bias is not None or b.weight.requires_grad:
            return None
        w = b.weight
        if not (w.is_cuda and w.dtype in _HALF_DTYPES and type(w.data) is torch.Tensor):
            return None
        meta.append((w.device, w.dtype, w.shape[0], w.shape[1]))
    if len({(d, dt, k) for d, dt, _, k in meta}) != 1:
        return None
    dev, dt, _, in_f = meta[0]
    with torch.no_grad():
        packed, off = torch.empty((sum(r for _, _, r, _ in meta), in_f), device=dev, dtype=dt), 0
        for p, (_, _, rows, _) in zip(projs, meta, strict=True):
            old_w = p.base_layer.weight.data
            packed[off : off + rows].copy_(old_w)
            p.base_layer.weight.data = packed[off : off + rows]
            del old_w
            p.base_layer._register_state_dict_hook(_unalias_state_dict_hook)
            off += rows
    return packed


def _cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t if t.dtype == dt else t.to(dt)


class _FusedPackedLoRAFn(torch.autograd.Function):
    """Unified frozen-base packed LoRA projection (1-way linear, 2-way gate_up+SwiGLU, or 3-way QKV)."""

    @staticmethod
    def forward(ctx, x, w_base, splits: tuple[int, ...], scales: tuple[float, ...], swiglu: bool, *ab_weights):
        orig = x.shape
        x2 = x.reshape(-1, orig[-1]).contiguous()
        n = len(splits)
        was = [_cast(ab_weights[2 * i], x2.dtype) for i in range(n)]
        wbs = [_cast(ab_weights[2 * i + 1], x2.dtype) for i in range(n)]
        ranks = tuple(w.shape[0] for w in was)
        wa_cat = was[0] if n == 1 else torch.cat(was, dim=0)
        xa_all = torch.mm(x2, wa_cat.t())
        xas = (xa_all,) if n == 1 else xa_all.split(ranks, dim=-1)
        out = torch.mm(x2, w_base.t())
        off = 0
        for i in range(n):
            end = off + splits[i]
            out[:, off:end].addmm_(xas[i], wbs[i].t(), beta=1.0, alpha=scales[i])
            off = end
        ctx.meta = (orig, splits, scales, ranks, swiglu, tuple(w.dtype for w in ab_weights))
        if swiglu:
            y = get_core_ptx_ext().packed_swiglu_fwd_cuda(out)
            ctx.save_for_backward(x2, out, w_base, wa_cat, *xas, *wbs)
            return y.view(*orig[:-1], out.shape[-1] // 2)
        ctx.save_for_backward(x2, w_base, wa_cat, *xas, *wbs)
        return out.view(*orig[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        orig, splits, scales, ranks, swiglu, dts = ctx.meta
        n = len(splits)
        saved = ctx.saved_tensors
        if swiglu:
            x2, gu, w_base, wa_cat = saved[:4]
            xas, wbs = saved[4 : 4 + n], saved[4 + n :]
            dy2 = dy.contiguous().to(x2.dtype).reshape(-1, gu.shape[-1] // 2)
            dy_proj, _ = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dy2, gu, False)
        else:
            x2, w_base, wa_cat = saved[:3]
            xas, wbs = saved[3 : 3 + n], saved[3 + n :]
            dy_proj = dy.contiguous().to(x2.dtype).reshape(-1, w_base.shape[0])
        ab_grads: list[torch.Tensor | None] = [None] * (2 * n)
        dxas: list[torch.Tensor | None] = [None] * n
        need_dx = ctx.needs_input_grad[0]
        need_any_a = any(ctx.needs_input_grad[5 + 2 * i] for i in range(n))
        off = 0
        for i in range(n):
            end = off + splits[i]
            ds, sc = dy_proj[:, off:end], scales[i]
            if ctx.needs_input_grad[5 + 2 * i + 1]:
                g = torch.mm(ds.t(), xas[i])
                if sc != 1.0:
                    g.mul_(sc)
                ab_grads[2 * i + 1] = _cast(g, dts[2 * i + 1])
            if need_dx or need_any_a:
                dxa = torch.mm(ds, wbs[i])
                if sc != 1.0:
                    dxa.mul_(sc)
                dxas[i] = dxa
            off = end
        dx = None
        if need_dx or need_any_a:
            dxa_cat = dxas[0] if n == 1 else torch.cat([t for t in dxas if t is not None], dim=-1)
            assert dxa_cat is not None
            if need_any_a:
                dwa_cat = torch.mm(dxa_cat.t(), x2)
                r_off = 0
                for i in range(n):
                    r_end = r_off + ranks[i]
                    if ctx.needs_input_grad[5 + 2 * i]:
                        ab_grads[2 * i] = _cast(dwa_cat[r_off:r_end], dts[2 * i])
                    r_off = r_end
            if need_dx:
                dx = torch.mm(dy_proj, w_base).addmm_(dxa_cat, wa_cat).view(orig)
        return dx, None, None, None, None, *ab_grads


def _run_qkv_attn_tail(attn, qkv, position_embeddings, attention_mask, past_key_values, cache_position, kwargs):
    cos, sin = position_embeddings
    bsz, seq_len, _ = qkv.shape
    hq, hkv, hd = attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim
    q, k, v = ptx_qkv_qknorm_rope_bshd(
        qkv, attn.q_norm.weight, attn.k_norm.weight, cos, sin, hq, hkv, hd, attn._halo_qk_eps, mul_in_fp32=False
    )
    pkv = past_key_values if past_key_values is not None else kwargs.get("cache")
    if pkv is not None:
        kt, vt = pkv.update(
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn.layer_idx,
            {"sin": sin, "cos": cos, "cache_position": cache_position},
        )
        k, v = kt.transpose(1, 2), vt.transpose(1, 2)
    fa3, fa3_v = attn._halo_fa3_fn, attn._halo_fa3_varlen_fn
    if (
        pkv is None
        and attention_mask is None
        and kwargs.get(TREE_ATTENTION_KEY) is None
        and not kwargs.get("output_attentions", False)
    ):
        vargs = _extract_varlen_args(bsz, kwargs)
        single = vargs is None or (
            vargs[0].numel() == 2 and vargs[1].numel() == 2 and vargs[2] == seq_len and vargs[3] == seq_len
        )
        if single and fa3 is not None and q.dtype in _HALF_DTYPES:
            return fa3(q, k, v, scaling=attn.scaling, det=attn._halo_fa_det).reshape(bsz, seq_len, hq * hd), None
        if not single and vargs is not None and fa3_v is not None and q.dtype in _HALF_DTYPES:
            cu_q, cu_k, mq, mk = vargs
            return fa3_v(
                q.squeeze(0),
                k.squeeze(0),
                v.squeeze(0),
                cu_q,
                cu_k,
                mq,
                mk,
                scaling=attn.scaling,
                det=attn._halo_fa_det,
            ).reshape(bsz, seq_len, hq * hd), None
    ai = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_qwen3.eager_attention_forward
    )
    out, w = ai(
        attn,
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attention_mask,
        dropout=0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        **kwargs,
    )
    return out.reshape(bsz, seq_len, hq * hd), w


def _register_pack_hooks(mod: nn.Module, attr: str, names: tuple[str, ...], sizes: tuple[int, ...]) -> None:
    def _sd(_m, sd, prefix, _meta):
        w = sd.pop(f"{prefix}{attr}", None)
        if w is not None:
            off = 0
            for name, sz in zip(names, sizes, strict=True):
                sd[f"{prefix}{name}.weight"] = w[off : off + sz].clone()
                off += sz
        return sd

    def _load(sd, prefix, *_a):
        keys = [f"{prefix}{n}.weight" for n in names]
        if all(k in sd for k in keys):
            sd[f"{prefix}{attr}"] = torch.cat([sd.pop(k) for k in keys], dim=0).contiguous()

    mod._register_state_dict_hook(_sd)
    mod._register_load_state_dict_pre_hook(_load)


def _attn_common_ok(attn: nn.Module) -> bool:
    qn, kn = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    return (
        isinstance(qn, nn.Module)
        and isinstance(kn, nn.Module)
        and isinstance(getattr(qn, "weight", None), nn.Parameter)
        and isinstance(getattr(kn, "weight", None), nn.Parameter)
        and getattr(attn, "sliding_window", None) is None
        and float(getattr(attn, "attention_dropout", 0.0) or 0.0) == 0.0
        and int(getattr(attn, "head_dim", 0) or 0) == 128
        and _norm_eps(qn) == _norm_eps(kn)
    )


def _stamp_attn_meta(attn: nn.Module, q_out: int, kv_out: int) -> None:
    attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim = q_out // 128, kv_out // 128, 128
    attn._halo_qk_eps, attn._halo_fa3_fn, attn._halo_fa3_varlen_fn, attn._halo_fa_det = (
        _norm_eps(attn.q_norm),
        _get_fa3_fn(False),
        _get_fa3_fn(True),
        flash_attention_deterministic(),
    )


def _fuse_dense_mlp(mlp: nn.Module) -> bool:
    gp, up, dp = (getattr(mlp, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
    if getattr(mlp, _FUSED_MARKER, False) or not (
        all(_is_plain_linear(p) for p in (gp, up, dp)) and is_silu_activation(getattr(mlp, "act_fn", None))
    ):
        return False
    if (
        gp.weight.shape != up.weight.shape
        or gp.weight.dtype != up.weight.dtype
        or gp.weight.requires_grad != up.weight.requires_grad
    ):
        return False
    rows = gp.weight.shape[0]
    mlp.gate_up_weight = nn.Parameter(
        torch.cat((gp.weight.data, up.weight.data), dim=0).contiguous(), requires_grad=gp.weight.requires_grad
    )
    del mlp.gate_proj, mlp.up_proj
    _register_pack_hooks(mlp, "gate_up_weight", ("gate_proj", "up_proj"), (rows, rows))
    _bind_instance_forward(
        mlp, lambda self, x: ptx_fused_packed_swiglu_mlp(x, self.gate_up_weight, self.down_proj.weight)
    )
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_dense_attn(attn: nn.Module) -> bool:
    qp, kp, vp, op = (getattr(attn, k, None) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    if getattr(attn, _FUSED_MARKER, False) or not (
        all(_is_plain_linear(p) for p in (qp, kp, vp, op)) and _attn_common_ok(attn)
    ):
        return False
    if not (qp.weight.dtype == kp.weight.dtype == vp.weight.dtype and kp.weight.shape[0] == vp.weight.shape[0]):
        return False
    qd, kvd = qp.weight.shape[0], kp.weight.shape[0]
    attn.qkv_weight = nn.Parameter(
        torch.cat((qp.weight.data, kp.weight.data, vp.weight.data), dim=0).contiguous(),
        requires_grad=qp.weight.requires_grad,
    )
    _stamp_attn_meta(attn, qd, kvd)
    del attn.q_proj, attn.k_proj, attn.v_proj
    _register_pack_hooks(attn, "qkv_weight", ("q_proj", "k_proj", "v_proj"), (qd, kvd, kvd))

    def _fwd(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        qkv = F.linear(hidden_states, self.qkv_weight)
        out, w = _run_qkv_attn_tail(
            self, qkv, position_embeddings, attention_mask, past_key_values, cache_position, kwargs
        )
        return F.linear(out, self.o_proj.weight), w

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_lora_linear(mod: nn.Module) -> bool:
    if not _is_peft_lora(mod) or getattr(mod, _FUSED_MARKER, False):
        return False
    orig = mod.forward

    def _fwd(self, x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs and x.is_cuda and x.numel() > 0 and x.dtype in _HALF_DTYPES:
            p = _extract_lora_parts(self, x.dtype)
            if p is not None:
                return _FusedPackedLoRAFn.apply(x, p[0], (p[0].shape[0],), (p[3],), False, p[1], p[2])
        return orig(x, *args, **kwargs)

    _bind_instance_forward(mod, _fwd)
    setattr(mod, _FUSED_MARKER, True)
    return True


def _fuse_lora_mlp(mlp: nn.Module) -> bool:
    gp, up, dp = (getattr(mlp, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
    if (
        getattr(mlp, _FUSED_MARKER, False)
        or not (
            _is_peft_lora(gp)
            and _is_peft_lora(up)
            and dp is not None
            and is_silu_activation(getattr(mlp, "act_fn", None))
        )
        or gp.base_layer.out_features != up.base_layer.out_features
    ):
        return False
    packed = _pack_frozen_bases((gp, up))
    if packed is None:
        return False
    _fuse_lora_linear(dp)
    mlp._halo_packed_w_gu, orig, inter = packed, mlp.forward, gp.base_layer.out_features

    def _fwd(self, x: torch.Tensor):
        w = getattr(self, "_halo_packed_w_gu", None)
        if w is not None and x.is_cuda and x.numel() > 0 and x.dtype == w.dtype and get_core_ptx_ext() is not None:
            gp_p, up_p = _extract_lora_parts(self.gate_proj, x.dtype), _extract_lora_parts(self.up_proj, x.dtype)
            if gp_p is not None and up_p is not None:
                ab = (gp_p[1], gp_p[2], up_p[1], up_p[2])
                return self.down_proj(_FusedPackedLoRAFn.apply(x, w, (inter, inter), (gp_p[3], up_p[3]), True, *ab))
        return orig(x)

    _bind_instance_forward(mlp, _fwd)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_lora_attn(attn: nn.Module) -> bool:
    qp, kp, vp, op = (getattr(attn, k, None) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    if getattr(attn, _FUSED_MARKER, False) or op is None or not _attn_common_ok(attn):
        return False
    if not all(_is_peft_lora(p) for p in (qp, kp, vp)) or kp.base_layer.out_features != vp.base_layer.out_features:
        return False
    packed = _pack_frozen_bases((qp, kp, vp))
    if packed is None:
        return False
    _fuse_lora_linear(op)
    qd, kvd = qp.base_layer.out_features, kp.base_layer.out_features
    attn._halo_packed_w_qkv, orig = packed, attn.forward
    _stamp_attn_meta(attn, qd, kvd)

    def _fwd(self, h, pos, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
        w = getattr(self, "_halo_packed_w_qkv", None)
        if w is not None and h.is_cuda and h.numel() > 0 and h.dtype == w.dtype:
            ps = [_extract_lora_parts(getattr(self, k), h.dtype) for k in ("q_proj", "k_proj", "v_proj")]
            if all(p is not None for p in ps):
                qp_p, kp_p, vp_p = ps
                ab = (qp_p[1], qp_p[2], kp_p[1], kp_p[2], vp_p[1], vp_p[2])
                qkv = _FusedPackedLoRAFn.apply(h, w, (qd, kvd, kvd), (qp_p[3], kp_p[3], vp_p[3]), False, *ab)
                out, aw = _run_qkv_attn_tail(self, qkv, pos, attention_mask, past_key_values, cache_position, kwargs)
                return self.o_proj(out), aw
        return orig(
            h,
            pos,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _fuse_residual_norms(backbone: nn.Module) -> int:
    layers, fn = getattr(backbone, "layers", None), getattr(backbone, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or not layers
        or not isinstance(getattr(fn, "weight", None), nn.Parameter)
    ):
        return 0
    hdim = int(fn.weight.shape[0])
    if hdim <= 0 or hdim > 4096 or (hdim % 8) != 0:
        return 0
    for ly in layers:
        if getattr(ly, _FUSED_MARKER, False) or not all(
            hasattr(ly, k) for k in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp")
        ):
            return 0
        if not (
            isinstance(getattr(ly.input_layernorm, "weight", None), nn.Parameter)
            and isinstance(getattr(ly.post_attention_layernorm, "weight", None), nn.Parameter)
        ):
            return 0
    rbox: list[torch.Tensor | None] = [None]

    def _add_norm(x: torch.Tensor, prev: torch.Tensor | None, w: torch.Tensor, eps: float):
        if prev is not None and x.is_cuda and x.dtype in _HALF_DTYPES:
            return ptx_fused_add_rmsnorm(x, prev, w, eps)
        res = x if prev is None else (x + prev)
        return F.rms_norm(res, (res.shape[-1],), w, eps), res

    def _mk(is_first: bool):
        def _fwd(self, hidden_states, **kw):
            gc = getattr(backbone, "gradient_checkpointing", False) or getattr(self, "gradient_checkpointing", False)
            out_hs = kw.pop("output_hidden_states", False)
            prev = None if (is_first or gc) else rbox[0]
            rbox[0] = None
            normed, res = _add_norm(hidden_states, prev, self.input_layernorm.weight, self._halo_in_eps)
            attn_out, _ = self.self_attn(hidden_states=normed, **kw)
            mlp_in, res = _add_norm(attn_out, res, self.post_attention_layernorm.weight, self._halo_post_eps)
            mlp_out = self.mlp(mlp_in)
            if not out_hs and not gc:
                rbox[0] = res
                return mlp_out
            return res + mlp_out

        return _fwd

    def _final(self, x: torch.Tensor) -> torch.Tensor:
        prev = None if getattr(backbone, "gradient_checkpointing", False) else rbox[0]
        rbox[0] = None
        return _add_norm(x, prev, self.weight, self._halo_final_eps)[0]

    for idx, ly in enumerate(layers):
        ly._halo_in_eps, ly._halo_post_eps = _norm_eps(ly.input_layernorm), _norm_eps(ly.post_attention_layernorm)
        _bind_instance_forward(ly, _mk(idx == 0))
        setattr(ly, _FUSED_MARKER, True)
    fn._halo_final_eps = _norm_eps(fn)
    _bind_instance_forward(fn, _final)
    setattr(fn, _FUSED_MARKER, True)
    return len(layers)


def install_qwen3_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Install Hopper SM90A PTX fusions on single-GPU dense or PEFT LoRA Qwen3 models."""
    counts = {"mlp": 0, "attn": 0, "lora_mlp": 0, "lora_attn": 0, "res_norm": 0}
    if not torch.cuda.is_available() or warm_core_ptx_ext() is None:
        return counts
    base = base_transformers_model(model)
    if getattr(getattr(base, "config", None), "model_type", None) != "qwen3":
        return counts
    backbone = getattr(base, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if not isinstance(layers, nn.ModuleList) or not layers:
        return counts
    for layer in layers:
        mlp, attn = getattr(layer, "mlp", None), getattr(layer, "self_attn", None)
        if mlp is not None:
            if _fuse_dense_mlp(mlp):
                counts["mlp"] += 1
            elif _fuse_lora_mlp(mlp):
                counts["lora_mlp"] += 1
        if attn is not None:
            if _fuse_dense_attn(attn):
                counts["attn"] += 1
            elif _fuse_lora_attn(attn):
                counts["lora_attn"] += 1
    if backbone is not None:
        counts["res_norm"] = _fuse_residual_norms(backbone)
    if any(counts.values()) and is_global_main_process():
        logger.info(f"Installed Qwen3 SM90A PTX fusions: {counts}")
    return counts
