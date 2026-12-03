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
    _unwrap_local_tensor,
    get_core_ptx_ext,
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    warm_core_ptx_ext,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_FUSED_MARKER = "_halo_qwen3_sm90_ptx_fused"
_HALF_DTYPES = (torch.bfloat16, torch.float16)
_total_mem_cache: dict[int, int] = {}
_replay_base_bytes: dict[int, int] = {}
_replay_live_bytes: dict[int, int] = {}
_REPLAY_RESERVE_BYTES = 4 * 1024**3


def _dev_total_mem(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    mem = _total_mem_cache.get(idx)
    if mem is None:
        mem = int(torch.cuda.get_device_properties(idx).total_memory)
        _total_mem_cache[idx] = mem
    return mem


def _replay_budget_ok(x: torch.Tensor, per_tok_bytes: int, n_layers: int, *, tp_safe: bool = False) -> bool:
    """O(1) HBM replay budget guard (queries ``memory_allocated()`` once per step when live==0, zero IOCTLs)."""
    if not x.is_cuda or x.numel() == 0 or per_tok_bytes <= 0 or n_layers <= 0:
        return False
    tokens = x.numel() // x.shape[-1]
    need = tokens * per_tok_bytes * n_layers
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    total = _dev_total_mem(x.device)
    if tp_safe:
        return need <= (total // 4)
    if _replay_live_bytes.get(idx, 0) == 0:
        _replay_base_bytes[idx] = int(torch.cuda.memory_allocated(idx))
    base = _replay_base_bytes.get(idx, 0)
    avail = max(0, total - base - _REPLAY_RESERVE_BYTES)
    return need <= avail


def _sync_optimizer_packed_params(optimizer, replaced: dict[int, tuple[nn.Parameter, str]]) -> None:
    """Update pre-built ``Trainer(optimizers=...)`` param groups when QKV/MLP weights are packed."""
    if optimizer is None or not replaced:
        return
    for group in getattr(optimizer, "param_groups", ()):
        params = group.get("params")
        if not isinstance(params, list) or not params:
            continue
        names = group.get("param_names")
        has_names = isinstance(names, list) and len(names) == len(params)
        new_p, new_n, seen = [], [], set()
        for i, p in enumerate(params):
            rep = replaced.get(id(p))
            target, tname = (rep[0], rep[1]) if rep is not None else (p, names[i] if has_names else "")
            if id(target) not in seen:
                seen.add(id(target))
                new_p.append(target)
                if has_names:
                    new_n.append(tname)
        group["params"] = new_p
        if has_names:
            group["param_names"] = new_n


class _ReplayLinearFn(torch.autograd.Function):
    """Linear projection that replays cached first-pass output inside RecomputeScope pass 2."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, replay_slot, is_recompute: bool, cache_ok: bool):
        orig = x.shape
        x2 = x.contiguous().view(-1, orig[-1])
        w = weight if weight.dtype == x2.dtype else weight.to(x2.dtype)
        if is_recompute and replay_slot is not None and "y" in replay_slot:
            y = replay_slot.pop("y")
        else:
            y = (
                torch.mm(x2, w.t())
                if x2.shape[0] > 0
                else torch.empty((0, w.shape[0]), device=x2.device, dtype=x2.dtype)
            )
            if replay_slot is not None and not is_recompute and cache_ok and x2.shape[0] > 0:
                replay_slot["y"] = y.detach()
        ctx.save_for_backward(x2, w)
        ctx.meta = (orig, weight.dtype)
        return y.view(*orig[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, w = ctx.saved_tensors
        orig, w_dt = ctx.meta
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if x2.shape[0] == 0:
            dx = torch.zeros(orig, device=x2.device, dtype=x2.dtype) if need_dx else None
            dw = torch.zeros_like(w, dtype=w_dt) if need_dw else None
            return dx, dw, None, None, None
        dy2 = dy.contiguous().to(x2.dtype).view(-1, w.shape[0])
        dx = torch.mm(dy2, w).view(orig) if need_dx else None
        dw = _cast(torch.mm(dy2.t(), x2), w_dt) if need_dw else None
        return dx, dw, None, None, None


def _bind_instance_forward(module: nn.Module, fn) -> None:
    module.forward = MethodType(fn, module)


@functools.lru_cache(maxsize=2)
def _get_fa3_fn(varlen: bool):
    try:
        fn = flash_kernel("flash_attention_3", varlen=varlen)
    except (ImportError, ModuleNotFoundError, RuntimeError, ValueError):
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
    if not (all(type(m) is nn.Linear and m.bias is None for m in (b, la, lb)) and not b.weight.requires_grad):
        return None
    wb, wa, w_b = b.weight, la.weight, lb.weight
    dts = (x_dt, torch.float32)
    if not (wb.is_cuda and wb.dtype == x_dt and wa.dtype in dts and w_b.dtype in dts):
        return None
    if not all(type(w.data) is torch.Tensor for w in (wb, wa, w_b)):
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


def _run_qkv_attn_tail(attn, qkv, pos, kw: dict):
    cos, sin = pos
    bsz, seq_len, _ = qkv.shape
    hq, hkv, hd = attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim
    qw, kw_w = _unwrap_local_tensor(attn.q_norm.weight), _unwrap_local_tensor(attn.k_norm.weight)
    q, k, v = ptx_qkv_qknorm_rope_bshd(qkv, qw, kw_w, cos, sin, hq, hkv, hd, attn._halo_qk_eps, mul_in_fp32=False)
    am = kw.get("attention_mask")
    pkv = kw.get("past_key_values")
    if pkv is None:
        pkv = kw.get("cache")
    if pkv is not None:
        ckw = {"sin": sin, "cos": cos, "cache_position": kw.get("cache_position")}
        kt, vt = pkv.update(k.transpose(1, 2), v.transpose(1, 2), attn.layer_idx, ckw)
        k, v = kt.transpose(1, 2), vt.transpose(1, 2)
    fa3, fa3_v = attn._halo_fa3_fn, attn._halo_fa3_varlen_fn
    can_fa3 = (
        pkv is None
        and am is None
        and kw.get(TREE_ATTENTION_KEY) is None
        and not kw.get("output_attentions", False)
        and q.dtype in _HALF_DTYPES
    )
    if can_fa3:
        va = _extract_varlen_args(bsz, kw)
        has_cu = kw.get("cu_seq_lens_q") is not None or kw.get("cu_seqlens_q") is not None
        single = (va is None and not has_cu) or (
            va is not None and va[0].numel() == 2 and va[1].numel() == 2 and va[2] == seq_len and va[3] == seq_len
        )
        if single and fa3 is not None:
            return fa3(q, k, v, scaling=attn.scaling, det=attn._halo_fa_det).reshape(bsz, seq_len, hq * hd), None
        if not single and va is not None and fa3_v is not None:
            args = (q.squeeze(0), k.squeeze(0), v.squeeze(0), *va)
            return fa3_v(*args, scaling=attn.scaling, det=attn._halo_fa_det).reshape(bsz, seq_len, hq * hd), None
    ai = modeling_qwen3.ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_qwen3.eager_attention_forward
    )
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    akw = {k_: v_ for k_, v_ in kw.items() if k_ != "attention_mask"}
    akw.update(dropout=0.0, scaling=attn.scaling, sliding_window=attn.sliding_window)
    out, w = ai(attn, qt, kt, vt, am, **akw)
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
    ok_n = isinstance(qn, nn.Module) and isinstance(kn, nn.Module)
    ok_w = (
        ok_n
        and isinstance(getattr(qn, "weight", None), nn.Parameter)
        and isinstance(getattr(kn, "weight", None), nn.Parameter)
    )
    return (
        ok_w
        and getattr(attn, "sliding_window", None) is None
        and float(getattr(attn, "attention_dropout", 0.0) or 0.0) == 0.0
        and int(getattr(attn, "head_dim", 0) or 0) == 128
        and _norm_eps(qn) == _norm_eps(kn)
    )


def _stamp_attn_meta(attn: nn.Module, q_out: int, kv_out: int) -> None:
    attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim = q_out // 128, kv_out // 128, 128
    attn._halo_qk_eps, attn._halo_fa_det = _norm_eps(attn.q_norm), flash_attention_deterministic()
    attn._halo_fa3_fn, attn._halo_fa3_varlen_fn = _get_fa3_fn(False), _get_fa3_fn(True)


def _fuse_dense_mlp(
    mlp: nn.Module, replaced: dict[int, tuple[nn.Parameter, str]] | None = None, prefix: str = ""
) -> bool:
    gp, up, dp = (getattr(mlp, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
    ok = all(_is_plain_linear(p) for p in (gp, up, dp)) and is_silu_activation(getattr(mlp, "act_fn", None))
    if getattr(mlp, _FUSED_MARKER, False) or not ok:
        return False
    gw, uw = gp.weight, up.weight
    if gw.shape != uw.shape or gw.dtype != uw.dtype or gw.requires_grad != uw.requires_grad:
        return False
    rows = gw.shape[0]
    packed = nn.Parameter(torch.cat((gw.data, uw.data), dim=0).contiguous(), requires_grad=gw.requires_grad)
    mlp.gate_up_weight = packed
    if replaced is not None:
        replaced[id(gw)] = (packed, f"{prefix}gate_up_weight")
        replaced[id(uw)] = (packed, f"{prefix}gate_up_weight")
    del mlp.gate_proj, mlp.up_proj
    _register_pack_hooks(mlp, "gate_up_weight", ("gate_proj", "up_proj"), (rows, rows))

    def _run_mlp(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled:
            return ptx_fused_packed_swiglu_mlp(x, self.gate_up_weight, self.down_proj.weight, residual=residual)
        slot = scope.slot(self, "dense_mlp")
        per_tok = int(getattr(self, "_halo_replay_per_tok", (self.gate_up_weight.shape[0] + x.shape[-1]) * 2))
        ok_r = (
            False if scope.is_recompute else _replay_budget_ok(x, per_tok, int(getattr(self, "_halo_num_layers", 36)))
        )
        idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        nbytes = (x.numel() // x.shape[-1]) * (self.gate_up_weight.shape[0] + x.shape[-1]) * x.element_size()
        if scope.is_recompute and "out" in slot:
            _replay_live_bytes[idx] = max(0, _replay_live_bytes.get(idx, 0) - nbytes)
        elif not scope.is_recompute and ok_r:
            _replay_live_bytes[idx] = _replay_live_bytes.get(idx, 0) + nbytes
        return ptx_fused_packed_swiglu_mlp(
            x,
            self.gate_up_weight,
            self.down_proj.weight,
            residual=residual,
            replay_slot=slot,
            is_recompute=scope.is_recompute,
            cache_ok=ok_r,
        )

    def _mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        return _run_mlp(self, x)

    mlp._halo_mlp_with_res = MethodType(_run_mlp, mlp)
    _bind_instance_forward(mlp, _mlp_fwd)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_dense_attn(
    attn: nn.Module, replaced: dict[int, tuple[nn.Parameter, str]] | None = None, prefix: str = ""
) -> bool:
    qp, kp, vp, op = (getattr(attn, k, None) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    ok = all(_is_plain_linear(p) for p in (qp, kp, vp, op)) and _attn_common_ok(attn)
    if getattr(attn, _FUSED_MARKER, False) or not ok:
        return False
    qw, kw, vw = qp.weight, kp.weight, vp.weight
    if not (qw.dtype == kw.dtype == vw.dtype and kw.shape[0] == vw.shape[0]):
        return False
    qd, kvd = qw.shape[0], kw.shape[0]
    w_qkv = torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous()
    packed = nn.Parameter(w_qkv, requires_grad=qw.requires_grad)
    attn.qkv_weight = packed
    if replaced is not None:
        for old_w in (qw, kw, vw):
            replaced[id(old_w)] = (packed, f"{prefix}qkv_weight")
    _stamp_attn_meta(attn, qd, kvd)
    del attn.q_proj, attn.k_proj, attn.v_proj
    _register_pack_hooks(attn, "qkv_weight", ("q_proj", "k_proj", "v_proj"), (qd, kvd, kvd))

    def _fwd(self, hidden_states, position_embeddings, **kw):
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled:
            out, w = _run_qkv_attn_tail(self, F.linear(hidden_states, self.qkv_weight), position_embeddings, kw)
            return F.linear(out, self.o_proj.weight), w
        per_tok = int(getattr(self, "_halo_replay_per_tok", (self.qkv_weight.shape[0] + hidden_states.shape[-1]) * 2))
        ok_r = (
            False
            if scope.is_recompute
            else _replay_budget_ok(hidden_states, per_tok, int(getattr(self, "_halo_num_layers", 36)))
        )
        idx = hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
        nbytes = (
            (hidden_states.numel() // hidden_states.shape[-1])
            * (self.qkv_weight.shape[0] + hidden_states.shape[-1])
            * hidden_states.element_size()
        )
        q_slot, o_slot = scope.slot(self, "qkv"), scope.slot(self, "o_proj")
        if scope.is_recompute and ("y" in q_slot or "y" in o_slot):
            _replay_live_bytes[idx] = max(0, _replay_live_bytes.get(idx, 0) - nbytes)
        elif not scope.is_recompute and ok_r:
            _replay_live_bytes[idx] = _replay_live_bytes.get(idx, 0) + nbytes
        qkv = _ReplayLinearFn.apply(hidden_states, self.qkv_weight, q_slot, scope.is_recompute, ok_r)
        out, w = _run_qkv_attn_tail(self, qkv, position_embeddings, kw)
        return _ReplayLinearFn.apply(out, self.o_proj.weight, o_slot, scope.is_recompute, ok_r), w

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
    ok = (
        _is_peft_lora(gp) and _is_peft_lora(up) and dp is not None and is_silu_activation(getattr(mlp, "act_fn", None))
    )
    if getattr(mlp, _FUSED_MARKER, False) or not ok or gp.base_layer.out_features != up.base_layer.out_features:
        return False
    packed = _pack_frozen_bases((gp, up))
    if packed is None:
        return False
    _fuse_lora_linear(dp)
    mlp._halo_packed_w_gu, orig, inter = packed, mlp.forward, gp.base_layer.out_features

    def _fwd(self, x: torch.Tensor):
        w = getattr(self, "_halo_packed_w_gu", None)
        if w is not None and x.is_cuda and x.numel() > 0 and x.dtype == w.dtype and get_core_ptx_ext() is not None:
            g, u = _extract_lora_parts(self.gate_proj, x.dtype), _extract_lora_parts(self.up_proj, x.dtype)
            if g is not None and u is not None:
                return self.down_proj(
                    _FusedPackedLoRAFn.apply(x, w, (inter, inter), (g[3], u[3]), True, g[1], g[2], u[1], u[2])
                )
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

    def _fwd(self, hidden_states, position_embeddings, **kw):
        w, h = getattr(self, "_halo_packed_w_qkv", None), hidden_states
        if w is not None and h.is_cuda and h.numel() > 0 and h.dtype == w.dtype:
            ps = [_extract_lora_parts(getattr(self, k), h.dtype) for k in ("q_proj", "k_proj", "v_proj")]
            if all(p is not None for p in ps):
                ab = [t for p in ps for t in (p[1], p[2])]
                qkv = _FusedPackedLoRAFn.apply(h, w, (qd, kvd, kvd), tuple(p[3] for p in ps), False, *ab)
                out, aw = _run_qkv_attn_tail(self, qkv, position_embeddings, kw)
                return self.o_proj(out), aw
        return orig(hidden_states, position_embeddings, **kw)

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def _stamp_replay_meta(layers: nn.ModuleList, hdim: int) -> None:
    n_layers = len(layers)
    for ly in layers:
        ly._halo_num_layers = n_layers
        attn, mlp = getattr(ly, "self_attn", None), getattr(ly, "mlp", None)
        qkv_d = getattr(getattr(attn, "qkv_weight", None), "shape", (0,))[0] if attn is not None else 0
        if qkv_d == 0 and attn is not None:
            qkv_d = getattr(attn, "_halo_tp_qkv_local", 0)
        gu_d = getattr(getattr(mlp, "gate_up_weight", None), "shape", (0,))[0] if mlp is not None else 0
        if gu_d == 0 and mlp is not None:
            gu_d = getattr(mlp, "_halo_tp_gu_local", 0)
        per_tok = (qkv_d + gu_d + 2 * hdim) * 2
        if attn is not None:
            attn._halo_num_layers, attn._halo_replay_per_tok = n_layers, per_tok
        if mlp is not None:
            mlp._halo_num_layers, mlp._halo_replay_per_tok = n_layers, per_tok


class _CUDAGraphBackboneFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gstate: dict, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *params):
        gstate["h"].copy_(h)
        gstate["cos"].copy_(cos)
        gstate["sin"].copy_(sin)
        gstate["fwd_g"].replay()
        ctx.gstate = gstate
        return gstate["out"].clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gstate = ctx.gstate
        gstate["dout"].copy_(grad_out)
        gstate["bwd_g"].replay()
        return (None, gstate["dh"].clone(), None, None, *gstate["pgrads"])


def _fuse_residual_norms(backbone: nn.Module) -> int:
    layers, fn = getattr(backbone, "layers", None), getattr(backbone, "norm", None)
    ok_b = isinstance(layers, nn.ModuleList) and bool(layers) and isinstance(getattr(fn, "weight", None), nn.Parameter)
    if not ok_b:
        return 0
    hdim = int(fn.weight.shape[0])
    _stamp_replay_meta(layers, hdim)
    if hdim <= 0 or hdim > 4096 or (hdim % 8) != 0:
        return 0
    for ly in layers:
        has_all = all(hasattr(ly, k) for k in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp"))
        if getattr(ly, _FUSED_MARKER, False) or not has_all:
            return 0
        w1, w2 = getattr(ly.input_layernorm, "weight", None), getattr(ly.post_attention_layernorm, "weight", None)
        if not (isinstance(w1, nn.Parameter) and isinstance(w2, nn.Parameter)):
            return 0
    rbox: list[torch.Tensor | None] = [None]
    cg_done, cg_capturing, cg_steps = [False], [False], [0]
    cg_cache: dict[tuple, dict] = {}

    def _add_norm(x: torch.Tensor, prev: torch.Tensor | None, w: torch.Tensor, eps: float):
        wl = _unwrap_local_tensor(w)
        assert wl is not None
        if x.is_cuda and x.dtype in _HALF_DTYPES and x.shape[-1] <= 4096 and (x.shape[-1] % 8) == 0:
            return ptx_fused_add_rmsnorm(x, prev, wl, eps)
        res = x if prev is None else (x + prev)
        return F.rms_norm(res, (res.shape[-1],), _cast(wl, res.dtype), eps), res

    def _can_cudagraph(h: torch.Tensor, kw: dict) -> tuple[torch.Tensor, torch.Tensor] | None:
        if cg_capturing[0] or getattr(backbone, "gradient_checkpointing", False) or fn.weight.grad is not None:
            return None
        if not (
            layers[0].training and torch.is_grad_enabled() and h.is_cuda and h.dtype in _HALF_DTYPES and h.ndim == 3
        ):
            return None
        if h.shape[0] * h.shape[1] > 4096:
            return None
        if (
            kw.get("attention_mask") is not None
            or kw.get("past_key_values") is not None
            or kw.get("cache") is not None
            or kw.get("output_attentions", False)
            or kw.get("output_hidden_states", False)
            or kw.get(TREE_ATTENTION_KEY) is not None
        ):
            return None
        va = _extract_varlen_args(h.shape[0], kw)
        if va is not None or kw.get("cu_seq_lens_q") is not None or kw.get("cu_seqlens_q") is not None:
            return None
        pos = kw.get("position_embeddings")
        if not (isinstance(pos, tuple) and len(pos) == 2 and pos[0].is_cuda and pos[1].is_cuda):
            return None
        return pos[0], pos[1]

    def _capture_graph(
        h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, params: tuple[nn.Parameter, ...]
    ) -> dict:
        sh = h.detach().clone().requires_grad_(True)
        sc, ss = cos.detach().clone(), sin.detach().clone()
        sdout = torch.empty_like(sh)
        cap_s = torch.cuda.Stream(device=h.device)
        cur_s = torch.cuda.current_stream(h.device)
        cap_s.wait_stream(cur_s)
        cg_capturing[0] = True
        try:
            with torch.cuda.stream(cap_s):

                def _run_eager():
                    rbox[0] = None
                    x = sh
                    pos = (sc, ss)
                    for ly in layers:
                        x = ly(x, position_embeddings=pos)
                    return fn(x)

                ow = _run_eager()
                gw = torch.autograd.grad((ow,), (sh, *params), (sdout,))
                del ow, gw
                pool = torch.cuda.graph_pool_handle()
                fg, bg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(fg, pool=pool):
                    sout = _run_eager()
                with torch.cuda.graph(bg, pool=pool):
                    gs = torch.autograd.grad((sout,), (sh, *params), (sdout,))
        finally:
            cg_capturing[0] = False
            rbox[0] = None
        cur_s.wait_stream(cap_s)
        return {
            "fwd_g": fg,
            "bwd_g": bg,
            "h": sh,
            "cos": sc,
            "sin": ss,
            "out": sout,
            "dout": sdout,
            "dh": gs[0],
            "pgrads": gs[1:],
            "params": params,
            "ptrs": tuple(p.data_ptr() for p in params),
        }

    def _mk(is_first: bool):
        def _body(self, hidden_states, **kw):
            gc = getattr(backbone, "gradient_checkpointing", False) or getattr(self, "gradient_checkpointing", False)
            out_hs = kw.pop("output_hidden_states", False)
            prev = None if (is_first or gc) else rbox[0]
            rbox[0] = None
            normed, res = _add_norm(hidden_states, prev, self.input_layernorm.weight, self._halo_in_eps)
            attn_out, _ = self.self_attn(hidden_states=normed, **kw)
            mlp_in, res = _add_norm(attn_out, res, self.post_attention_layernorm.weight, self._halo_post_eps)
            if (gc or out_hs) and hasattr(self.mlp, "_halo_mlp_with_res"):
                return self.mlp._halo_mlp_with_res(mlp_in, res)
            mlp_out = self.mlp(mlp_in)
            if not out_hs and not gc:
                rbox[0] = res
                return mlp_out
            return res + mlp_out

        def _fwd(self, hidden_states, **kw):
            if is_first:
                cg_done[0] = False
                pos = _can_cudagraph(hidden_states, kw)
                if pos is not None:
                    cg_steps[0] += 1
                    if cg_steps[0] >= 2:
                        cos, sin = pos
                        key = (tuple(hidden_states.shape), hidden_states.dtype, tuple(cos.shape), hidden_states.device)
                        gstate = cg_cache.get(key)
                        if gstate is not None and not all(
                            p.data_ptr() == ptr for p, ptr in zip(gstate["params"], gstate["ptrs"], strict=True)
                        ):
                            cg_cache.clear()
                            gstate = None
                        if gstate is None:
                            params = tuple(p for p in (*layers.parameters(), *fn.parameters()) if p.requires_grad)
                            if params and all(
                                p.is_cuda and p.is_leaf and not hasattr(p, "_local_tensor") for p in params
                            ):
                                cg_cache.clear()
                                gstate = cg_cache[key] = _capture_graph(hidden_states, cos, sin, params)
                        if gstate is not None:
                            cg_done[0] = True
                            return _CUDAGraphBackboneFn.apply(gstate, hidden_states, cos, sin, *gstate["params"])
            elif cg_done[0]:
                return hidden_states
            if getattr(self, "gradient_checkpointing", False) and self.training and torch.is_grad_enabled():
                ck = getattr(self, "_gradient_checkpointing_func", None)
                if ck is not None:
                    if not getattr(ck, "_ep_scoped", False):
                        ck = scoped_checkpoint_func(ck)
                        self._gradient_checkpointing_func = ck
                    return ck(functools.partial(_body, self, **kw), hidden_states)
            return _body(self, hidden_states, **kw)

        return _fwd

    def _final(self, x: torch.Tensor) -> torch.Tensor:
        if cg_done[0]:
            cg_done[0] = False
            return x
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


def install_qwen3_sm90_ptx_fusions(model: nn.Module, *, optimizer=None) -> dict[str, int]:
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
    replaced: dict[int, tuple[nn.Parameter, str]] = {}
    for idx, ly in enumerate(layers):
        if getattr(ly, "mlp", None) is not None:
            if _fuse_dense_mlp(ly.mlp, replaced, f"model.layers.{idx}.mlp."):
                counts["mlp"] += 1
            elif _fuse_lora_mlp(ly.mlp):
                counts["lora_mlp"] += 1
        if getattr(ly, "self_attn", None) is not None:
            if _fuse_dense_attn(ly.self_attn, replaced, f"model.layers.{idx}.self_attn."):
                counts["attn"] += 1
            elif _fuse_lora_attn(ly.self_attn):
                counts["lora_attn"] += 1
    _sync_optimizer_packed_params(optimizer, replaced)
    if backbone is not None:
        counts["res_norm"] = _fuse_residual_norms(backbone)
    if any(counts.values()) and is_global_main_process():
        logger.info(f"Installed Qwen3 SM90A PTX fusions: {counts}")
    return counts
