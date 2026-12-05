"""Hopper SM90A PTX fusions for dense Qwen3 (packed MLP/QKV, fused residual add + norm, direct BSHD FA3)."""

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
    ptx_fused_add_rmsnorm,
    ptx_fused_packed_swiglu_mlp,
    ptx_qkv_qknorm_rope_bshd,
    unwrap_local_tensor,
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


def _replay_budget_ok(x: torch.Tensor, per_tok_bytes: int, n_layers: int) -> bool:
    """O(1) HBM replay budget guard (queries ``memory_allocated()`` once per step when live==0, zero IOCTLs)."""
    if not x.is_cuda or x.numel() == 0 or per_tok_bytes <= 0 or n_layers <= 0:
        return False
    tokens = x.numel() // x.shape[-1]
    need = tokens * per_tok_bytes * n_layers
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    total = _dev_total_mem(x.device)
    if _replay_live_bytes.get(idx, 0) == 0:
        _replay_base_bytes[idx] = int(torch.cuda.memory_allocated(idx))
    base = _replay_base_bytes.get(idx, 0)
    avail = max(0, total - base - _REPLAY_RESERVE_BYTES)
    return need <= avail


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


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return float(getattr(norm, "eps", 1e-6) if eps is None else eps)


def _cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t if t.dtype == dt else t.to(dt)


def _run_qkv_attn_tail(attn, qkv, pos, kw: dict):
    cos, sin = pos
    bsz, seq_len, _ = qkv.shape
    hq, hkv, hd = attn._halo_num_q_heads, attn._halo_num_kv_heads, attn._halo_head_dim
    qw, kw_w = unwrap_local_tensor(attn.q_norm.weight), unwrap_local_tensor(attn.k_norm.weight)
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


def _fuse_dense_mlp(mlp: nn.Module) -> bool:
    gp, up, dp = (getattr(mlp, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
    ok = all(_is_plain_linear(p) for p in (gp, up, dp)) and is_silu_activation(getattr(mlp, "act_fn", None))
    if getattr(mlp, _FUSED_MARKER, False) or not ok:
        return False
    gw, uw = gp.weight, up.weight
    if gw.shape != uw.shape or gw.dtype != uw.dtype or not (gw.requires_grad and uw.requires_grad):
        return False
    rows = gw.shape[0]
    packed = nn.Parameter(torch.cat((gw.data, uw.data), dim=0).contiguous(), requires_grad=True)
    mlp.gate_up_weight = packed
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


def _fuse_dense_attn(attn: nn.Module) -> bool:
    qp, kp, vp, op = (getattr(attn, k, None) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    ok = all(_is_plain_linear(p) for p in (qp, kp, vp, op)) and _attn_common_ok(attn)
    if getattr(attn, _FUSED_MARKER, False) or not ok:
        return False
    qw, kw, vw = qp.weight, kp.weight, vp.weight
    if not (
        qw.requires_grad
        and kw.requires_grad
        and vw.requires_grad
        and qw.dtype == kw.dtype == vw.dtype
        and kw.shape[0] == vw.shape[0]
    ):
        return False
    qd, kvd = qw.shape[0], kw.shape[0]
    w_qkv = torch.cat((qw.data, kw.data, vw.data), dim=0).contiguous()
    packed = nn.Parameter(w_qkv, requires_grad=True)
    attn.qkv_weight = packed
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


def _stamp_replay_meta(layers: nn.ModuleList, hdim: int) -> None:
    n_layers = len(layers)
    for ly in layers:
        ly._halo_num_layers = n_layers
        attn, mlp = getattr(ly, "self_attn", None), getattr(ly, "mlp", None)
        qkv_d = getattr(getattr(attn, "qkv_weight", None), "shape", (0,))[0] if attn is not None else 0
        gu_d = getattr(getattr(mlp, "gate_up_weight", None), "shape", (0,))[0] if mlp is not None else 0
        per_tok = (qkv_d + gu_d + 2 * hdim) * 2
        if attn is not None:
            attn._halo_num_layers, attn._halo_replay_per_tok = n_layers, per_tok
        if mlp is not None:
            mlp._halo_num_layers, mlp._halo_replay_per_tok = n_layers, per_tok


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

    def _add_norm(x: torch.Tensor, prev: torch.Tensor | None, w: torch.Tensor, eps: float):
        wl = unwrap_local_tensor(w)
        assert wl is not None
        if x.is_cuda and x.dtype in _HALF_DTYPES and x.shape[-1] <= 4096 and (x.shape[-1] % 8) == 0:
            return ptx_fused_add_rmsnorm(x, prev, wl, eps)
        res = x if prev is None else (x + prev)
        return F.rms_norm(res, (res.shape[-1],), _cast(wl, res.dtype), eps), res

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
    """Install Hopper SM90A PTX fusions on single-GPU dense Qwen3 models."""
    counts = {"mlp": 0, "attn": 0, "res_norm": 0}
    base = base_transformers_model(model)
    if getattr(getattr(base, "config", None), "model_type", None) != "qwen3":
        return counts
    if not torch.cuda.is_available() or not any(p.is_cuda for p in base.parameters()) or warm_core_ptx_ext() is None:
        return counts
    backbone = getattr(base, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if not isinstance(layers, nn.ModuleList) or not layers:
        return counts
    for ly in layers:
        mlp, attn = getattr(ly, "mlp", None), getattr(ly, "self_attn", None)
        if mlp is not None and optimizer is None and _fuse_dense_mlp(mlp):
            counts["mlp"] += 1
        if attn is not None and optimizer is None and _fuse_dense_attn(attn):
            counts["attn"] += 1
    if backbone is not None:
        counts["res_norm"] = _fuse_residual_norms(backbone)
    if any(counts.values()) and is_global_main_process():
        logger.info(f"Installed Qwen3 SM90A PTX fusions: {counts}")
    return counts
