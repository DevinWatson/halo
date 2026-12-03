"""Zero-sync Hopper sm_90a PTX vocab-parallel & universal active-token fused linear cross-entropy.

Eliminates full ``[B*S, V]`` logits all-gather and FP32 logits materialization under Tensor Parallelism
(``colwise_gather_output`` sharded ``lm_head``) and multimodal wrappers (e.g. Qwen3.5-35B-A3B ``V=248,320``).
"""

from __future__ import annotations

import logging
import math
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn as nn
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from torch.distributed.tensor import DTensor, Placement, Shard

from halo.distributed.tensor_parallel.local_linears import _tp_shard, runs_local_forward
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm90_ptx_norms_and_loss import (
    causal_lm_ptx_softcap_loss,
    get_core_ptx_ext,
    launch_async_active_labels,
    warm_core_ptx_ext,
)
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.families.qwen3_sm90_ptx import (
    _FUSED_MARKER,
    _attn_common_ok,
    _bind_instance_forward,
    _cast,
    _fuse_residual_norms,
    _replay_budget_ok,
    _run_qkv_attn_tail,
    _stamp_attn_meta,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_LN2 = math.log(2.0)
_PTX_FUSED_HEAD_MARKER = "_halo_ptx_fused_head_installed"


def _tp_mesh_for(w: object, want: Placement):
    if not isinstance(w, DTensor) or not w.is_floating_point():
        return None
    mesh, names = w.device_mesh, (w.device_mesh.mesh_dim_names or ())
    if "tp" in names:
        return mesh["tp"] if w.placements[names.index("tp")] == want else None
    return mesh if (mesh.ndim == 1 and w.placements == (want,)) else None


def tp_vocab_parallel_ptx_loss(hidden_states: torch.Tensor, lm_head_weight: DTensor, labels=None, **kw):
    """Vocab-parallel active-token PTX FLCE for a ``Shard(0)`` 1-D TP ``lm_head.weight``."""
    tp_mesh = _tp_mesh_for(lm_head_weight, Shard(0))
    if tp_mesh is None:
        raise RuntimeError(f"Expected TP Shard(0) DTensor lm_head.weight, got {type(lm_head_weight).__name__}")
    tp_group, tp_rank, tp_world = tp_mesh.get_group(), tp_mesh.get_local_rank(), tp_mesh.size()
    w_local = lm_head_weight.to_local()
    vocab_total, v_loc = int(lm_head_weight.shape[0]), int(w_local.shape[0])
    if vocab_total != v_loc * tp_world:
        raise RuntimeError(f"TP vocab_total={vocab_total} not divisible by tp_world={tp_world}")
    vocab_start = tp_rank * v_loc

    def _tp_chunk_ce(ext, lc, yc, loss_sl, corr_sl, ign, cap, has_sc, lscale, has_ls, wg, dscale_opt):
        m, dev = lc.shape[0], lc.device
        okey = torch.empty((m,), device=dev, dtype=torch.int64)
        fb = torch.empty((6 * m,), device=dev, dtype=torch.float32)
        lmax, lsum, ltgt, gmax, sbuf = (
            fb[:m],
            fb[m : 2 * m],
            fb[2 * m : 3 * m],
            fb[3 * m : 4 * m],
            fb[4 * m :].view(2, m),
        )
        tail = (vocab_start, vocab_total, ign, cap, has_sc, lscale, has_ls)
        ext.tp_vocab_ce_stats_cuda(lc, yc, okey, lmax, lsum, ltgt, *tail)
        dist.all_reduce(okey, op=dist.ReduceOp.MAX, group=tp_group)
        ext.tp_vocab_ce_combine_stats_cuda(okey, yc, lmax, lsum, ltgt, sbuf, gmax, corr_sl, vocab_total, ign)
        dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=tp_group)
        lse2 = gmax + torch.log2(sbuf[0].clamp(min=1e-38))
        raw = (lse2 - sbuf[1]) * _LN2
        loss_sl.copy_(torch.where((yc != ign) & (yc >= 0) & (yc < vocab_total), raw, torch.zeros_like(raw)))
        if wg:
            ext.tp_vocab_ce_grad_inplace_cuda(lc, yc, lse2, *tail, dscale_opt)

    hooks = (_tp_chunk_ce, lambda g: dist.all_reduce(g, op=dist.ReduceOp.SUM, group=tp_group), vocab_total)
    out = causal_lm_ptx_softcap_loss(hidden_states, w_local, labels=labels, return_accuracy=True, tp_hooks=hooks, **kw)
    assert isinstance(out, tuple)
    return out


_DROP_KEYS = frozenset(
    "labels shift_labels num_items_in_batch ignore_index label_smoothing z_loss "
    "return_token_accuracy use_token_scaling logits_to_keep".split()
)


def install_ptx_fused_sft_head(model: nn.Module, *, tp_size: int = 1) -> bool:
    """Install zero-sync active-token SM90A PTX FLCE on ``model.forward`` for SFT training (TP, LoRA & VLM heads)."""
    model = base_transformers_model(model)
    if getattr(model, _PTX_FUSED_HEAD_MARKER, False) or not torch.cuda.is_available() or get_core_ptx_ext() is None:
        return False
    head, backbone = getattr(model, "lm_head", None), getattr(model, "model", None)
    if not isinstance(head, nn.Linear) or backbone is None:
        return False
    if head.bias is not None or any(getattr(m, "base_layer", None) is head for m in model.modules()):
        return False
    orig = model.forward
    if tp_size <= 1 and getattr(orig, "_halo_ptx_flce", False):
        return False
    tr = resolve_head_transform_spec(type(model)).transform(model.config)
    is_tp = tp_size > 1 and _tp_mesh_for(head.weight, Shard(0)) is not None
    if (tp_size > 1 and not is_tp) or (is_tp and tr.vocab_size is not None):
        return False
    v_tot = int(head.out_features)

    def ptx_sft_head_forward(self, *args, skip_logits: bool | None = None, **kwargs):
        labels, shift_labels = kwargs.get("labels"), kwargs.get("shift_labels")
        aux = bool(kwargs.get("output_router_logits") or get_config_field(self.config, "output_router_logits", False))
        ok = (
            (skip_logits is True or (skip_logits is None and self.training))
            and (labels is not None or shift_labels is not None)
            and not (aux or kwargs.get("label_smoothing", 0.0) or kwargs.get("z_loss", 0.0))
            and not kwargs.get("use_token_scaling", False)
            and getattr(self.lm_head, "bias", None) is None
        )
        if not ok:
            return orig(*args, skip_logits=skip_logits, **kwargs) if skip_logits is not None else orig(*args, **kwargs)
        fk = {k: v for k, v in kwargs.items() if k not in _DROP_KEYS}
        ign, keep = int(kwargs.get("ignore_index", LABEL_IGNORE_INDEX)), kwargs.get("logits_to_keep", 0)
        v_eff = int(tr.vocab_size or v_tot)
        ah = launch_async_active_labels(
            labels=labels, shift_labels=shift_labels, vocab_size=v_eff, ignore_index=ign, logits_to_keep=keep
        )
        out = self.model(*args, **fk)
        sl = slice(-keep, None) if isinstance(keep, int) else keep
        h = tr.scale_hidden(out.last_hidden_state[:, sl, :])
        if tr.logit_scale is not None:
            h = h * tr.logit_scale
        loss_fn = tp_vocab_parallel_ptx_loss if is_tp else causal_lm_ptx_softcap_loss
        ex = {} if is_tp else {"unpadded_vocab_size": tr.vocab_size, "return_accuracy": True}
        loss, acc = loss_fn(
            h,
            self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            softcap=tr.softcap,
            ignore_index=ign,
            active_label_handle=ah,
            **ex,
        )
        ck = resolve_cache_name(self.model.forward)
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=acc,
            logits=None,
            cache=getattr(out, ck, None),
            hidden_states=getattr(out, "hidden_states", None),
            attentions=getattr(out, "attentions", None),
            router_logits=getattr(out, "router_logits", None),
        )

    model.forward = MethodType(ptx_sft_head_forward, model)
    setattr(model, _PTX_FUSED_HEAD_MARKER, True)
    if is_global_main_process():
        mode = "TP vocab-parallel" if is_tp else "active-token PTX FLCE"
        logger.info(f"Installed SM90A PTX fused SFT head on {type(model).__name__} ({mode}, V={v_tot})")
    return True


class _PTXSplitProjFn(torch.autograd.Function):
    """Zero-copy strided TP multi-projection (QKV or packed SwiGLU MLP) with fused TP all-reduces & replay."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_down: torch.Tensor | None,
        tp_grp,
        replay_slot,
        is_recompute: bool,
        cache_ok: bool,
        *weights: torch.Tensor,
    ):
        orig = x.shape
        x2 = x.contiguous().view(-1, orig[-1])
        m, dt = x2.shape[0], x2.dtype
        ws = tuple(_cast(w, dt) for w in weights)
        splits = tuple(w.shape[0] for w in ws)
        wd_dt = w_down.dtype if w_down is not None else None
        ctx.meta = (orig, splits, tuple(w.dtype for w in weights), wd_dt, tp_grp)
        if is_recompute and replay_slot is not None and "buf" in replay_slot:
            buf = replay_slot.pop("buf")
            if w_down is not None:
                wd = _cast(w_down, dt)
                out = replay_slot.pop("out")
                ctx.save_for_backward(x2, buf, wd, *ws)
                return out.view(*orig[:-1], wd.shape[0])
            ctx.save_for_backward(x2, *ws)
            return buf.view(*orig[:-1], buf.shape[1])
        buf = torch.empty((m, sum(splits)), device=x2.device, dtype=dt)
        if m > 0:
            off = 0
            for w, r in zip(ws, splits, strict=True):
                torch.mm(x2, w.t(), out=buf[:, off : off + r])
                off += r
        if w_down is not None:
            wd = _cast(w_down, dt)
            h = get_core_ptx_ext().packed_swiglu_fwd_cuda(buf)
            out = torch.mm(h, wd.t()) if m > 0 else torch.empty((0, wd.shape[0]), device=x2.device, dtype=dt)
            if tp_grp is not None and m > 0:
                dist.all_reduce(out, group=tp_grp)
            if replay_slot is not None and not is_recompute and cache_ok and m > 0:
                replay_slot["buf"] = buf.detach()
                replay_slot["out"] = out.detach()
            ctx.save_for_backward(x2, buf, wd, *ws)
            return out.view(*orig[:-1], wd.shape[0])
        if replay_slot is not None and not is_recompute and cache_ok and m > 0:
            replay_slot["buf"] = buf.detach()
        ctx.save_for_backward(x2, *ws)
        return buf.view(*orig[:-1], buf.shape[1])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        orig, splits, w_dts, wd_dt, tp_grp = ctx.meta
        saved = ctx.saved_tensors
        has_down = wd_dt is not None
        x2, buf, wd, ws = (saved[0], saved[1], saved[2], saved[3:]) if has_down else (saved[0], None, None, saved[1:])
        need_dx, need_wd = bool(ctx.needs_input_grad[0]), bool(has_down and ctx.needs_input_grad[1])
        if x2.shape[0] == 0:
            dx = torch.zeros(orig, device=x2.device, dtype=x2.dtype) if need_dx else None
            dwd = torch.zeros_like(wd, dtype=wd_dt) if (need_wd and wd is not None) else None
            dws = [
                torch.zeros_like(w, dtype=wdt) if ctx.needs_input_grad[6 + i] else None
                for i, (w, wdt) in enumerate(zip(ws, w_dts, strict=True))
            ]
            return dx, dwd, None, None, None, None, *dws
        dwd = None
        if has_down and wd is not None and buf is not None:
            dy2 = dy.contiguous().to(x2.dtype).view(-1, wd.shape[0])
            dh = torch.mm(dy2, wd)
            dbuf, h = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dh, buf, need_wd)
            if need_wd and h is not None:
                dwd = _cast(torch.mm(dy2.t(), h), wd_dt)
            del h, dh
        else:
            dbuf = dy.contiguous().to(x2.dtype).view(-1, sum(splits))
        dx, off = None, 0
        if need_dx:
            for w, r in zip(ws, splits, strict=True):
                ds = dbuf[:, off : off + r]
                dx = torch.mm(ds, w) if dx is None else dx.addmm_(ds, w)
                off += r
        ar_work = dist.all_reduce(dx, group=tp_grp, async_op=True) if (dx is not None and tp_grp is not None) else None
        dws: list[torch.Tensor | None] = [None] * len(ws)
        off = 0
        for i, (r, wdt) in enumerate(zip(splits, w_dts, strict=True)):
            if ctx.needs_input_grad[6 + i]:
                dws[i] = _cast(torch.mm(dbuf[:, off : off + r].t(), x2), wdt)
            off += r
        del dbuf
        if ar_work is not None:
            ar_work.wait()
        if dx is not None:
            dx = dx.view(orig)
        return dx, dwd, None, None, None, None, *dws


class _PTXReplayRowLinearFn(torch.autograd.Function):
    """Rowwise TP linear (o_proj) that skips forward GEMM + TP all-reduce during RecomputeScope pass 2."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, tp_grp, replay_slot, is_recompute: bool, cache_ok: bool):
        orig = x.shape
        x2 = x.contiguous().view(-1, orig[-1])
        m, dt = x2.shape[0], x2.dtype
        w = _cast(weight, dt)
        ctx.meta = (orig, weight.dtype)
        if is_recompute and replay_slot is not None and "y" in replay_slot:
            y = replay_slot.pop("y")
        else:
            y = torch.mm(x2, w.t()) if m > 0 else torch.empty((0, w.shape[0]), device=x2.device, dtype=dt)
            if tp_grp is not None and m > 0:
                dist.all_reduce(y, group=tp_grp)
            if replay_slot is not None and not is_recompute and cache_ok and m > 0:
                replay_slot["y"] = y.detach()
        ctx.save_for_backward(x2, w)
        return y.view(*orig[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, w = ctx.saved_tensors
        orig, w_dt = ctx.meta
        need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if x2.shape[0] == 0:
            dx = torch.zeros(orig, device=x2.device, dtype=x2.dtype) if need_dx else None
            dw = torch.zeros_like(w, dtype=w_dt) if need_dw else None
            return dx, dw, None, None, None, None
        dy2 = dy.contiguous().to(x2.dtype).view(-1, w.shape[0])
        dx = torch.mm(dy2, w).view(orig) if need_dx else None
        dw = _cast(torch.mm(dy2.t(), x2), w_dt) if need_dw else None
        return dx, dw, None, None, None, None


def _tp_proj_group(proj: object, want: Placement) -> tuple[dist.ProcessGroup, int] | None:
    if type(proj) is not nn.Linear or proj.bias is not None or not runs_local_forward(proj):
        return None
    tm = _tp_mesh_for(proj.weight, want)
    if tm is None or tm.size() <= 1:
        return None
    if want == Shard(0) and getattr(proj, TP_OUTPUT_SHARD_SIZE_ATTR, 1) != tm.size():
        return None
    return tm.get_group(), tm.size()


def _fuse_tp_mlp(mlp: nn.Module) -> bool:
    gp, up, dp = (getattr(mlp, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
    if getattr(mlp, _FUSED_MARKER, False) or not is_silu_activation(getattr(mlp, "act_fn", None)):
        return False
    infos = (_tp_proj_group(gp, Shard(0)), _tp_proj_group(up, Shard(0)), _tp_proj_group(dp, Shard(1)))
    if any(i is None for i in infos) or len(set(infos)) != 1:
        return False
    assert infos[0] is not None and isinstance(gp, nn.Linear) and isinstance(up, nn.Linear)
    tp_grp, world = infos[0]
    if gp.out_features != up.out_features or gp.out_features % (world * 8) != 0:
        return False

    mlp._halo_tp_gu_local = (gp.out_features + up.out_features) // world

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        wg, wu = _tp_shard(self.gate_proj.weight, "gate_proj"), _tp_shard(self.up_proj.weight, "up_proj")
        wd = _tp_shard(self.down_proj.weight, "down_proj")
        scope = active_recompute_scope()
        slot = scope.slot(self, "tp_mlp") if (scope is not None and scope.grad_enabled) else None
        is_rec = bool(scope.is_recompute) if slot is not None else False
        ok = (
            _replay_budget_ok(
                x,
                int(getattr(self, "_halo_replay_per_tok", (self._halo_tp_gu_local + x.shape[-1]) * 2)),
                int(getattr(self, "_halo_num_layers", 36)),
                tp_safe=True,
            )
            if (slot is not None and not is_rec)
            else False
        )
        return _PTXSplitProjFn.apply(x, wd, tp_grp, slot, is_rec, ok, wg, wu)

    _bind_instance_forward(mlp, _fwd)
    setattr(mlp, _FUSED_MARKER, True)
    return True


def _fuse_tp_attn(attn: nn.Module) -> bool:
    qp, kp, vp, op = (getattr(attn, k, None) for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    if getattr(attn, _FUSED_MARKER, False) or not _attn_common_ok(attn):
        return False
    infos = (*(_tp_proj_group(p, Shard(0)) for p in (qp, kp, vp)), _tp_proj_group(op, Shard(1)))
    if any(i is None for i in infos) or len(set(infos)) != 1:
        return False
    assert infos[0] is not None and all(isinstance(p, nn.Linear) for p in (qp, kp, vp))
    tp_grp, world = infos[0]
    if kp.out_features != vp.out_features or qp.out_features % (world * 128) or kp.out_features % (world * 128):
        return False
    _stamp_attn_meta(attn, qp.out_features // world, kp.out_features // world)
    attn._halo_tp_qkv_local = (qp.out_features + kp.out_features + vp.out_features) // world

    def _fwd(self, hidden_states, position_embeddings, **kw):
        wq, wk = _tp_shard(self.q_proj.weight, "q_proj"), _tp_shard(self.k_proj.weight, "k_proj")
        wv = _tp_shard(self.v_proj.weight, "v_proj")
        scope = active_recompute_scope()
        has_sc = scope is not None and scope.grad_enabled
        q_slot = scope.slot(self, "tp_qkv") if has_sc else None
        is_rec = bool(scope.is_recompute) if has_sc else False
        ok = (
            _replay_budget_ok(
                hidden_states,
                int(getattr(self, "_halo_replay_per_tok", (self._halo_tp_qkv_local + hidden_states.shape[-1]) * 2)),
                int(getattr(self, "_halo_num_layers", 36)),
                tp_safe=True,
            )
            if (has_sc and not is_rec)
            else False
        )
        qkv = _PTXSplitProjFn.apply(hidden_states, None, tp_grp, q_slot, is_rec, ok, wq, wk, wv)
        out, w = _run_qkv_attn_tail(self, qkv, position_embeddings, kw)
        if has_sc:
            wo = _tp_shard(self.o_proj.weight, "o_proj")
            return _PTXReplayRowLinearFn.apply(out, wo, tp_grp, scope.slot(self, "tp_o"), is_rec, ok), w
        return self.o_proj(out), w

    _bind_instance_forward(attn, _fwd)
    setattr(attn, _FUSED_MARKER, True)
    return True


def install_qwen3_tp_sm90_ptx_fusions(model: nn.Module) -> dict[str, int]:
    """Install TP shared-allreduce + SM90A PTX QKV/SwiGLU/AddRMSNorm fusions on TP Qwen3 models."""
    counts = {"tp_mlp": 0, "tp_attn": 0, "res_norm": 0}
    if not torch.cuda.is_available() or warm_core_ptx_ext() is None:
        return counts
    base = base_transformers_model(model)
    if getattr(getattr(base, "config", None), "model_type", None) != "qwen3":
        return counts
    backbone = getattr(base, "model", None)
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if not isinstance(layers, nn.ModuleList) or not layers:
        return counts
    for ly in layers:
        if getattr(ly, "mlp", None) is not None and _fuse_tp_mlp(ly.mlp):
            counts["tp_mlp"] += 1
        if getattr(ly, "self_attn", None) is not None and _fuse_tp_attn(ly.self_attn):
            counts["tp_attn"] += 1
    if backbone is not None and (counts["tp_mlp"] or counts["tp_attn"]):
        counts["res_norm"] = _fuse_residual_norms(backbone)
    if any(counts.values()) and is_global_main_process():
        logger.info(f"Installed Qwen3 TP SM90A PTX fusions: {counts}")
    return counts
