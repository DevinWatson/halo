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
from torch.distributed.tensor import DTensor, Shard

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm90_ptx_norms_and_loss import (
    DEFAULT_CHUNK_ROWS,
    causal_lm_ptx_softcap_loss,
    get_core_ptx_ext,
    launch_async_active_labels,
)
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_LN2 = math.log(2.0)
_PTX_FUSED_HEAD_MARKER = "_halo_ptx_fused_head_installed"


def tp_vocab_parallel_ptx_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: DTensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    logit_scale: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    active_label_handle=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vocab-parallel active-token PTX FLCE for a ``Shard(0)`` 1-D TP ``lm_head.weight``."""
    if not isinstance(lm_head_weight, DTensor):
        raise RuntimeError(f"Expected TP Shard(0) DTensor lm_head.weight, got {type(lm_head_weight).__name__}")
    mesh = lm_head_weight.device_mesh
    names = mesh.mesh_dim_names or ()
    if "tp" in names:
        tp_idx = names.index("tp")
        if lm_head_weight.placements[tp_idx] != Shard(0):
            raise RuntimeError(f"Expected Shard(0) on tp dim, got {lm_head_weight.placements}")
        tp_mesh = mesh["tp"]
    elif mesh.ndim == 1 and lm_head_weight.placements == (Shard(0),):
        tp_mesh = mesh
    else:
        raise RuntimeError(
            f"Expected 1-D or ('dp','tp') Shard(0) lm_head.weight, got {mesh} {lm_head_weight.placements}"
        )
    tp_group, tp_rank, tp_world, w_local = (
        tp_mesh.get_group(),
        tp_mesh.get_local_rank(),
        tp_mesh.size(),
        lm_head_weight.to_local(),
    )
    vocab_total, v_loc = int(lm_head_weight.shape[0]), int(w_local.shape[0])
    if vocab_total != v_loc * tp_world:
        raise RuntimeError(f"TP vocab_total={vocab_total} not divisible by tp_world={tp_world}")
    vocab_start = tp_rank * v_loc

    def _tp_chunk_ce(ext, lc, yc, loss_sl, corr_sl, ign, cap, has_sc, lscale, has_ls, wg, dscale_opt):
        m, dev = lc.shape[0], lc.device
        okey, fb = (
            torch.empty((m,), device=dev, dtype=torch.int64),
            torch.empty((6 * m,), device=dev, dtype=torch.float32),
        )
        lmax, lsum, ltgt, gmax, sbuf = (
            fb[:m],
            fb[m : 2 * m],
            fb[2 * m : 3 * m],
            fb[3 * m : 4 * m],
            fb[4 * m : 6 * m].view(2, m),
        )
        ext.tp_vocab_ce_stats_cuda(
            lc, yc, okey, lmax, lsum, ltgt, vocab_start, vocab_total, ign, cap, has_sc, lscale, has_ls
        )
        dist.all_reduce(okey, op=dist.ReduceOp.MAX, group=tp_group)
        ext.tp_vocab_ce_combine_stats_cuda(okey, yc, lmax, lsum, ltgt, sbuf, gmax, corr_sl, vocab_total, ign)
        dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=tp_group)
        lse2 = gmax + torch.log2(sbuf[0].clamp(min=1e-38))
        raw = (lse2 - sbuf[1]) * _LN2
        loss_sl.copy_(torch.where((yc != ign) & (yc >= 0) & (yc < vocab_total), raw, torch.zeros_like(raw)))
        if wg:
            ext.tp_vocab_ce_grad_inplace_cuda(
                lc, yc, lse2, vocab_start, vocab_total, ign, cap, has_sc, lscale, has_ls, dscale_opt
            )

    out = causal_lm_ptx_softcap_loss(
        hidden_states,
        w_local,
        labels=labels,
        shift_labels=shift_labels,
        num_items_in_batch=num_items_in_batch,
        softcap=softcap,
        logit_scale=logit_scale,
        ignore_index=ignore_index,
        chunk_rows=chunk_rows,
        return_accuracy=True,
        active_label_handle=active_label_handle,
        tp_hooks=(_tp_chunk_ce, lambda g: dist.all_reduce(g, op=dist.ReduceOp.SUM, group=tp_group), vocab_total),
    )
    assert isinstance(out, tuple)
    return out


def _is_tp_sharded_head(head: nn.Linear) -> bool:
    w = head.weight
    if not isinstance(w, DTensor):
        return False
    names = w.device_mesh.mesh_dim_names or ()
    return (
        (isinstance(w.placements[names.index("tp")], Shard) and w.placements[names.index("tp")].dim == 0)
        if "tp" in names
        else (w.device_mesh.ndim == 1 and w.placements == (Shard(0),))
    )


_DROP_KEYS = frozenset(
    {
        "labels",
        "shift_labels",
        "num_items_in_batch",
        "ignore_index",
        "label_smoothing",
        "z_loss",
        "return_token_accuracy",
        "use_token_scaling",
        "logits_to_keep",
    }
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
    is_tp = tp_size > 1 and _is_tp_sharded_head(head)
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
        ign, keep, nib = (
            int(kwargs.get("ignore_index", LABEL_IGNORE_INDEX)),
            kwargs.get("logits_to_keep", 0),
            kwargs.get("num_items_in_batch"),
        )
        ah = launch_async_active_labels(
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=int(tr.vocab_size or v_tot),
            ignore_index=ign,
            logits_to_keep=keep,
        )
        out = self.model(*args, **fk)
        sl = slice(-keep, None) if isinstance(keep, int) else keep
        h = tr.scale_hidden(out.last_hidden_state[:, sl, :])
        if tr.logit_scale is not None:
            h = h * tr.logit_scale
        kw = {
            "labels": labels,
            "shift_labels": shift_labels,
            "num_items_in_batch": nib,
            "softcap": tr.softcap,
            "ignore_index": ign,
            "active_label_handle": ah,
        }
        if is_tp:
            loss, acc = tp_vocab_parallel_ptx_loss(h, self.lm_head.weight, **kw)
        else:
            loss, acc = causal_lm_ptx_softcap_loss(
                h, self.lm_head.weight, unpadded_vocab_size=tr.vocab_size, return_accuracy=True, **kw
            )
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=acc,
            logits=None,
            cache=getattr(out, resolve_cache_name(self.model.forward), None),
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
