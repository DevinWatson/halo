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
    if (
        not isinstance(lm_head_weight, DTensor)
        or lm_head_weight.device_mesh.ndim != 1
        or lm_head_weight.placements != (Shard(0),)
    ):
        raise RuntimeError(f"Expected 1-D TP Shard(0) lm_head.weight, got {type(lm_head_weight).__name__}")
    tp_mesh = lm_head_weight.device_mesh
    tp_group, tp_rank, tp_world = tp_mesh.get_group(), tp_mesh.get_local_rank(), tp_mesh.size()
    w_local = lm_head_weight.to_local()
    vocab_total, v_loc = int(lm_head_weight.shape[0]), int(w_local.shape[0])
    if vocab_total != v_loc * tp_world:
        raise RuntimeError(f"TP vocab_total={vocab_total} not divisible by tp_world={tp_world}")
    vocab_start = tp_rank * v_loc

    def _tp_chunk_ce(ext, lc, yc, loss_sl, corr_sl, ign, cap, has_sc, lscale, has_ls, wg, use_act):
        m, dev = lc.shape[0], lc.device
        okey = torch.empty((m,), device=dev, dtype=torch.int64)
        fb = torch.empty((6 * m,), device=dev, dtype=torch.float32)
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
        loss_sl.copy_(
            raw if use_act else torch.where((yc != ign) & (yc >= 0) & (yc < vocab_total), raw, torch.zeros_like(raw))
        )
        if wg:
            ext.tp_vocab_ce_grad_inplace_cuda(lc, yc, lse2, vocab_start, vocab_total, ign, cap, has_sc, lscale, has_ls)

    def _tp_reduce_dh(gh_w: torch.Tensor) -> None:
        dist.all_reduce(gh_w, op=dist.ReduceOp.SUM, group=tp_group)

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
        tp_hooks=(_tp_chunk_ce, _tp_reduce_dh, vocab_total),
    )
    assert isinstance(out, tuple)
    return out


def _is_tp_sharded_head(head: nn.Linear) -> bool:
    weight = head.weight
    if not isinstance(weight, DTensor):
        return False
    names = weight.device_mesh.mesh_dim_names or ()
    if "tp" in names:
        p = weight.placements[names.index("tp")]
        return isinstance(p, Shard) and p.dim == 0
    return weight.device_mesh.ndim == 1 and weight.placements == (Shard(0),)


def install_ptx_fused_sft_head(model: nn.Module, *, tp_size: int = 1) -> bool:
    """Install zero-sync active-token SM90A PTX FLCE on ``model.forward`` for SFT training (TP & VLM heads)."""
    if getattr(model, _PTX_FUSED_HEAD_MARKER, False) or not torch.cuda.is_available() or get_core_ptx_ext() is None:
        return False
    if base_transformers_model(model) is not model:
        return False
    head, backbone = getattr(model, "lm_head", None), getattr(model, "model", None)
    if not isinstance(head, nn.Linear) or backbone is None or head.bias is not None:
        return False
    if any(getattr(mod, "base_layer", None) is head for mod in model.modules()):
        return False
    orig_forward = model.forward
    if tp_size <= 1 and getattr(orig_forward, "__name__", "") == "lce_forward":
        return False
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    is_tp_head = tp_size > 1 and _is_tp_sharded_head(head)
    if (tp_size > 1 and not is_tp_head) or (is_tp_head and transform.vocab_size is not None):
        return False
    vocab_total = int(head.out_features)

    def ptx_sft_head_forward(self, *args, skip_logits: bool | None = None, **kwargs):
        labels, shift_labels = kwargs.get("labels"), kwargs.get("shift_labels")
        wants_aux = bool(
            kwargs.get("output_router_logits") or get_config_field(self.config, "output_router_logits", False)
        )
        can_fuse = (
            (skip_logits is True or (skip_logits is None and self.training))
            and (labels is not None or shift_labels is not None)
            and not wants_aux
            and not kwargs.get("label_smoothing", 0.0)
            and not kwargs.get("z_loss", 0.0)
            and not kwargs.get("use_token_scaling", False)
            and getattr(self.lm_head, "bias", None) is None
        )
        if not can_fuse:
            return (
                orig_forward(*args, skip_logits=skip_logits, **kwargs)
                if skip_logits is not None
                else orig_forward(*args, **kwargs)
            )
        fwd_kwargs = dict(kwargs)
        labels, shift_labels = fwd_kwargs.pop("labels", None), fwd_kwargs.pop("shift_labels", None)
        num_items_in_batch = fwd_kwargs.pop("num_items_in_batch", None)
        ignore_index = int(fwd_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
        for drop_k in ("label_smoothing", "z_loss", "return_token_accuracy", "use_token_scaling"):
            fwd_kwargs.pop(drop_k, None)
        logits_to_keep = fwd_kwargs.pop("logits_to_keep", 0)
        active_handle = launch_async_active_labels(
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=int(transform.vocab_size or vocab_total),
            ignore_index=ignore_index,
            logits_to_keep=logits_to_keep,
        )
        outputs = self.model(*args, **fwd_kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden = transform.scale_hidden(outputs.last_hidden_state[:, slice_indices, :])
        if transform.logit_scale is not None:
            hidden = hidden * transform.logit_scale
        if is_tp_head:
            loss, token_accuracy = tp_vocab_parallel_ptx_loss(
                hidden,
                self.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
                softcap=transform.softcap,
                ignore_index=ignore_index,
                active_label_handle=active_handle,
            )
        else:
            loss, token_accuracy = causal_lm_ptx_softcap_loss(
                hidden,
                self.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
                softcap=transform.softcap,
                unpadded_vocab_size=transform.vocab_size,
                ignore_index=ignore_index,
                return_accuracy=True,
                active_label_handle=active_handle,
            )
        cache_name = resolve_cache_name(self.model.forward)
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
        )

    model.forward = MethodType(ptx_sft_head_forward, model)
    setattr(model, _PTX_FUSED_HEAD_MARKER, True)
    if is_global_main_process():
        logger.info(
            f"Installed SM90A PTX fused SFT head on {type(model).__name__} ({'TP vocab-parallel' if is_tp_head else 'active-token PTX FLCE'}, V={vocab_total})"
        )
    return True
