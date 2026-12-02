"""Zero-sync Hopper sm_90a PTX vocab-parallel & universal active-token fused linear cross-entropy.

Eliminates full ``[B*S, V]`` logits all-gather and FP32 logits materialization under Tensor Parallelism
(``colwise_gather_output`` sharded ``lm_head``) and multimodal wrappers (e.g. Qwen3.5-35B-A3B ``V=248,320``)
while skipping ignored ``-100`` prompt tokens on a side stream overlapped with backbone layers.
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
    _CUDA_PTX_DTYPES,
    _TENSOR_CORE_HALF_DTYPES,
    DEFAULT_CHUNK_ROWS,
    _resolve_chunk_budget,
    _unwrap_local_tensor,
    causal_lm_ptx_softcap_loss,
    finish_async_active_labels,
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


class _TPVocabParallelActiveCEFn(torch.autograd.Function):
    """Chunked vocab-parallel SM90A PTX active-token FLCE over ``Shard(0)`` ``lm_head.weight``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w_local: torch.Tensor,
        labels: torch.Tensor,
        tp_group,
        vocab_start: int,
        vocab_total: int,
        softcap: float | None,
        logit_scale: float | None,
        ignore_idx: int,
        reduction: str,
        chunk_rows: int,
        active_idx: torch.Tensor | None,
        n_active_hint: int,
    ):
        orig = hidden.shape
        hdim, v_loc = orig[-1], w_local.shape[0]
        h_flat = hidden.reshape(-1, hdim)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        gdt = h_flat.dtype if (h_flat.is_cuda and h_flat.dtype in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg = need_dh or need_dw
        use_act = active_idx is not None and 0 <= n_active_hint < n_total

        if use_act and n_active_hint == 0:
            z = torch.zeros((), device=h_flat.device, dtype=torch.float32)
            gh = torch.zeros((n_total, hdim), device=h_flat.device, dtype=gdt) if need_dh else None
            gw = torch.zeros((v_loc, hdim), device=w_local.device, dtype=w_local.dtype) if need_dw else None
            ctx.mark_non_differentiable(z)
            ctx.save_for_backward(gh, gw, torch.ones((), device=h_flat.device, dtype=torch.float32))
            ctx.meta = (orig, hidden.dtype, w_local.dtype)
            return z, z

        if use_act and active_idx is not None:
            h_work = h_flat.index_select(0, active_idx)
            y_work = y_flat.index_select(0, active_idx)
            n_work = int(n_active_hint)
        else:
            h_work, y_work, n_work = h_flat, y_flat, n_total

        budget, min_c = _resolve_chunk_budget(h_work.device)
        eff_c = max(
            1,
            min(int(chunk_rows), max(min_c, budget // max(1, v_loc * torch.empty((), dtype=gdt).element_size()))),
        )
        w_c = (w_local if w_local.dtype == gdt else w_local.to(gdt)).contiguous()
        has_sc, cap = (softcap is not None and float(softcap) > 0.0), (float(softcap) if softcap else 1.0)
        has_ls, lscale = (
            (logit_scale is not None and float(logit_scale) != 1.0),
            (float(logit_scale) if logit_scale else 1.0),
        )
        loss_w = torch.zeros((n_work,), device=h_work.device, dtype=torch.float32)
        corr_w = torch.zeros((n_work,), device=h_work.device, dtype=torch.float32)
        gh_w = torch.empty((n_work, hdim), device=h_work.device, dtype=gdt) if (wg and need_dh) else None
        dw_dt = gdt if (w_local.dtype == gdt and gdt in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        gw_acc = (
            (
                torch.empty((v_loc, hdim), device=w_local.device, dtype=dw_dt)
                if n_work > 0
                else torch.zeros((v_loc, hdim), device=w_local.device, dtype=dw_dt)
            )
            if (wg and need_dw)
            else None
        )
        ext = get_core_ptx_ext() if (h_work.is_cuda and gdt in _CUDA_PTX_DTYPES) else None
        if ext is None:
            raise RuntimeError("TP vocab-parallel PTX CE requires Hopper sm_90a CUDA extension.")

        if n_work > 0:
            max_m = min(n_work, eff_c)
            lbuf = torch.empty((max_m, v_loc), device=h_work.device, dtype=gdt)
            okey_buf = torch.empty((max_m,), device=h_work.device, dtype=torch.int64)
            lmax_buf = torch.empty((max_m,), device=h_work.device, dtype=torch.float32)
            lsum_buf = torch.empty((max_m,), device=h_work.device, dtype=torch.float32)
            ltgt_buf = torch.empty((max_m,), device=h_work.device, dtype=torch.float32)
            gmax_buf = torch.empty((max_m,), device=h_work.device, dtype=torch.float32)
            sbuf_flat = torch.empty((2 * max_m,), device=h_work.device, dtype=torch.float32)
            for st in range(0, n_work, eff_c):
                en = min(st + eff_c, n_work)
                m = en - st
                hc = (h_work[st:en] if h_work.dtype == gdt else h_work[st:en].to(gdt)).contiguous()
                yc = y_work[st:en].contiguous()
                lc = lbuf[:m]
                torch.mm(hc, w_c.t(), out=lc)
                okey, lmax, lsum, ltgt, gmax = okey_buf[:m], lmax_buf[:m], lsum_buf[:m], ltgt_buf[:m], gmax_buf[:m]
                ext.tp_vocab_ce_stats_cuda(
                    lc, yc, okey, lmax, lsum, ltgt, vocab_start, vocab_total, ignore_idx, cap, has_sc, lscale, has_ls
                )
                dist.all_reduce(okey, op=dist.ReduceOp.MAX, group=tp_group)
                sbuf = sbuf_flat[: 2 * m].view(2, m)
                ext.tp_vocab_ce_combine_stats_cuda(
                    okey, yc, lmax, lsum, ltgt, sbuf, gmax, corr_w[st:en], vocab_total, ignore_idx
                )
                dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=tp_group)
                lse2 = gmax + torch.log2(sbuf[0].clamp(min=1e-38))
                if use_act:
                    loss_w[st:en] = (lse2 - sbuf[1]) * _LN2
                else:
                    valid = (yc != ignore_idx) & (yc >= 0) & (yc < vocab_total)
                    loss_w[st:en] = torch.where(valid, (lse2 - sbuf[1]) * _LN2, torch.zeros_like(lse2))
                if wg:
                    ext.tp_vocab_ce_grad_inplace_cuda(
                        lc, yc, lse2, vocab_start, vocab_total, ignore_idx, cap, has_sc, lscale, has_ls
                    )
                    if need_dh and gh_w is not None:
                        torch.mm(lc, w_c, out=gh_w[st:en])
                    if need_dw and gw_acc is not None:
                        a, b = (lc, hc) if lc.dtype == gw_acc.dtype else (lc.to(gw_acc.dtype), hc.to(gw_acc.dtype))
                        if st == 0:
                            torch.mm(a.t(), b, out=gw_acc)
                        else:
                            gw_acc.addmm_(a.t(), b)
            del lbuf, okey_buf, lmax_buf, lsum_buf, ltgt_buf, gmax_buf, sbuf_flat

        if wg and need_dh and gh_w is not None:
            dist.all_reduce(gh_w, op=dist.ReduceOp.SUM, group=tp_group)

        if use_act and gh_w is not None and active_idx is not None:
            gh_f = torch.zeros((n_total, hdim), device=h_flat.device, dtype=gdt)
            gh_f.index_copy_(0, active_idx, gh_w)
            del gh_w
        else:
            gh_f = gh_w

        denom = (
            torch.tensor(float(max(1, n_work)), device=h_flat.device, dtype=torch.float32)
            if use_act
            else ((y_flat != ignore_idx) & (y_flat >= 0) & (y_flat < vocab_total)).float().sum().clamp(min=1.0)
        )
        acc = corr_w.sum() / denom
        inv_d = (
            denom.reciprocal() if reduction == "mean" else torch.ones((), device=h_flat.device, dtype=torch.float32)
        )
        out_loss = loss_w.sum() * inv_d if reduction == "mean" else loss_w.sum()
        ctx.mark_non_differentiable(acc)
        ctx.save_for_backward(gh_f, gw_acc, inv_d)
        ctx.meta = (orig, hidden.dtype, w_local.dtype)
        return out_loss, acc

    @staticmethod
    def backward(ctx, grad_out, _grad_acc):
        gh_f, gw_acc, inv_d = ctx.saved_tensors
        orig, hdt, wdt = ctx.meta
        sc = grad_out.to(inv_d.dtype) * inv_d
        gh = (gh_f.to(inv_d.dtype) * sc).to(hdt).view(orig) if gh_f is not None else None
        gw = None
        if gw_acc is not None:
            gw = gw_acc.mul_(sc.to(gw_acc.dtype)) if gw_acc.dtype == wdt else (gw_acc * sc).to(wdt)
        return gh, gw, None, None, None, None, None, None, None, None, None, None, None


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
    if not isinstance(lm_head_weight, DTensor) or lm_head_weight.device_mesh.ndim != 1:
        raise RuntimeError(
            "tp_vocab_parallel_ptx_loss expects lm_head.weight unsharded onto a 1-D TP mesh "
            f"(got {type(lm_head_weight).__name__})."
        )
    if lm_head_weight.placements != (Shard(0),):
        raise RuntimeError(f"Expected lm_head.weight placement (Shard(0),), got {lm_head_weight.placements}")

    tp_mesh = lm_head_weight.device_mesh
    tp_group, tp_rank, tp_world = tp_mesh.get_group(), tp_mesh.get_local_rank(), tp_mesh.size()
    w_local = lm_head_weight.to_local()
    vocab_total = int(lm_head_weight.shape[0])
    v_loc = int(w_local.shape[0])
    if vocab_total != v_loc * tp_world:
        raise RuntimeError(f"TP vocab_total={vocab_total} not evenly divisible by tp_world={tp_world} (v_loc={v_loc})")
    vocab_start = tp_rank * v_loc

    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]

    hl = _unwrap_local_tensor(hidden_states)
    yl = _unwrap_local_tensor(shift_labels)
    assert hl is not None and yl is not None

    act_idx, n_act = None, -1
    if active_label_handle is not None:
        fin = finish_async_active_labels(active_label_handle)
        if fin is not None and fin[2] == int(yl.numel()):
            act_idx, n_act = fin[0], fin[1]

    loss, acc = _TPVocabParallelActiveCEFn.apply(
        hl,
        w_local,
        yl,
        tp_group,
        vocab_start,
        vocab_total,
        softcap,
        logit_scale,
        int(ignore_index),
        "sum" if num_items_in_batch is not None else "mean",
        int(chunk_rows),
        act_idx,
        int(n_act),
    )
    if num_items_in_batch is not None:
        rd = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            rd.to(device=loss.device, dtype=loss.dtype)
            if rd is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return loss, acc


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
    """Install zero-sync active-token SM90A PTX FLCE on ``model.forward`` for SFT training steps.

    Handles both:
    - Tensor-parallel ``Shard(0)`` ``lm_head`` (e.g. ``qwen3-8b-sft-tp2``), eliminating ``[B*S, V]`` all-gather
      and FP32 logits materialization.
    - Replicated/FSDP2 heads whose model class does not already run our PTX ``lce_forward`` (e.g. Qwen3.5
      ``Qwen3_5MoeForConditionalGeneration`` with ``V=248,320``).

    Eval, non-label forwards, ``skip_logits=False``, biased heads, PEFT-wrapped heads, or active
    ``output_router_logits`` fall straight through to the original forward.
    """
    if getattr(model, _PTX_FUSED_HEAD_MARKER, False):
        return False
    if not torch.cuda.is_available() or get_core_ptx_ext() is None:
        return False

    base = base_transformers_model(model)
    if base is not model:
        return False
    head = getattr(model, "lm_head", None)
    backbone = getattr(model, "model", None)
    if not isinstance(head, nn.Linear) or backbone is None or head.bias is not None:
        return False
    if any(getattr(mod, "base_layer", None) is head for mod in model.modules()):
        return False

    # Already running Halo's PTX lce_forward (e.g. qwen3 with tp_size=1): no extra wrapper needed.
    orig_forward = model.forward
    if tp_size <= 1 and getattr(orig_forward, "__name__", "") == "lce_forward":
        return False

    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    is_tp_head = tp_size > 1 and _is_tp_sharded_head(head)
    if tp_size > 1 and not is_tp_head:
        return False
    if is_tp_head and transform.vocab_size is not None:
        return False

    vocab_total = int(head.out_features)

    def ptx_sft_head_forward(self, *args, skip_logits: bool | None = None, **kwargs):
        labels = kwargs.get("labels")
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        wants_router_aux = bool(
            kwargs.get("output_router_logits") or get_config_field(self.config, "output_router_logits", False)
        )
        can_fuse = (
            (skip_logits is True or (skip_logits is None and self.training))
            and has_labels
            and not wants_router_aux
            and not kwargs.get("label_smoothing", 0.0)
            and not kwargs.get("z_loss", 0.0)
            and not kwargs.get("use_token_scaling", False)
            and getattr(self.lm_head, "bias", None) is None
        )
        if not can_fuse:
            if skip_logits is not None:
                return orig_forward(*args, skip_logits=skip_logits, **kwargs)
            return orig_forward(*args, **kwargs)

        fwd_kwargs = dict(kwargs)
        labels = fwd_kwargs.pop("labels", None)
        shift_labels = fwd_kwargs.pop("shift_labels", None)
        num_items_in_batch = fwd_kwargs.pop("num_items_in_batch", None)
        ignore_index = int(fwd_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX))
        fwd_kwargs.pop("label_smoothing", None)
        fwd_kwargs.pop("z_loss", None)
        fwd_kwargs.pop("return_token_accuracy", None)
        fwd_kwargs.pop("use_token_scaling", None)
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
        mode = f"TP vocab-parallel (tp={tp_size})" if is_tp_head else "active-token PTX FLCE"
        logger.info(f"Installed SM90A PTX fused SFT head on {type(model).__name__} ({mode}, V={vocab_total})")
    return True
