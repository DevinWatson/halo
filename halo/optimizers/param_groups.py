"""Parameter grouping: the weight-decay split every toolkit optimizer builds from, and the tensor-type
split a stock optimizer needs under FSDP2 + EP."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.nn import Parameter

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def decay_groups(
    named_parameters: Iterable[tuple[str, Parameter]],
    decay_parameters: Collection[str] | None,
    weight_decay: float,
    *,
    keep_empty: bool = False,
) -> list[dict[str, Any]]:
    """``[decay group, no-decay group]`` with names under torch's ``param_names`` key, which SR optimizers key noise
    by. ``keep_empty`` keeps an empty group, as the group count defines the index space of a saved optimizer state and
    of a scheduler's per-group updates."""
    decay_names = None if decay_parameters is None else set(decay_parameters)
    decay: list[tuple[str, Parameter]] = []
    no_decay: list[tuple[str, Parameter]] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        (decay if decay_names is None or name in decay_names else no_decay).append((name, param))

    return [
        {
            "params": [param for _, param in named],
            "param_names": [name for name, _ in named],
            "weight_decay": group_decay,
        }
        for named, group_decay in ((decay, weight_decay), (no_decay, 0.0))
        if named or keep_empty
    ]


class _DeferredClipFusedAdamW(torch.optim.AdamW):
    """Fused ``AdamW`` exposing ``defer_grad_scale`` so EP clipping folds into ``_fused_adamw_``'s in-register
    ``grad_scale`` pass on plain-tensor expert groups instead of running a full-HBM ``_foreach_mul_`` sweep."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._deferred_clip_coef: torch.Tensor | None = None
        self._zero_found_inf: dict[torch.device, torch.Tensor] = {}

    def defer_grad_scale(self, scale: torch.Tensor) -> None:
        self._deferred_clip_coef = scale

    @torch.no_grad()
    def step(self, closure=None):
        coef = self._deferred_clip_coef
        self._deferred_clip_coef = None
        if coef is None:
            return super().step(closure)
        all_groups = self.param_groups
        dt_groups = [g for g in all_groups if g["params"] and isinstance(g["params"][0], DTensor)]
        plain_groups = [g for g in all_groups if not (g["params"] and isinstance(g["params"][0], DTensor))]
        loss = None
        try:
            if dt_groups:
                dt_grads = [p.grad.to_local() for g in dt_groups for p in g["params"] if p.grad is not None]
                if dt_grads:
                    torch._foreach_mul_(dt_grads, coef)
                self.param_groups = dt_groups
                loss = super().step(closure)
                closure = None
            if plain_groups:
                dev = coef.device
                fi = self._zero_found_inf.get(dev)
                if fi is None:
                    fi = self._zero_found_inf[dev] = torch.zeros((), device=dev, dtype=torch.float32)
                self.grad_scale = coef.to(dtype=torch.float32).clamp(min=1e-30).reciprocal().reshape(())
                self.found_inf = fi
                self.param_groups = plain_groups
                loss = super().step(closure)
            return loss
        finally:
            self.grad_scale = None
            self.found_inf = None
            self.param_groups = all_groups


def build_tensor_type_grouped_optimizer(
    model: torch.nn.Module,
    args: Any,
    decay_parameters: Sequence[str],
    get_optimizer_cls_and_kwargs: Callable[[Any, torch.nn.Module], tuple[type, dict]],
):
    """The args' optimizer over groups split by (weight decay, dtype, tensor type). FSDP2 params are DTensors and
    FSDP-ignored EP params plain tensors, which one foreach/fused update cannot mix. foreach stays off, since torch
    refuses it beside fused."""
    decay_names = set(decay_parameters)
    groups: dict[tuple, list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = args.weight_decay if n in decay_names else 0.0
        groups.setdefault((wd, p.dtype, isinstance(p, DTensor)), []).append(p)

    optimizer_cls, optimizer_kwargs = get_optimizer_cls_and_kwargs(args, model)
    optimizer_kwargs.pop("foreach", None)
    fused = bool(optimizer_kwargs.pop("fused", False))
    grouped = [
        {"params": params, "weight_decay": wd, "foreach": False, "fused": fused}
        for (wd, _dtype, _is_dt), params in groups.items()
    ]
    # Factory-style optimizers (GaLore/LOMO/layerwise) couple kwargs to the model; forwarding would bind params twice.
    coupled = {"params", "model", "optimizer_dict"} & set(optimizer_kwargs)
    if coupled:
        raise ValueError(
            f"optim={getattr(args, 'optim', None)!r} builds with model-coupled kwargs "
            f"{sorted(coupled)}, which the tensor-type-grouped split cannot forward — pick a "
            f"plain optimizer for fp32_non_ep_params."
        )
    target_cls = _DeferredClipFusedAdamW if (optimizer_cls is torch.optim.AdamW and fused) else optimizer_cls
    optimizer = target_cls(grouped, **optimizer_kwargs)

    if is_global_main_process():
        for (wd, dtype, is_dt), params in groups.items():
            count = sum(p.numel() for p in params)
            logger.info(
                f"  Optimizer group: {dtype} {'DTensor' if is_dt else 'Tensor'}, wd={wd}, {count / 1e6:.1f}M params, "
                f"{'fused' if fused else 'single-tensor'}"
            )
    return optimizer
