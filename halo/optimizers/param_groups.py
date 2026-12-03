"""Parameter grouping: the weight-decay split every toolkit optimizer builds from, and the tensor-type
split a stock optimizer needs under FSDP2 + EP."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.nn import Parameter

from halo.kernels.sm90_ptx_norms_and_loss import get_core_ptx_ext, ptx_adamw_fused_multi_step
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class SM90FusedAdamW(torch.optim.AdamW):
    """Drop-in ``adamw_torch_fused`` subclass running persistent 128-bit streaming sm_90a PTX for FP32 & BF16."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._param_steps: dict[int, int] = {}
        self._grad_scale: torch.Tensor | None = None

    def defer_grad_scale(self, scale: torch.Tensor) -> None:
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    def _sync_state_steps(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and id(p) in self._param_steps:
                    st["step"] = torch.tensor(float(self._param_steps[id(p)]), dtype=torch.float32, device=p.device)

    def state_dict(self):
        self._sync_state_steps()
        return super().state_dict()

    def load_state_dict(self, state_dict):
        self._param_steps.clear()
        return super().load_state_dict(state_dict)

    def _ptx_eligible(self) -> bool:
        if get_core_ptx_ext() is None:
            return False
        for g in self.param_groups:
            if g.get("amsgrad") or g.get("maximize") or g.get("capturable") or g.get("differentiable"):
                return False
            for p in g["params"]:
                if p.grad is None:
                    continue
                pl, gl, st = to_local(p).detach(), to_local(p.grad), self.state.get(p)
                if not (
                    pl.is_cuda
                    and pl.is_contiguous()
                    and gl.is_contiguous()
                    and pl.dtype == gl.dtype
                    and pl.dtype in (torch.float32, torch.bfloat16)
                ):
                    return False
                if st and not (
                    to_local(st["exp_avg"]).is_contiguous()
                    and to_local(st["exp_avg_sq"]).is_contiguous()
                    and to_local(st["exp_avg"]).dtype == pl.dtype
                ):
                    return False
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        gsc, self._grad_scale = self._grad_scale, None
        if not self._ptx_eligible():
            self._sync_state_steps()
            if gsc is not None:
                for g in self.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            to_local(p.grad).mul_(gsc.to(device=p.device, dtype=p.grad.dtype))
            res = super().step()
            self._param_steps.clear()
            return loss if loss is not None else res
        buckets: dict[tuple, list[tuple]] = defaultdict(list)
        updated: list[tuple[Parameter, int]] = []
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, wd, eps = float(group["lr"]), float(group["weight_decay"]), float(group["eps"])
            om1, om2, wdf = 1.0 - b1, 1.0 - b2, 1.0 - lr * wd
            for p in group["params"]:
                if p.grad is None:
                    continue
                pl, gl, st = to_local(p).detach(), to_local(p.grad), self.state.get(p)
                if not st:
                    st = self.state[p]
                    st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    cur_step = 1
                else:
                    cur_step = (self._param_steps[id(p)] if id(p) in self._param_steps else int(st["step"].item())) + 1
                ss = lr / (1.0 - b1**cur_step)
                bc2 = math.sqrt(1.0 - b2**cur_step)
                if pl.numel() > 0:
                    buckets[(pl.device, pl.dtype)].append(
                        (
                            pl,
                            gl,
                            to_local(st["exp_avg"]),
                            to_local(st["exp_avg_sq"]),
                            (b1, b2, ss, bc2, eps, wdf, om1, om2),
                        )
                    )
                updated.append((p, cur_step))
        for entries in buckets.values():
            ptx_adamw_fused_multi_step(entries, gsc)
        for p, cur_step in updated:
            self._param_steps[id(p)] = cur_step
            torch.autograd.graph.increment_version(p)
        return loss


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
    if optimizer_cls is torch.optim.AdamW and fused and get_core_ptx_ext() is not None:
        optimizer_cls = SM90FusedAdamW
    optimizer = optimizer_cls(grouped, **optimizer_kwargs)

    if is_global_main_process():
        for (wd, dtype, is_dt), params in groups.items():
            count = sum(p.numel() for p in params)
            logger.info(
                f"  Optimizer group: {dtype} {'DTensor' if is_dt else 'Tensor'}, wd={wd}, {count / 1e6:.1f}M params, "
                f"{'fused' if fused else 'single-tensor'}"
            )
    return optimizer
