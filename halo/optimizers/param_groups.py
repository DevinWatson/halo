"""Parameter grouping: the weight-decay split every toolkit optimizer builds from, and the tensor-type
split a stock optimizer needs under FSDP2 + EP."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.nn import Parameter

from halo.kernels.sm90_ptx_norms_and_loss import get_core_ptx_ext, sm90_persistent_adamw_bf16_sr_step
from halo.runtime.dtensor import to_local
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
    optimizer = optimizer_cls(grouped, **optimizer_kwargs)

    if is_global_main_process():
        for (wd, dtype, is_dt), params in groups.items():
            count = sum(p.numel() for p in params)
            logger.info(
                f"  Optimizer group: {dtype} {'DTensor' if is_dt else 'Tensor'}, wd={wd}, {count / 1e6:.1f}M params, "
                f"{'fused' if fused else 'single-tensor'}"
            )
    return optimizer


class SM90DeferredFusedAdamW(torch.optim.AdamW):
    """Hopper SM90A single-launch persistent PTX FP32 AdamW with deferred grad-clip scaling (zero foreach launch storm)."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._grad_scale: torch.Tensor | None = None

    def defer_grad_scale(self, scale: torch.Tensor) -> None:
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        grad_scale, self._grad_scale = self._grad_scale, None
        ext = get_core_ptx_ext()
        if ext is None or any(g.get("amsgrad") or g.get("maximize") or g.get("capturable") for g in self.param_groups):
            if grad_scale is not None:
                for g in self.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            to_local(p.grad).mul_(grad_scale.to(device=to_local(p.grad).device, dtype=p.grad.dtype))
            return super().step()
        batches: dict[
            tuple[torch.device, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]
        ] = {}
        stepped_params: list[torch.Tensor] = []
        fallback_groups: list[dict] = []
        for gi, group in enumerate(self.param_groups):
            fb_params = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                pl, gl = to_local(p).detach(), to_local(p.grad)
                if (
                    pl.is_cuda
                    and pl.dtype == torch.float32
                    and gl.dtype in (torch.float32, torch.bfloat16)
                    and pl.is_contiguous()
                    and pl.numel() > 0
                ):
                    st = self.state[p]
                    if not st:
                        st["step"] = torch.zeros((), dtype=torch.float32)
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    eal, easql = to_local(st["exp_avg"]), to_local(st["exp_avg_sq"])
                    if (
                        eal.dtype == torch.float32
                        and easql.dtype == torch.float32
                        and eal.is_contiguous()
                        and easql.is_contiguous()
                    ):
                        if st["step"].is_cuda:
                            st["step"] = st["step"].cpu()
                        st["step"] = st["step"] + 1
                        sv = int(st["step"].item())
                        gl = gl if gl.is_contiguous() else gl.contiguous()
                        stepped_params.append(p)
                        batches.setdefault((pl.device, sv), []).append((pl, gl, eal, easql, gi))
                        continue
                fb_params.append(p)
            if fb_params:
                fb_g = dict(group)
                fb_g["params"] = fb_params
                fallback_groups.append(fb_g)
        for (_dev, sv), rows in batches.items():
            uniq_g = sorted({r[4] for r in rows})
            for gs_i in range(0, len(uniq_g), 8):
                cg = uniq_g[gs_i : gs_i + 8]
                gmap = {orig: i for i, orig in enumerate(cg)}
                sel = [r for r in rows if r[4] in gmap]
                hp: list[float] = []
                for orig in cg:
                    grp = self.param_groups[orig]
                    b1, b2 = grp["betas"]
                    lr = float(grp["lr"])
                    ss = lr / (1.0 - b1**sv)
                    bc2s = math.sqrt(1.0 - b2**sv)
                    hp.extend(
                        (
                            b1,
                            1.0 - b1,
                            b2,
                            1.0 - b2,
                            ss,
                            bc2s,
                            float(grp["eps"]),
                            1.0 - lr * float(grp["weight_decay"]),
                        )
                    )
                ps, gs, eas, easqs, gis = zip(*((r[0], r[1], r[2], r[3], gmap[r[4]]) for r in sel), strict=True)
                sm90_persistent_adamw_bf16_sr_step(ps, gs, eas, easqs, [0] * len(ps), gis, hp, len(cg), sv, grad_scale)
        if stepped_params:
            torch.autograd.graph.increment_version(stepped_params)
        if fallback_groups:
            if grad_scale is not None:
                for g in fallback_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            to_local(p.grad).mul_(grad_scale.to(device=to_local(p.grad).device, dtype=p.grad.dtype))
            saved_groups = self.param_groups
            try:
                self.param_groups = fallback_groups
                super().step()
            finally:
                self.param_groups = saved_groups
        return loss
