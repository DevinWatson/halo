"""Parameter grouping: the weight-decay split every toolkit optimizer builds from, and the tensor-type
split a stock optimizer needs under FSDP2 + EP."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.nn import Parameter

from halo.kernels.sm90_mistral4_ptx import get_mistral4_ptx_ext, ptx_fused_adamw_step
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
    """Fused ``AdamW`` exposing ``defer_grad_scale`` with LDG128/STG128 Hopper PTX FP32 step and in-register clip."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._deferred_clip_coef: torch.Tensor | None = None
        self._deferred_expert_div: tuple[set[int], float] | None = None
        self._param_steps: dict[int, int] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._deferred_clip_coef = None
        self._deferred_expert_div = None
        super().zero_grad(set_to_none=set_to_none)

    def defer_grad_scale(self, scale: torch.Tensor) -> None:
        self._deferred_clip_coef = scale

    def defer_expert_grad_divisor(self, expert_ids: set[int], divisor: float) -> None:
        self._deferred_expert_div = (expert_ids, float(divisor))

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self._param_steps.clear()

    def _try_ptx_group(self, g: dict[str, Any], coef: torch.Tensor | None) -> bool:
        if (
            any(g.get(k) for k in ("amsgrad", "maximize", "capturable", "differentiable"))
            or isinstance(g["lr"], torch.Tensor)
            or get_mistral4_ptx_ext() is None
        ):
            return False
        ps, gs, ms, vs, steps_t, pids = [], [], [], [], [], []
        dev, step_val, grp_dt = None, None, None
        for p in g["params"]:
            gr = p.grad
            if gr is None:
                continue
            is_dt = isinstance(p, DTensor)
            if is_dt != isinstance(gr, DTensor) or (is_dt and p._spec != gr._spec):
                return False
            pl, gl = (p.to_local(), gr.to_local()) if is_dt else (p, gr)
            if (
                pl.dtype not in (torch.float32, torch.bfloat16)
                or gl.dtype != pl.dtype
                or not (pl.is_cuda and gl.is_cuda and pl.is_contiguous() and gl.is_contiguous())
            ):
                return False
            dev = dev or pl.device
            grp_dt = grp_dt or pl.dtype
            if pl.device != dev or pl.dtype != grp_dt:
                return False
            st = self.state[p]
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=dev)
                st["exp_avg"], st["exp_avg_sq"] = torch.zeros_like(p), torch.zeros_like(p)
                self._param_steps[id(p)] = 0
            elif id(p) not in self._param_steps:
                self._param_steps[id(p)] = int(st["step"].item())
            m, v = st["exp_avg"], st["exp_avg_sq"]
            if is_dt and (
                not isinstance(m, DTensor) or not isinstance(v, DTensor) or m._spec != p._spec or v._spec != p._spec
            ):
                return False
            ml, vl = (m.to_local(), v.to_local()) if is_dt else (m, v)
            s_cur = self._param_steps[id(p)]
            if not (ml.is_contiguous() and vl.is_contiguous() and ml.dtype == grp_dt and vl.dtype == grp_dt) or (
                step_val is not None and s_cur != step_val
            ):
                return False
            step_val = s_cur
            ps.append(pl)
            gs.append(gl)
            ms.append(ml)
            vs.append(vl)
            steps_t.append(st["step"])
            pids.append(id(p))
        if not ps:
            return True
        next_step = (step_val or 0) + 1
        for pid in pids:
            self._param_steps[pid] = next_step
        torch._foreach_add_(steps_t, 1.0)
        b1, b2 = g["betas"]
        return ptx_fused_adamw_step(
            ps,
            gs,
            ms,
            vs,
            coef,
            lr=float(g["lr"]),
            beta1=float(b1),
            beta2=float(b2),
            eps=float(g["eps"]),
            weight_decay=float(g["weight_decay"]),
            step=next_step,
        )

    @torch.no_grad()
    def step(self, closure=None):
        coef, self._deferred_clip_coef = self._deferred_clip_coef, None
        exp_div, self._deferred_expert_div = self._deferred_expert_div, None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        all_groups, dt_groups, plain_fb = self.param_groups, [], []
        work_items: list[tuple[dict[str, Any], torch.Tensor | None, float | None]] = []
        for g in all_groups:
            if not g["params"]:
                continue
            if exp_div is not None:
                eids, dval = exp_div
                exp_ps = [p for p in g["params"] if id(p) in eids]
                if exp_ps:
                    inv_d = 1.0 / dval
                    e_coef = (
                        coef * inv_d
                        if coef is not None
                        else torch.tensor(inv_d, device=exp_ps[0].device, dtype=torch.float32)
                    )
                    if len(exp_ps) == len(g["params"]):
                        work_items.append((g, e_coef, dval))
                    else:
                        work_items.append(({**g, "params": exp_ps}, e_coef, dval))
                        work_items.append(({**g, "params": [p for p in g["params"] if id(p) not in eids]}, coef, None))
                    continue
            work_items.append((g, coef, None))
        for g, g_coef, deferred_div in work_items:
            if not self._try_ptx_group(g, g_coef):
                if deferred_div is not None:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad.div_(deferred_div)
                (dt_groups if isinstance(g["params"][0], DTensor) else plain_fb).append(g)
        if not dt_groups and not plain_fb:
            return loss
        try:
            if dt_groups:
                if coef is not None:
                    dt_grads = [p.grad.to_local() for g in dt_groups for p in g["params"] if p.grad is not None]
                    if dt_grads:
                        torch._foreach_mul_(dt_grads, coef)
                self.param_groups = dt_groups
                super().step(None)
            if plain_fb:
                if coef is not None:
                    fb_grads = [p.grad for g in plain_fb for p in g["params"] if p.grad is not None]
                    if fb_grads:
                        torch._foreach_mul_(fb_grads, coef)
                self.param_groups = plain_fb
                super().step(None)
            for g in (*dt_groups, *plain_fb):
                for p in g["params"]:
                    self._param_steps.pop(id(p), None)
            return loss
        finally:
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
