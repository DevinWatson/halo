"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.inkling2_sm90_ptx_flash import (
    _cast_cached,
    _is_hopper_cuda,
    _replay_pop,
    _replay_put,
    _replay_scope,
    get_inkling2_sm90_ext,
    ink2_frozen_moe_replay_ptx,
    ink2_packed_softcap_swiglu_ptx,
    ink2_router_topk128_ptx,
    inkling2_moe_kernels,
    register_recompute_scope_getter,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

register_recompute_scope_getter(active_recompute_scope)

_SOFTCAP_PROBE = (-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0)


def _extract_softcap_value(obj: object) -> float | None:
    if obj is None or isinstance(obj, (int, float)):
        return float(obj) if obj is not None else None
    for attr in ("softcap", "cap", "limit", "value", "scale"):
        if isinstance((val := getattr(obj, attr, None)), (int, float)):
            return float(val)
    if callable(obj):
        try:
            with torch.no_grad():
                probed = float(obj(torch.tensor([1.0e4], dtype=torch.float32)).item())
            return probed if 0.0 < probed < 9.9e3 else None
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


def _verify_softcap_swiglu(act_fn: Callable, gc: float, uc: float) -> bool:
    try:
        g = torch.tensor(_SOFTCAP_PROBE, dtype=torch.float32)
        u = g.flip(0)
        with torch.no_grad():
            actual = act_fn(g, u)
            g_c = (gc * torch.tanh(g / gc)) if gc > 0 else g
            u_c = (uc * torch.tanh(u / uc)) if uc > 0 else u
            exp = g_c * torch.sigmoid(g) * u_c
        return (
            isinstance(actual, torch.Tensor)
            and actual.shape == exp.shape
            and torch.allclose(actual.float(), exp, rtol=1e-4, atol=1e-5)
        )
    except (TypeError, ValueError, RuntimeError):
        return False


@dataclass(frozen=True)
class Inkling2SoftcapSwiGLUCombine(GluCombine):
    """Hopper sm_90a raw PTX packed dual-softcap SwiGLU combine."""

    activation: int = -1
    gate_cap: float = 0.0
    up_cap: float = 0.0
    eager_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    @property
    def name(self) -> str:
        return "inkling2_softcap_swiglu_ptx"

    def _eager_fallback(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.eager_fn is not None:
            return self.eager_fn(gate, up)
        g, u = gate.float(), up.float()
        gc = (self.gate_cap * torch.tanh(g / self.gate_cap)) if self.gate_cap > 0 else g
        uc = (self.up_cap * torch.tanh(u / self.up_cap)) if self.up_cap > 0 else u
        return (gc * torch.sigmoid(g) * uc).to(gate.dtype)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        ok = gate_up.is_cuda and gate_up.dtype == torch.bfloat16 and ((gate_up.shape[-1] // 2) % 8) == 0
        if ok and fused_glu_enabled() and _is_hopper_cuda(gate_up.device) and get_inkling2_sm90_ext() is not None:
            return ink2_packed_softcap_swiglu_ptx(gate_up, self.gate_cap, self.up_cap)
        return self._eager_fallback(*gate_up.chunk(2, dim=-1))

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ok = gate.is_cuda and gate.dtype == torch.bfloat16 == up.dtype and (gate.shape[-1] % 8) == 0
        if ok and fused_glu_enabled() and _is_hopper_cuda(gate.device) and get_inkling2_sm90_ext() is not None:
            return ink2_packed_softcap_swiglu_ptx(torch.cat([gate, up], dim=-1), self.gate_cap, self.up_cap)
        return self._eager_fallback(gate, up)


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _can_frozen_moe_replay(self, flat: torch.Tensor) -> bool:
        target_ok = (
            self._native_balancing_target() is not None
            or not self._native_balancing_attr
            or self._native_slot_absence_is_legal()
        )
        return (
            self.ep_size == 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_lora_attrs
            and getattr(self, self._shared_expert_attr, None) is None
            and (self.n_group, self.num_experts, self.top_k) == (1, 128, 8)
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and not self._capture_routing
            and target_ok
            and isinstance(self._fused_glu_mul, Inkling2SoftcapSwiGLUCombine)
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and flat.shape[0] > 0
            and self.gate_up_proj.dtype == torch.bfloat16
            and self.down_proj.dtype == torch.bfloat16
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
            and not self.gate.weight.requires_grad
            and self._transient_balancing_bias(flat) is None
            and _is_hopper_cuda(flat.device)
            and get_inkling2_sm90_ext() is not None
        )

    def _run_frozen_moe_pass1(self, flat: torch.Tensor, record_load: bool = True) -> tuple[torch.Tensor, tuple]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        wf = _cast_cached(self, "gw", self.gate.weight, torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            router_logits = F.linear(self._router_input(flat).float(), wf)
        target = self._native_balancing_target()
        bias = getattr(*target) if target is not None else None
        hb = bias is not None
        bf = _cast_cached(self, "rb", bias, torch.float32) if hb else router_logits.new_empty(0)
        topk_idx, sc, topk_weights = ext.inkling2_router_topk128_fwd_cuda(
            router_logits, bf, hb, float(self.routed_scaling_factor), float(self._TOPK_WEIGHT_NORM_EPS)
        )
        if record_load:
            self._record_expert_load(topk_idx)
        stok, sw, _sexp, offs, im, dest, _ok = ext.inkling2_route_sort_fwd_cuda(topk_idx, topk_weights, 128)
        sorted_tokens = ext.inkling2_moe_gather_permute_cuda(flat.contiguous(), stok)
        gate_up = F.grouped_mm(sorted_tokens, self.gate_up_proj, offs=offs)
        comb = self._fused_glu_mul
        assert isinstance(comb, Inkling2SoftcapSwiGLUCombine)
        act = ext.inkling2_softcap_swiglu_fwd_cuda(gate_up, float(comb.gate_cap), float(comb.up_cap))
        expert_out = F.grouped_mm(act, self.down_proj, offs=offs)
        sw_bf = sw.to(flat.dtype).contiguous()
        out = ext.inkling2_moe_gather_reduce_cuda(expert_out, sw_bf, im, 8, True)
        return out, (out, gate_up, expert_out, sw_bf, stok, im, dest, offs, topk_idx, sc, topk_weights)

    def _replay_frozen_moe(self, flat: torch.Tensor, cached: tuple) -> torch.Tensor:
        wf = _cast_cached(self, "gw", self.gate.weight, torch.float32)
        comb = self._fused_glu_mul
        assert isinstance(comb, Inkling2SoftcapSwiGLUCombine)
        return ink2_frozen_moe_replay_ptx(
            flat,
            wf,
            self.gate_up_proj,
            self.down_proj,
            comb.gate_cap,
            comb.up_cap,
            self.routed_scaling_factor,
            self._TOPK_WEIGHT_NORM_EPS,
            cached,
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat = hidden_states.view(-1, orig_shape[-1])
        if self._can_frozen_moe_replay(flat):
            sc = _replay_scope()
            if sc is not None:
                slot = sc.slot(self, "ink2_moe")
                if sc.is_recompute:
                    if (cached := _replay_pop(slot, True)) is not None and cached[0].shape == flat.shape:
                        return self._replay_frozen_moe(flat, cached).view(orig_shape)
                elif not torch.is_grad_enabled():
                    out, payload = self._run_frozen_moe_pass1(flat)
                    need = sum(t.nbytes for t in payload)
                    _replay_put(slot, payload, flat.device, flat.shape[0], need, tier=1)
                    return out.view(orig_shape)
            elif torch.is_grad_enabled():
                with torch.no_grad():
                    _out, payload = self._run_frozen_moe_pass1(flat, record_load=False)
                self._record_expert_load(payload[8])
                return self._replay_frozen_moe(flat, payload).view(orig_shape)
        with inkling2_moe_kernels():
            return super().forward(hidden_states, **kwargs)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; cuBLAS SGEMM runs ~54 us on Hopper."""
        w = self.gate.weight
        wf = w.float() if w.requires_grad else _cast_cached(self, "gw", w, torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), wf)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-warp register PTX top-8 sigmoid routing for E=128 (0 spills, 0 atomics), falling back to base."""
        ok = (
            (self.n_group, self.num_experts, self.top_k) == (1, 128, 8)
            and self.norm_topk_prob
            and self._forced_topk_indices is None
        )
        if (
            ok
            and router_logits.is_cuda
            and router_logits.shape[-1] == 128
            and self._transient_balancing_bias(router_logits) is None
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                bias = getattr(*target) if target is not None else None
                res = ink2_router_topk128_ptx(
                    router_logits, bias, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
                )
                if res is not None:
                    return res
        return super().route_tokens_to_experts(router_logits)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """Latch Hopper sm_90a PTX packed dual-softcap SwiGLU once verified against ``experts.act_fn``."""
        self.act_fn = experts.act_fn
        cfg = getattr(original_layer, "config", None)
        gc = _extract_softcap_value(getattr(experts.act_fn, "gate_softcap", None)) or _extract_softcap_value(
            getattr(cfg, "mlp_gate_softcap", None)
        )
        uc = _extract_softcap_value(getattr(experts.act_fn, "up_softcap", None)) or _extract_softcap_value(
            getattr(cfg, "mlp_up_softcap", None)
        )
        gcap_f, ucap_f = float(gc) if (gc and gc > 0) else 0.0, float(uc) if (uc and uc > 0) else 0.0
        if _verify_softcap_swiglu(experts.act_fn, gcap_f, ucap_f):
            self._fused_glu_mul = Inkling2SoftcapSwiGLUCombine(
                gate_cap=gcap_f, up_cap=ucap_f, eager_fn=experts.act_fn.forward
            )
        else:
            self._fused_glu_mul = experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
