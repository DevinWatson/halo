"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import halo.kernels.inkling2_sm90_ptx_flash as _ink2_ptx
from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

_ink2_ptx.register_recompute_scope_getter(active_recompute_scope)

_SOFTCAP_PROBE = (-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0)


def _extract_softcap_value(obj: object) -> float | None:
    if obj is None or isinstance(obj, (int, float)):
        return float(obj) if obj is not None else None
    for attr in ("softcap", "cap", "limit", "value", "scale"):
        if isinstance((val := getattr(obj, attr, None)), (int, float)):
            return float(val)
    if callable(obj):
        with torch.no_grad():
            probed = float(obj(torch.tensor([1.0e4], dtype=torch.float32)).item())
        return probed if 0.0 < probed < 9.9e3 else None
    return None


def _softcap_swiglu_eager(gate: torch.Tensor, up: torch.Tensor, gc: float, uc: float) -> torch.Tensor:
    g, u = gate.float(), up.float()
    g_c = gc * torch.tanh(g / gc) if gc > 0 else g
    u_c = uc * torch.tanh(u / uc) if uc > 0 else u
    return (g_c * torch.sigmoid(g) * u_c).to(gate.dtype)


def _verify_softcap_swiglu(act_fn: Callable, gc: float, uc: float) -> bool:
    g = torch.tensor(_SOFTCAP_PROBE, dtype=torch.float32)
    u = g.flip(0)
    with torch.no_grad():
        actual, exp = act_fn(g, u), _softcap_swiglu_eager(g, u, gc, uc)
    return (
        isinstance(actual, torch.Tensor)
        and actual.shape == exp.shape
        and torch.allclose(actual.float(), exp, rtol=1e-4, atol=1e-5)
    )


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
        return _softcap_swiglu_eager(gate, up, self.gate_cap, self.up_cap)

    def _ptx_ready(self, t: torch.Tensor, half_dim: int) -> bool:
        return (
            t.is_cuda
            and t.dtype == torch.bfloat16
            and (half_dim % 8) == 0
            and fused_glu_enabled()
            and _ink2_ptx.is_hopper_cuda(t.device)
            and _ink2_ptx.get_inkling2_sm90_ext() is not None
        )

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if self._ptx_ready(gate_up, gate_up.shape[-1] // 2):
            return _ink2_ptx.ink2_packed_softcap_swiglu_ptx(gate_up, self.gate_cap, self.up_cap)
        return self._eager_fallback(*gate_up.chunk(2, dim=-1))

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.dtype == up.dtype and self._ptx_ready(gate, gate.shape[-1]):
            return _ink2_ptx.ink2_packed_softcap_swiglu_ptx(torch.cat([gate, up], dim=-1), self.gate_cap, self.up_cap)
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

    def _can_ptx_router(self, x: torch.Tensor) -> bool:
        return (
            (self.n_group, self.num_experts, self.top_k) == (1, 128, 8)
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and x.is_cuda
            and self._transient_balancing_bias(x) is None
            and (
                self._native_balancing_target() is not None
                or not self._native_balancing_attr
                or self._native_slot_absence_is_legal()
            )
        )

    def _can_frozen_moe_replay(self, flat: torch.Tensor) -> bool:
        return (
            self.ep_size == 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_lora_attrs
            and getattr(self, self._shared_expert_attr, None) is None
            and not self._capture_routing
            and isinstance(self._fused_glu_mul, Inkling2SoftcapSwiGLUCombine)
            and flat.dtype == torch.bfloat16
            and flat.shape[0] > 0
            and self.gate_up_proj.dtype == torch.bfloat16 == self.down_proj.dtype
            and not (self.gate_up_proj.requires_grad or self.down_proj.requires_grad or self.gate.weight.requires_grad)
            and self._can_ptx_router(flat)
            and _ink2_ptx.is_hopper_cuda(flat.device)
            and _ink2_ptx.get_inkling2_sm90_ext() is not None
        )

    def _run_frozen_moe_pass1(self, flat: torch.Tensor, record_load: bool = True) -> tuple[torch.Tensor, tuple]:
        ext = _ink2_ptx.get_inkling2_sm90_ext()
        assert ext is not None
        router_logits = self._router_logits(flat)
        target = self._native_balancing_target()
        bias = getattr(*target) if target is not None else None
        bf = _ink2_ptx.cast_cached(self, "rb", bias, torch.float32) if bias is not None else router_logits.new_empty(0)
        topk_idx, sc, topk_weights = ext.inkling2_router_topk128_fwd_cuda(
            router_logits, bf, bias is not None, float(self.routed_scaling_factor), float(self._TOPK_WEIGHT_NORM_EPS)
        )
        if record_load:
            self._record_expert_load(topk_idx)
        stok, sw, _sexp, offs, im, dest, _ok = ext.inkling2_route_sort_fwd_cuda(topk_idx, topk_weights, 128)
        gate_up = F.grouped_mm(
            ext.inkling2_moe_gather_permute_cuda(flat.contiguous(), stok), self.gate_up_proj, offs=offs
        )
        comb = self._fused_glu_mul
        assert isinstance(comb, Inkling2SoftcapSwiGLUCombine)
        act = ext.inkling2_softcap_swiglu_fwd_cuda(gate_up, float(comb.gate_cap), float(comb.up_cap))
        expert_out = F.grouped_mm(act, self.down_proj, offs=offs)
        sw_bf = sw.to(flat.dtype).contiguous()
        out = ext.inkling2_moe_gather_reduce_cuda(expert_out, sw_bf, im, 8, True)
        return out, (out, gate_up, expert_out, sw_bf, stok, im, dest, offs, topk_idx, sc, topk_weights)

    def _replay_frozen_moe(self, flat: torch.Tensor, cached: tuple) -> torch.Tensor:
        comb = self._fused_glu_mul
        assert isinstance(comb, Inkling2SoftcapSwiGLUCombine)
        return _ink2_ptx.ink2_frozen_moe_replay_ptx(
            flat,
            _ink2_ptx.cast_cached(self, "gw", self.gate.weight, torch.float32),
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
            sc = _ink2_ptx.replay_scope()
            if sc is not None:
                slot = sc.slot(self, "ink2_moe")
                if sc.is_recompute:
                    if (cached := _ink2_ptx.replay_pop(slot, True)) is not None and cached[0].shape == flat.shape:
                        return self._replay_frozen_moe(flat, cached).view(orig_shape)
                elif not torch.is_grad_enabled():
                    out, payload = self._run_frozen_moe_pass1(flat)
                    _ink2_ptx.replay_put(
                        slot, payload, flat.device, flat.shape[0], sum(t.nbytes for t in payload), tier=1
                    )
                    return out.view(orig_shape)
            elif torch.is_grad_enabled() and active_recompute_scope() is None:
                with torch.no_grad():
                    out, payload = self._run_frozen_moe_pass1(flat, record_load=False)
                self._record_expert_load(payload[8])
                if flat.requires_grad:
                    return self._replay_frozen_moe(flat, payload).view(orig_shape)
                return out.view(orig_shape)
        with _ink2_ptx.inkling2_moe_kernels():
            return super().forward(hidden_states, **kwargs)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; cuBLAS SGEMM runs ~54 us on Hopper."""
        w = self.gate.weight
        wf = w.float() if w.requires_grad else _ink2_ptx.cast_cached(self, "gw", w, torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), wf)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-warp register PTX top-8 sigmoid routing for E=128 (0 spills, 0 atomics), falling back to base."""
        if router_logits.shape[-1] == 128 and self._can_ptx_router(router_logits):
            target = self._native_balancing_target()
            bias = getattr(*target) if target is not None else None
            res = _ink2_ptx.ink2_router_topk128_ptx(
                router_logits, bias, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
            )
            if res is not None:
                return res
        return super().route_tokens_to_experts(router_logits)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """Latch Hopper sm_90a PTX packed dual-softcap SwiGLU once verified against ``experts.act_fn``."""
        self.act_fn = experts.act_fn
        cfg = getattr(original_layer, "config", None)
        gc, uc = (
            float(v)
            if (
                v := _extract_softcap_value(getattr(experts.act_fn, a, None))
                or _extract_softcap_value(getattr(cfg, c, None))
            )
            and v > 0
            else 0.0
            for a, c in (("gate_softcap", "mlp_gate_softcap"), ("up_softcap", "mlp_up_softcap"))
        )
        self._fused_glu_mul = (
            Inkling2SoftcapSwiGLUCombine(gate_cap=gc, up_cap=uc, eager_fn=experts.act_fn.forward)
            if _verify_softcap_swiglu(experts.act_fn, gc, uc)
            else experts.act_fn.forward
        )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
