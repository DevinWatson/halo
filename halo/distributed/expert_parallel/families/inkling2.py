"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.expert_lora import ExpertLoraTarget
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, build_frozen_banks, frozen_bank_grouped_mm
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# This layer's buffers per frozen projection: packed data, block scales, NVFP4's per-expert global scale.
_FROZEN_PARTS = ("_frozen_data", "_frozen_scales", "_frozen_global")

_SOFTCAP_PROBE = (-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0)


def _extract_softcap_value(obj: object) -> float | None:
    """Resolve a numeric softcap threshold from a scalar or a ``Softcap`` nn.Module."""
    if obj is None:
        return None
    if isinstance(obj, (int, float)):
        return float(obj)
    for attr in ("softcap", "cap", "limit", "value", "scale"):
        val = getattr(obj, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    if callable(obj):
        try:
            with torch.no_grad():
                probed = float(obj(torch.tensor([1.0e4], dtype=torch.float32)).item())
            if 0.0 < probed < 9.9e3:
                return probed
            if probed >= 9.9e3:
                return None
        except Exception:
            return None
    return None


def _verify_softcap_swiglu(act_fn: Callable, gate_cap: float, up_cap: float) -> bool:
    """Verify ``act_fn(g, u) == softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap)`` on a CPU probe."""
    try:
        g = torch.tensor(_SOFTCAP_PROBE, dtype=torch.float32, device="cpu")
        u = torch.tensor(tuple(reversed(_SOFTCAP_PROBE)), dtype=torch.float32, device="cpu")
        with torch.no_grad():
            actual = act_fn(g, u)
            gc = (gate_cap * torch.tanh(g / gate_cap)) if gate_cap > 0.0 else g
            uc = (up_cap * torch.tanh(u / up_cap)) if up_cap > 0.0 else u
            expected = gc * torch.sigmoid(g) * uc
        return (
            isinstance(actual, torch.Tensor)
            and actual.shape == expected.shape
            and torch.allclose(actual.float(), expected, rtol=1e-4, atol=1e-5)
        )
    except Exception:
        return False


@dataclass(frozen=True)
class Inkling2SoftcapSwiGLUCombine(GluCombine):
    """Hopper sm_90a raw PTX packed dual-softcap SwiGLU combine (``softcap(g) * sigmoid(g) * softcap(u)``)."""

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
        work = torch.float64 if gate.dtype == torch.float64 else torch.float32
        g, u = gate.to(work), up.to(work)
        gc = (self.gate_cap * torch.tanh(g / self.gate_cap)) if self.gate_cap > 0.0 else g
        uc = (self.up_cap * torch.tanh(u / self.up_cap)) if self.up_cap > 0.0 else u
        return (gc * torch.sigmoid(g) * uc).to(gate.dtype)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if (
            gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and ((gate_up.shape[-1] // 2) % 8) == 0
            and fused_glu_enabled()
        ):
            from halo.kernels.inkling2_sm90_ptx_flash import (
                _is_hopper_cuda,
                get_inkling2_sm90_ext,
                ink2_packed_softcap_swiglu_ptx,
            )

            if _is_hopper_cuda(gate_up.device) and get_inkling2_sm90_ext() is not None:
                return ink2_packed_softcap_swiglu_ptx(gate_up, self.gate_cap, self.up_cap)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._eager_fallback(gate, up)

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if (
            gate.is_cuda
            and gate.dtype == torch.bfloat16
            and up.dtype == torch.bfloat16
            and (gate.shape[-1] % 8) == 0
            and fused_glu_enabled()
        ):
            from halo.kernels.inkling2_sm90_ptx_flash import (
                _is_hopper_cuda,
                get_inkling2_sm90_ext,
                ink2_packed_softcap_swiglu_ptx,
            )

            if _is_hopper_cuda(gate.device) and get_inkling2_sm90_ext() is not None:
                return ink2_packed_softcap_swiglu_ptx(torch.cat([gate, up], dim=-1), self.gate_cap, self.up_cap)
        return self._eager_fallback(gate, up)


class EPInkling2MoELayer(EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    SUPPORTS_FROZEN_BANKS = True
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-warp register PTX top-8 sigmoid routing for E=128 (0 spills, 0 atomics), falling back to base."""
        if (
            self.n_group == 1
            and self.num_experts == 128
            and self.top_k == 8
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and router_logits.is_cuda
            and router_logits.shape[-1] == 128
            and self._transient_balancing_bias(router_logits) is None
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                bias = getattr(*target) if target is not None else None
                from halo.kernels.inkling2_sm90_ptx_flash import ink2_router_topk128_ptx

                res = ink2_router_topk128_ptx(
                    router_logits, bias, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
                )
                if res is not None:
                    return res
        return super().route_tokens_to_experts(router_logits)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. Latches our zero-spill Hopper sm_90a PTX
        packed combine once verified against ``experts.act_fn``, falling back to ``experts.act_fn.forward`` off-Hopper
        or if an upstream activation changes formula."""
        self.act_fn = experts.act_fn
        cfg = getattr(original_layer, "config", None)
        gate_cap = _extract_softcap_value(getattr(experts.act_fn, "gate_softcap", None))
        if gate_cap is None and cfg is not None:
            gate_cap = _extract_softcap_value(getattr(cfg, "mlp_gate_softcap", None))
        up_cap = _extract_softcap_value(getattr(experts.act_fn, "up_softcap", None))
        if up_cap is None and cfg is not None:
            up_cap = _extract_softcap_value(getattr(cfg, "mlp_up_softcap", None))
        gcap_f = float(gate_cap) if (gate_cap is not None and gate_cap > 0.0) else 0.0
        ucap_f = float(up_cap) if (up_cap is not None and up_cap > 0.0) else 0.0
        if _verify_softcap_swiglu(experts.act_fn, gcap_f, ucap_f):
            self._fused_glu_mul = Inkling2SoftcapSwiGLUCombine(
                gate_cap=gcap_f, up_cap=ucap_f, eager_fn=experts.act_fn.forward
            )
        else:
            self._fused_glu_mul = experts.act_fn.forward

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        slots = self.FAMILY.frozen_expert_slots
        # The frozen loader registers every slot's scales; a bf16 container holds none.
        if slots[0].scale not in experts._buffers:
            super()._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
            return
        banks = build_frozen_banks(
            experts, slots, self.expert_start, self.expert_end, already_sharded=weights_already_sharded
        )
        self._frozen_formats = {name: bank.quant_format for name, bank in banks.items()}
        for name, bank in banks.items():
            # Not persistent: a bank reloads from the release, and no checkpoint of this layer may carry it.
            for part, tensor in zip(_FROZEN_PARTS, (bank.data, bank.scales, bank.global_scale), strict=True):
                if tensor is not None:
                    self.register_buffer(f"{name}{part}", tensor, persistent=False)

    @property
    def has_frozen_banks(self) -> bool:
        return bool(getattr(self, "_frozen_formats", None))

    def build_frozen_bank(self, name: str) -> FrozenExpertBank:
        """The bank over this layer's current buffers, so a device move is seen."""
        data, scales, global_scale = (getattr(self, f"{name}{part}", None) for part in _FROZEN_PARTS)
        return FrozenExpertBank(self._frozen_formats[name], data, scales, global_scale)

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        return tuple(self.build_frozen_bank(name) for name in getattr(self, "_frozen_formats", ()))

    def frozen_bank_weight_count(self) -> int:
        return sum(bank.num_experts * bank.out_features * bank.in_features for bank in self.frozen_expert_banks())

    def start_gather_expert_state_dict(self, **kwargs):
        if self.has_frozen_banks:
            raise ValueError(
                f"{type(self).__name__} holds frozen quantized expert banks, which no gather, merged save or weight "
                f"sync exports. Save the adapters, or train from a bf16 checkpoint without frozen_quantized_experts."
            )
        return super().start_gather_expert_state_dict(**kwargs)

    @property
    def _stores_fused_glu(self) -> bool:
        return self.has_frozen_banks or super()._stores_fused_glu

    def _expert_intermediate_width(self) -> int:
        if not self.has_frozen_banks:
            return super()._expert_intermediate_width()
        return self.build_frozen_bank("down_proj").in_features

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return frozen_bank_grouped_mm(x.to(out_dtype), self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj_single(idx, x, weight_attr)
        with torch.no_grad():
            weight = self.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0]
        return x @ weight.to(x.dtype).t()

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """A bank's adapters take its matmul-convention ``[E, K, N]`` shape in bf16, in the family's root order so the
        adapter inits draw the RNG as the bf16 path does."""
        if not self.has_frozen_banks:
            yield from super()._expert_lora_targets()
            return
        for name in (root for root in self.FAMILY.expert_weight_roots if root in self._frozen_formats):
            bank = self.build_frozen_bank(name)
            yield ExpertLoraTarget(
                name, (bank.num_experts, bank.in_features, bank.out_features), torch.bfloat16, bank.data.device
            )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
