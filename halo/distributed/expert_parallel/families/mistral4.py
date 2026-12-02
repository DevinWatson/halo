"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.sm90_mistral4_ptx import (
    get_mistral4_ptx_ext,
    ptx_bf16_fp32_router_linear,
    ptx_mistral4_router_softmax_topk,
)
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Skip ``Mistral4TopkRouter``'s wasted softmax/topk/renorm when the gate is a plain weight-only router."""
        if (
            type(self.gate).__name__ == "Mistral4TopkRouter"
            and hasattr(self.gate, "weight")
            and getattr(self.gate, "bias", None) is None
        ):
            if (
                self._fp32_router_input
                and flat.is_cuda
                and flat.dtype == torch.bfloat16
                and self.gate.weight.dtype == torch.float32
                and not hasattr(flat, "_local_tensor")
                and not hasattr(self.gate.weight, "_local_tensor")
                and get_mistral4_ptx_ext() is not None
            ):
                return ptx_bf16_fp32_router_linear(flat, self.gate.weight)
            return self._linear_router_logits(flat)
        return super()._router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-launch Hopper PTX warp-per-token softmax + bias + top-k + renorm + scale when n_group == 1."""
        if (
            router_logits.is_cuda
            and self.n_group == 1
            and self._forced_topk_indices is None
            and self.num_experts <= 256
            and self.top_k <= 16
            and router_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and get_mistral4_ptx_ext() is not None
        ):
            bias = self._transient_balancing_bias(router_logits)
            return ptx_mistral4_router_softmax_topk(
                router_logits,
                bias,
                top_k=self.top_k,
                norm_topk_prob=bool(self.norm_topk_prob),
                routed_scaling_factor=float(self.routed_scaling_factor),
                eps=float(self._TOPK_WEIGHT_NORM_EPS),
            )
        return super().route_tokens_to_experts(router_logits)
