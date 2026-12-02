"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gpt_oss_sm90_ptx import (
    SM90EPPermuteGroupedMM,
    SM90EPWeightedUnpermute,
    SM90InterleavedClampedGluDown,
    get_gpt_oss_ptx_ext,
)
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS

_gpt_oss_ptx_prewarmed = False


def prewarm_gpt_oss_sm90_ptx() -> bool:
    """Compile the unified Hopper sm_90a PTX extension ahead of Step 1, deadlock-free across ranks."""
    global _gpt_oss_ptx_prewarmed
    if _gpt_oss_ptx_prewarmed:
        return True
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        return False
    if dist.is_available() and dist.is_initialized():
        local_devices = max(1, torch.cuda.device_count())
        is_local_leader = (dist.get_rank() % local_devices) == 0
        if is_local_leader:
            get_gpt_oss_ptx_ext()
        dist.barrier()
        if not is_local_leader:
            get_gpt_oss_ptx_ext()
    else:
        get_gpt_oss_ptx_ext()
    _gpt_oss_ptx_prewarmed = True
    return True


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_alpha = float(experts.alpha)
        self._gptoss_limit = float(experts.limit)
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)
        prewarm_gpt_oss_sm90_ptx()

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Under ETP it stays de-interleaved; under single-ETP
        grouped GEMM and per-expert loop it stays fused interleaved so one grouped GEMM feeds our raw ``sm_90a`` PTX
        interleaved clamped-SwiGLU kernel."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        self.gate_up_proj = nn.Parameter(local_gate_up.clone())
        if getattr(experts, "gate_up_proj_bias", None) is not None:
            self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gate = self._proj_with_bias(idx, x, "gate_proj")
            up = self._proj_with_bias(idx, x, "up_proj")
        else:
            gate, up = split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj"))
        return self._proj_with_bias(idx, self._gptoss_glu(gate, up), "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """SonicMoE Hopper PTX grouped path: save L2-warm ``tokens`` across gate_up GEMM, fuse bias + clamped SwiGLU
        + down GEMM (saving only ``gate_up``), and fuse ``down_proj_bias`` + weighted unpermute."""
        if self.expert_tp_size > 1 or not hasattr(self, "gate_up_proj"):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        plain_gate_up = (
            self._lowp is None
            and not (self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs)
            and tokens.is_cuda
        )
        gate_up_bias = getattr(self, "gate_up_proj_bias", None)
        plain_down = (
            self._lowp is None
            and not (self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
            and fused_glu_enabled()
            and gate_up_bias is not None
            and tokens.is_cuda
            and output_dtype == torch.bfloat16
            and (self.gate_up_proj.shape[-1] // 2) % 4 == 0
        )

        with torch.amp.autocast("cuda", dtype=output_dtype):
            if plain_gate_up:
                gate_up = SM90EPPermuteGroupedMM.apply(
                    tokens.to(output_dtype),
                    self.gate_up_proj.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                    offs,
                )
            else:
                sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)

            if plain_down:
                down_raw = SM90InterleavedClampedGluDown.apply(
                    gate_up,
                    gate_up_bias,
                    self.down_proj.to(output_dtype),
                    offs,
                    self._gptoss_alpha,
                    self._gptoss_limit,
                )
            else:
                if gate_up_bias is not None:
                    gate_up = gate_up + MoEExpertBiasGather.apply(gate_up_bias, sorted_expert_ids)
                gated = self._gptoss_glu(*split_interleaved_gate_up(gate_up))
                down_raw = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)

        down_bias = getattr(self, "down_proj_bias", None)
        if (
            down_bias is not None
            and down_raw.is_cuda
            and output_dtype == torch.bfloat16
            and down_raw.shape[-1] % 8 == 0
            and down_raw.shape[-1] <= 3072
            and get_gpt_oss_ptx_ext() is not None
        ):
            return SM90EPWeightedUnpermute.apply(
                down_raw.to(output_dtype),
                sorted_weights,
                sorted_token_idx,
                inv_map,
                down_bias,
                sorted_expert_ids,
                offs,
            )
        if down_bias is not None:
            down_raw = down_raw + MoEExpertBiasGather.apply(down_bias, sorted_expert_ids)
        return MoEWeightedUnpermute.apply(down_raw.to(output_dtype), sorted_weights, sorted_token_idx, inv_map)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Grouped expert FFN for ETP or fallback calls."""
        if self.expert_tp_size == 1 and hasattr(self, "gate_up_proj"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            if gate_up_bias is not None:
                gate_up = gate_up + MoEExpertBiasGather.apply(gate_up_bias, sorted_expert_ids)
            gated = self._gptoss_glu(*split_interleaved_gate_up(gate_up))
            return self._grouped_proj_with_bias(
                gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids
            )

        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
        up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        return self._grouped_proj_with_bias(
            self._gptoss_glu(gate, up).to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids
        )

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Warm the interleaved/de-interleaved clamped-SwiGLU activation."""
        gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        return self._gptoss_glu(gate, up)
