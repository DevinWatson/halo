"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gpt_oss_sm90_ptx_flash import (
    SM90EPBiasAdd,
    SM90EPGatherPermute,
    SM90EPPermuteGroupedMM,
    SM90EPWeightedUnpermute,
    SM90InterleavedClampedGluDown,
    _load_sm90_ext,
    gptoss_sm90_interleaved_clamped_glu,
    sm90_route_sort_counting,
)
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.kernels.sm90_ptx_norms_and_loss import GLU_ACT_CLAMPED_SWIGLU, get_core_ptx_ext, ptx_fused_glu_act
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS

_gpt_oss_ptx_prewarmed = False


def prewarm_gpt_oss_sm90_ptx() -> bool:
    """Compile Hopper sm_90a PTX extensions ahead of Step 1, deadlock-free across distributed ranks."""
    global _gpt_oss_ptx_prewarmed
    if _gpt_oss_ptx_prewarmed:
        return True
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        return False
    if dist.is_available() and dist.is_initialized():
        local_devices = max(1, torch.cuda.device_count())
        is_local_leader = (dist.get_rank() % local_devices) == 0
        if is_local_leader:
            _load_sm90_ext()
            get_core_ptx_ext()
        dist.barrier()
        if not is_local_leader:
            _load_sm90_ext()
            get_core_ptx_ext()
    else:
        _load_sm90_ext()
        get_core_ptx_ext()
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
        interleaved clamped-SwiGLU kernel (zero stride-2 slicing, zero NaN, fused bias)."""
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
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)
        fused_residual = kwargs.pop("_fused_residual", None)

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

        if (
            fused_residual is not None
            and self.ep_size == 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and hasattr(self, "gate_up_proj")
            and flat.shape[0] > 0
        ):
            self._warm_expert_kernels(flat.device, input_dtype, H, experts.shape[1])
            result = self._compute_experts_grouped(
                flat,
                experts,
                weights,
                input_dtype,
                recv_counts=None,
                fused_residual=fused_residual.reshape(-1, H),
            )
            return result.view(B, S, H), logits.to(input_dtype)

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        out = result.view(B, S, H)
        if fused_residual is not None:
            out = out + fused_residual
        return out, logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gate = self._proj_with_bias(idx, x, "gate_proj")
            up = self._proj_with_bias(idx, x, "up_proj")
            if gate.is_cuda and fused_glu_enabled():
                gated = ptx_fused_glu_act(
                    gate, up, GLU_ACT_CLAMPED_SWIGLU, alpha=self._gptoss_alpha, limit=self._gptoss_limit
                )
            else:
                gated = self._gptoss_glu(gate, up)
        else:
            raw = self._proj_with_bias(idx, x, "gate_up_proj")
            if raw.is_cuda and fused_glu_enabled():
                gated = gptoss_sm90_interleaved_clamped_glu(raw, alpha=self._gptoss_alpha, limit=self._gptoss_limit)
            else:
                gated = self._gptoss_glu(*split_interleaved_gate_up(raw))
        return self._proj_with_bias(idx, gated, "down_proj")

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
        fused_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused sm_90a PTX grouped path: 1 fused gate_up grouped GEMM + PTX interleaved clamped SwiGLU (fused
        gate_up_proj_bias) + 1 down grouped GEMM + PTX weighted unpermute (fused down_proj_bias + residual), ZERO Triton."""
        if self.expert_tp_size > 1 or not hasattr(self, "gate_up_proj"):
            out = super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
            return out if fused_residual is None else (out + fused_residual)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sm90_route_sort_counting(
            experts, weights, self.experts_per_rank, counts
        )
        plain_gate_up = (
            self._lowp is None
            and not (self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs)
            and tokens.is_cuda
        )
        plain_down = (
            self._lowp is None
            and not (self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
            and fused_glu_enabled()
            and tokens.is_cuda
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
                sorted_tokens = SM90EPGatherPermute.apply(tokens, sorted_token_idx, inv_map)
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)

            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            if plain_down:
                down_raw = SM90InterleavedClampedGluDown.apply(
                    gate_up,
                    gate_up_bias,
                    self.down_proj.to(output_dtype),
                    sorted_expert_ids,
                    offs,
                    self._gptoss_alpha,
                    self._gptoss_limit,
                )
            elif fused_glu_enabled():
                gated = gptoss_sm90_interleaved_clamped_glu(
                    gate_up,
                    alpha=self._gptoss_alpha,
                    limit=self._gptoss_limit,
                    bias=gate_up_bias,
                    sorted_eids=sorted_expert_ids,
                    offs=offs,
                )
                down_raw = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
            else:
                if gate_up_bias is not None:
                    gate_up = SM90EPBiasAdd.apply(gate_up, gate_up_bias, sorted_expert_ids, offs)
                gated = self._gptoss_glu(*split_interleaved_gate_up(gate_up))
                down_raw = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)

        down_bias = getattr(self, "down_proj_bias", None)
        return SM90EPWeightedUnpermute.apply(
            down_raw.to(output_dtype),
            sorted_weights,
            sorted_token_idx,
            inv_map,
            down_bias,
            sorted_expert_ids,
            offs,
            fused_residual,
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fused interleaved gate_up grouped GEMM + PTX clamped SwiGLU + down grouped GEMM (with ETP fallback)."""
        if self.expert_tp_size == 1 and hasattr(self, "gate_up_proj"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            plain_down = (
                self._lowp is None
                and not (self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
                and fused_glu_enabled()
                and gate_up.is_cuda
            )
            if plain_down:
                down = SM90InterleavedClampedGluDown.apply(
                    gate_up,
                    gate_up_bias,
                    self.down_proj.to(output_dtype),
                    sorted_expert_ids,
                    offs,
                    self._gptoss_alpha,
                    self._gptoss_limit,
                )
            elif fused_glu_enabled():
                gated = gptoss_sm90_interleaved_clamped_glu(
                    gate_up,
                    alpha=self._gptoss_alpha,
                    limit=self._gptoss_limit,
                    bias=gate_up_bias,
                    sorted_eids=sorted_expert_ids,
                    offs=offs,
                )
                down = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
            else:
                if gate_up_bias is not None:
                    gate_up = SM90EPBiasAdd.apply(gate_up, gate_up_bias, sorted_expert_ids, offs)
                gated = self._gptoss_glu(*split_interleaved_gate_up(gate_up))
                down = self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
            down_bias = getattr(self, "down_proj_bias", None)
            return down if down_bias is None else SM90EPBiasAdd.apply(down, down_bias, sorted_expert_ids, offs)

        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
        up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        if gate.is_cuda and fused_glu_enabled():
            gated = ptx_fused_glu_act(
                gate, up, GLU_ACT_CLAMPED_SWIGLU, alpha=self._gptoss_alpha, limit=self._gptoss_limit
            )
        else:
            gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        if bias is None:
            return out
        if out.is_cuda:
            return SM90EPBiasAdd.apply(out, bias, eids, offs)
        return out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """Warm ONLY our pure sm_90a PTX kernels and grouped GEMMs — skipping unused Triton route-sort & permute JIT."""
        if self.expert_tp_size > 1 or not hasattr(self, "gate_up_proj"):
            super()._warm_expert_kernels(device, dtype, hidden, top_k)
            return
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        if self._expert_kernels_warmed or not (grouped or dispatched):
            return
        self._expert_kernels_warmed = True
        width = 2 * self._expert_intermediate_width()
        with torch.inference_mode(False):
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                if grouped:
                    self._warm_expert_gemm(device, dtype, hidden)
                    if device.type == "cuda":
                        n_warm = 16
                        w_e = torch.zeros((n_warm, top_k), device=device, dtype=torch.long)
                        w_w = torch.full(
                            (n_warm, top_k),
                            1.0 / max(1, top_k),
                            device=device,
                            dtype=torch.float32,
                            requires_grad=True,
                        )
                        w_x = torch.zeros((n_warm, hidden), device=device, dtype=dtype, requires_grad=True)
                        st, sw, se, of, im = sm90_route_sort_counting(w_e, w_w, self.experts_per_rank, None)
                        px = SM90EPGatherPermute.apply(w_x, st, im)
                        ux = SM90EPWeightedUnpermute.apply(px, sw, st, im, None, se, of, w_x)
                        torch.autograd.grad(ux.sum(), [w_x, w_w], allow_unused=True)
                if dispatched:
                    gate_up = torch.zeros((16, width), device=device, dtype=dtype, requires_grad=True)
                    torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
            if dispatched:
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((16, width), device=device, dtype=dtype))

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Warm the raw sm_90a PTX interleaved clamped-SwiGLU kernel (or de-interleaved ETP kernel)."""
        if self.expert_tp_size == 1 and hasattr(self, "gate_up_proj") and fused_glu_enabled():
            return gptoss_sm90_interleaved_clamped_glu(gate_up, alpha=self._gptoss_alpha, limit=self._gptoss_limit)
        if self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
            if gate.is_cuda and fused_glu_enabled():
                return ptx_fused_glu_act(
                    gate, up, GLU_ACT_CLAMPED_SWIGLU, alpha=self._gptoss_alpha, limit=self._gptoss_limit
                )
            return self._gptoss_glu(gate, up)
        return self._gptoss_glu(*split_interleaved_gate_up(gate_up))
