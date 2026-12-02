"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.moe_permute import MoEWeightedUnpermuteAddResidual
from halo.kernels.nemotron_sm90_ptx_ssd import (
    _get_side_stream,
    _load_sm90_ext,
    _sm90_ready,
    sm90_moe_router_linear_fp32,
    sm90_moe_router_topk_sigmoid,
    sm90_relu2,
)
from halo.models.moe.family_specs import NEMOTRON_H


class _FusedNemotronReLU2DownFn(torch.autograd.Function):
    """Fused ReLU² + down_proj grouped_mm that never saves ``act_out`` (recomputes it in one 128-bit bwd pass)."""

    @staticmethod
    def forward(ctx, up_out: torch.Tensor, down_proj: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        act_out = _load_sm90_ext().sm90_relu2_fwd(up_out)
        out = F.grouped_mm(act_out, down_proj, offs=offs_i32)
        need_dup, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(up_out if (need_dup or need_dw) else None, down_proj if need_dup else None, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        up_out, down_proj, offs_i32 = ctx.saved_tensors
        need_dup, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (need_dup or need_dw):
            return None, None, None
        if any(s == 0 for s in grad_out.stride()):
            grad_out = (
                torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
                if grad_out.numel() == 0
                else grad_out.contiguous()
            )
        ext = _load_sm90_ext()
        if need_dup and need_dw:
            grad_act = F.grouped_mm(grad_out, down_proj.transpose(-2, -1), offs=offs_i32)
            grad_up, act_out = ext.sm90_relu2_bwd_and_recompute_fwd(grad_act, up_out)
            return grad_up, F.grouped_mm(act_out.transpose(-2, -1), grad_out, offs=offs_i32), None
        if need_dup:
            grad_act = F.grouped_mm(grad_out, down_proj.transpose(-2, -1), offs=offs_i32)
            return ext.sm90_relu2_bwd(grad_act, up_out), None, None
        act_out = ext.sm90_relu2_fwd(up_out)
        return None, F.grouped_mm(act_out.transpose(-2, -1), grad_out, offs=offs_i32), None


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._use_sm90_relu2 = type(self.act_fn).__name__ == "ReLUSquaredActivation"

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        if (
            getattr(self, "_use_sm90_relu2", False)
            and tokens.dtype == torch.bfloat16
            and (tokens.numel() & 7) == 0
            and _sm90_ready(tokens)
        ):
            return sm90_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fuse ReLU² + down_proj grouped_mm on Hopper BF16 so ``act_out`` is never saved (-91 MB/layer)."""
        if (
            getattr(self, "_use_sm90_relu2", False)
            and self._lowp is None
            and not (self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
            and output_dtype == torch.bfloat16
            and (self.up_proj.shape[-1] & 7) == 0
            and _sm90_ready(sorted_tokens)
        ):
            up_out = self._expert_proj(sorted_tokens, "up_proj", offs, output_dtype)
            return _FusedNemotronReLU2DownFn.apply(up_out, self.down_proj.to(output_dtype), offs)
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them.
        On Hopper BF16, uses raw PTX BF16-read->FP32-accum matmul (ZERO 44-88 MB flat.float() HBM copy!)."""
        w = self.gate.weight
        if (
            flat.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and flat.ndim == 2
            and (flat.shape[1] & 7) == 0
            and w.shape[0] <= 256
            and _sm90_ready(flat)
        ):
            return sm90_moe_router_linear_fp32(flat, w)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), w.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused single-kernel SM90A PTX sigmoid+bias+topk+renorm+scale when n_group == 1 & no replay."""
        if (
            self.n_group == 1
            and self._forced_topk_indices is None
            and router_logits.ndim == 2
            and router_logits.shape[1] <= 256
            and self.top_k <= 16
            and _sm90_ready(router_logits)
        ):
            target = self._native_balancing_target()
            if target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
                return super().route_tokens_to_experts(router_logits)
            bias = getattr(*target) if target is not None else None
            transient = self._transient_balancing_bias(router_logits)
            if transient is not None:
                bias = transient if bias is None else (bias + transient)
            return sm90_moe_router_topk_sigmoid(
                router_logits,
                bias,
                top_k=self.top_k,
                norm_topk_prob=self.norm_topk_prob,
                norm_eps=self._TOPK_WEIGHT_NORM_EPS,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        return super().route_tokens_to_experts(router_logits)

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
        """When ep_size==1, latent is Identity, grouped_mm is enabled, and shared_fn is present, fuse
        `routed + shared` directly inside raw PTX `MoEWeightedUnpermuteAddResidual` (saves 66 MB HBM pass/layer!)."""
        if (
            shared_fn is not None
            and self.ep_size == 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and flat.is_cuda
            and flat.shape[0] > 0
            and isinstance(self.fc1_latent_proj, nn.Identity)
            and isinstance(self.fc2_latent_proj, nn.Identity)
        ):
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
            self._record_expert_load(experts)
            if self._capture_routing:
                self._captured_routing_chunks.append(experts.detach().to(torch.int16))
            shared_flat = shared_fn().reshape(-1, flat.shape[-1])
            sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
                self._sort_tokens_for_grouped_mm(flat, experts, weights, recv_counts=None)
            )
            with torch.amp.autocast("cuda", dtype=input_dtype):
                expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, input_dtype)
            out = MoEWeightedUnpermuteAddResidual.apply(
                expert_out.to(input_dtype).contiguous(),
                sorted_weights if sorted_weights.dtype == torch.float32 else sorted_weights.to(input_dtype),
                sorted_token_idx,
                inv_map,
                shared_flat.to(input_dtype).contiguous(),
            )
            return out.view(*orig_shape)
        if shared_fn is not None and self.ep_size > 1 and flat.is_cuda and _sm90_ready(flat):
            side, _ = _get_side_stream(flat.device)
            cur = torch.cuda.current_stream(flat.device)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                shared = shared_fn()
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            cur.wait_stream(side)
            shared.record_stream(cur)
            return routed + shared
        return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
