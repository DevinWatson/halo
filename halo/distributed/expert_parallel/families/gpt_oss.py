"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gpt_oss_sm90_ptx import (
    SM90EPPermuteGroupedMM,
    SM90EPWeightedUnpermute,
    SM90InterleavedClampedGluDown,
    get_gpt_oss_ptx_ext,
    ptx_gather_reduce_rows,
    ptx_gather_rows,
    ptx_router_topk4,
)
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


class _SM90EPDispatchExpertsFn(torch.autograd.Function):
    """Autograd-pure fused DeepEP dispatch + flat SonicMoE experts overlapping deferred ``dW`` under async combine."""

    @staticmethod
    def forward(
        ctx, flat, weights, experts, gu_w, gu_b, dw, db, dispatcher, num_local: int, alpha: float, limit: float
    ):
        recv_x, recv_idx, recv_w, handle, recv_counts = dispatcher.backend.dispatch_forward(
            flat.contiguous(), experts.contiguous().to(deep_ep().topk_idx_t), weights.to(torch.float32).contiguous()
        )
        rw_leaf = recv_w.detach().requires_grad_(True)
        with torch.enable_grad():
            st_idx, sw_raw, s_eids, offs, inv = sort_routing_by_expert(recv_idx, rw_leaf, num_local, recv_counts)
        sw = sw_raw.detach().to(torch.bfloat16).float()
        oi, nr, ext = offs.to(torch.int32).contiguous(), int(st_idx.numel()), get_gpt_oss_ptx_ext()
        if nr == 0 or inv.shape[0] == 0:
            out = torch.zeros((inv.shape[0], flat.shape[-1]), device=flat.device, dtype=torch.bfloat16)
            gu = down_raw = None
        else:
            with torch.no_grad():
                gu = F.grouped_mm(ptx_gather_rows(recv_x.to(torch.bfloat16), st_idx), gu_w.to(torch.bfloat16), offs=oi)
                gated = ext.interleaved_glu_fwd_grouped_cuda(gu, gu_b.contiguous(), oi, alpha, limit)
                down_raw = F.grouped_mm(gated, dw.to(torch.bfloat16), offs=oi)
                out = ext.weighted_unpermute_fwd_cuda(down_raw, sw, db.contiguous(), s_eids, inv)
        ngu_w, nw = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(recv_x if ngu_w else None, gu, gu_w, gu_b, dw, db, down_raw if nw else None, sw, st_idx, inv, oi)  # fmt: skip
        ctx.rw_leaf, ctx.sw_graph, ctx.handle, ctx.dispatcher = rw_leaf, sw_raw, handle, dispatcher
        ctx.meta = (alpha, limit, flat.dtype, nr, recv_w.shape, gu_b.dtype, db.dtype)
        rw_det = recv_w.detach()
        ctx.mark_non_differentiable(rw_det)
        return out, rw_det, handle

    @staticmethod
    def backward(ctx, go: torch.Tensor, _grw, _gh):
        recv_x, gu, gu_w, gu_b, dw, db, down_raw, sw, st_idx, inv, oi = ctx.saved_tensors
        alpha, limit, in_dt, nr, rw_shp, gb_dt, db_dt = ctx.meta
        nx, nw, _, ngu_w, ngu_b, ndw, ndb = (bool(ctx.needs_input_grad[i]) for i in range(7))
        if nr == 0:
            drx = torch.zeros((inv.shape[0], dw.shape[-1]), device=go.device, dtype=torch.bfloat16)
            grw = torch.zeros(rw_shp, device=go.device, dtype=torch.float32) if nw else None
            gx, gw = ctx.dispatcher.backend.dispatch_backward(drx, grw, ctx.handle)
            ctx.sw_graph = ctx.rw_leaf = None
            return (gx.to(in_dt) if nx else None, gw if nw else None, None, torch.zeros_like(gu_w) if ngu_w else None, torch.zeros_like(gu_b) if ngu_b else None, torch.zeros_like(dw) if ndw else None, torch.zeros_like(db) if ndb else None, None, None, None, None)  # fmt: skip
        ext, go_c = get_gpt_oss_ptx_ext(), go.contiguous()
        dbc = 1 if db_dt == torch.bfloat16 else (2 if db_dt == torch.float16 else 0)
        d_dr, d_sw, g_db = ext.weighted_unpermute_bwd_fused_dbias_cuda(go_c.view(-1, go_c.shape[-1]), down_raw if nw else go_c, db.contiguous(), sw, st_idx, oi, True, nw, ndb, dbc)  # fmt: skip
        grw = torch.autograd.grad(ctx.sw_graph, ctx.rw_leaf, grad_outputs=d_sw)[0] if nw else None
        ctx.sw_graph = ctx.rw_leaf = None
        d_g, _ = grouped_mm_grads(gu, dw.to(torch.bfloat16), d_dr, oi, True, False)
        gbc = 1 if gb_dt == torch.bfloat16 else (2 if gb_dt == torch.float16 else 0)
        d_gu, g_gb, grc = ext.interleaved_glu_bwd_fused_dbias_cuda(gu, gu_b.contiguous(), oi, d_g.contiguous(), alpha, limit, ngu_b, ndw, gbc)  # fmt: skip
        d_rx = ptx_gather_reduce_rows(F.grouped_mm(d_gu, gu_w.to(torch.bfloat16).transpose(-2, -1), offs=oi), inv)
        gx, gw, ov, keep_pad = ctx.dispatcher.backend.dispatch_backward_async(d_rx.contiguous(), grw, ctx.handle)
        g_dw = F.grouped_mm(grc.transpose(-2, -1), d_dr, offs=oi).to(dw.dtype) if ndw else None
        g_gu_w = F.grouped_mm(ptx_gather_rows(recv_x.to(torch.bfloat16), st_idx).transpose(-2, -1), d_gu, offs=oi).to(gu_w.dtype) if (ngu_w and recv_x is not None) else None  # fmt: skip
        if ov is not None:
            ov.current_stream_wait()
            cur = torch.cuda.current_stream(gx.device)
            gx.record_stream(cur)
            if gw is not None:
                gw.record_stream(cur)
            del keep_pad
        return (gx.to(in_dt) if nx else None, gw if nw else None, None, g_gu_w, g_gb if ngu_b else None, g_dw, g_db if ndb else None, None, None, None, None)  # fmt: skip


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
        get_gpt_oss_ptx_ext()

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. ETP and grouped GEMM store it de-interleaved, because
        stride-2 slicing on grouped_mm outputs gives NaN backward gradients, except where the Hopper extension is
        loaded and the fused GLU is on: there one grouped GEMM feeds the interleaved clamped-SwiGLU kernel. The layout
        is chosen here, once. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm and not (fused_glu_enabled() and get_gpt_oss_ptx_ext() is not None):
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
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
            elif (
                type(self.router).__name__ == "GptOssTopKRouter"
                and getattr(self.router, "top_k", None) == 4
                and not getattr(self.router, "_forward_pre_hooks", None)
                and not getattr(self.router, "_forward_hooks", None)
                and not callable(getattr(self.router.weight, "to_local", None))
                and self.router.weight.dtype == router_input.dtype
                and 4 <= self.router.weight.shape[0] <= 32
                and get_gpt_oss_ptx_ext() is not None
            ):
                rb = getattr(self.router, "bias", None)
                logits = F.linear(router_input, self.router.weight, rb if rb is None else rb.to(router_input.dtype))
                ptx_r = ptx_router_topk4(logits)
                if ptx_r is not None:
                    weights, experts = ptx_r
                    experts, weights = self._replay_router_choice(logits, experts, weights)
                else:
                    logits, weights, experts = self.router(router_input)
                    experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())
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

    def _dispatch_compute_combine(self, flat, experts, weights, input_dtype):
        gu_b, db = getattr(self, "gate_up_proj_bias", None), getattr(self, "down_proj_bias", None)
        can_ov = (
            self.ep_size > 1 and self.expert_tp_size == 1 and hasattr(self, "gate_up_proj") and torch.is_grad_enabled()
            and active_recompute_scope() is None and self._lowp is None
            and not (self._expert_adapters_enabled and bool(self._expert_lora_attrs))
            and fused_glu_enabled() and gu_b is not None and db is not None and flat.is_cuda
            and input_dtype == torch.bfloat16 and (self.gate_up_proj.shape[-1] // 2) % 8 == 0
            and flat.shape[-1] % 8 == 0 and flat.shape[-1] <= 3072
            and hasattr(self.dispatcher.backend, "dispatch_backward_async") and get_gpt_oss_ptx_ext() is not None
        )  # fmt: skip
        if can_ov:
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
            self._record_expert_load(experts)
            if self._capture_routing:
                self._captured_routing_chunks.append(experts.detach().to(torch.int16))
            flat = self._rank_uniform_dispatch_input(flat, weights)
            self.dispatcher._ensure_buffer(flat.shape[0], experts.shape[1])
            out, rw_det, handle = _SM90EPDispatchExpertsFn.apply(
                flat, weights, experts, self.gate_up_proj, gu_b, self.down_proj, db,
                self.dispatcher, self.experts_per_rank, self._gptoss_alpha, self._gptoss_limit,
            )  # fmt: skip
            return self.dispatcher.combine(out, rw_det, handle, owner=self)
        return super()._dispatch_compute_combine(flat, experts, weights, input_dtype)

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
        offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
        plain_gate_up = self._lowp is None and not (self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs) and tokens.is_cuda  # fmt: skip
        gate_up_bias = getattr(self, "gate_up_proj_bias", None)
        plain_down = (
            self._lowp is None and not (self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
            and fused_glu_enabled() and gate_up_bias is not None and tokens.is_cuda and output_dtype == torch.bfloat16
            and (self.gate_up_proj.shape[-1] // 2) % 8 == 0 and get_gpt_oss_ptx_ext() is not None
        )  # fmt: skip

        with torch.amp.autocast("cuda", dtype=output_dtype):
            if plain_gate_up:
                gate_up = SM90EPPermuteGroupedMM.apply(tokens.to(output_dtype), self.gate_up_proj.to(output_dtype), sorted_token_idx, inv_map, offs_i32)  # fmt: skip
            else:
                sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs_i32, output_dtype)

            if plain_down:
                down_raw = SM90InterleavedClampedGluDown.apply(gate_up, gate_up_bias, self.down_proj.to(output_dtype), offs_i32, self._gptoss_alpha, self._gptoss_limit)  # fmt: skip
            else:
                if gate_up_bias is not None:
                    gate_up = gate_up + MoEExpertBiasGather.apply(gate_up_bias, sorted_expert_ids)
                gated = self._gptoss_glu(*split_interleaved_gate_up(gate_up))
                down_raw = self._expert_proj(gated.to(output_dtype), "down_proj", offs_i32, output_dtype)

        down_bias = getattr(self, "down_proj_bias", None)
        if down_bias is not None and down_raw.is_cuda and output_dtype == torch.bfloat16 and down_raw.shape[-1] % 8 == 0 and down_raw.shape[-1] <= 3072 and get_gpt_oss_ptx_ext() is not None:  # fmt: skip
            return SM90EPWeightedUnpermute.apply(down_raw.to(output_dtype), sorted_weights.to(output_dtype), sorted_token_idx, inv_map, down_bias, sorted_expert_ids, offs_i32)  # fmt: skip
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
        """Every path runs the same Triton kernel and differs only in how the halves reach it: grouped-GEMM and ETP
        store them contiguous, the per-expert loop splits one interleaved output."""
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
