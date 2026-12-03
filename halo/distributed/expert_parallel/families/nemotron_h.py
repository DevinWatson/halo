"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.deepep.dispatcher import ReplayCombineFunction
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.moe_permute import MoEWeightedUnpermuteAddResidual
from halo.kernels.moe_route_sort import RECEIVE_COUNTS_DISAGREE
from halo.kernels.nemotron_sm90_ptx_ssd import (
    _is_plain_bf16_linear,
    _load_sm90_ext,
    _sm90_ready,
    _try_acquire_replay_lease,
    sm90_moe_gather_reduce,
    sm90_moe_router_linear_fp32,
    sm90_moe_router_topk_sigmoid,
    sm90_moe_weighted_unpermute_bwd,
    sm90_relu2,
    sm90_replay_linear,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.moe.family_specs import NEMOTRON_H


class _EPNemotronFusedDispatchComputeFn(torch.autograd.Function):
    """Autograd-pure EP dispatch+compute whose backward overlaps dW_down & dW_up under async DeepEP combine."""

    @staticmethod
    def forward(ctx, latent, experts, weights, up_proj, down_proj, layer):
        disp = layer.dispatcher
        scope = active_recompute_scope()
        if scope is None and layer.training and in_backward_pass():
            raise RuntimeError(
                f"{type(layer).__name__}: training forward inside backward with no EP checkpoint scope."
            )
        slot = scope.slot(layer, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            rx, ridx, rw, handle, rc = (
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
                slot["recv_counts"],
            )
            cached = slot.get("bwd_cache")
            if cached is not None:
                out_c, s_tok, up_out, exp_out, offs, st_idx, sw, imap, dest = cached
                ctx.save_for_backward(s_tok, up_out, exp_out, up_proj, down_proj, offs, st_idx, sw, imap, dest)
                ctx.meta = (layer, handle, latent.dtype, False, rw.shape)
                ctx.mark_non_differentiable(rw)
                return out_c.view_as(out_c), rw.detach(), handle
        else:
            disp._ensure_buffer(latent.shape[0], experts.shape[1])
            rx, ridx, rw, handle, rc = disp.backend.dispatch_forward(
                latent.contiguous(),
                experts.contiguous().to(deep_ep().topk_idx_t),
                weights.to(torch.float32).contiguous(),
            )
            if slot is not None:
                slot.update(
                    recv_x=rx.detach(),
                    recv_topk_idx=ridx.detach() if ridx is not None else None,
                    recv_topk_weights=rw.detach() if rw is not None else None,
                    handle=handle,
                    recv_counts=rc,
                )
        n_valid = sum(rc) if rc is not None else 0
        if rx.shape[0] == 0 or n_valid == 0:
            out = torch.zeros_like(rx)
            ctx.save_for_backward(up_proj, down_proj)
            ctx.meta = (layer, handle, latent.dtype, True, rw.shape)
            ctx.mark_non_differentiable(rw)
            return out, rw.detach(), handle
        ext = _load_sm90_ext()
        st_idx, sw, _se, offs, imap, dest, ok = ext.sm90_moe_route_sort(ridx, rw, layer.experts_per_rank, n_valid)
        torch._assert_async(ok, RECEIVE_COUNTS_DISAGREE)
        s_tok = ext.sm90_moe_gather_permute_fwd(rx, st_idx)
        up_b = up_proj if up_proj.dtype == torch.bfloat16 else up_proj.to(torch.bfloat16)
        dn_b = down_proj if down_proj.dtype == torch.bfloat16 else down_proj.to(torch.bfloat16)
        up_out = F.grouped_mm(s_tok, up_b, offs=offs)
        exp_out = F.grouped_mm(ext.sm90_relu2_fwd(up_out), dn_b, offs=offs)
        out = sm90_moe_gather_reduce(exp_out, imap, sw, None)
        if slot is not None and not scope.is_recompute and scope.grad_enabled:
            est = (out.numel() + s_tok.numel() + up_out.numel() + exp_out.numel()) * out.element_size()
            if _try_acquire_replay_lease(rx.device, est, slot):
                slot["bwd_cache"] = (
                    out.detach(),
                    s_tok.detach(),
                    up_out.detach(),
                    exp_out.detach(),
                    offs,
                    st_idx,
                    sw.detach(),
                    imap,
                    dest,
                )
        ctx.save_for_backward(s_tok, up_out, exp_out, up_proj, down_proj, offs, st_idx, sw, imap, dest)
        ctx.meta = (layer, handle, latent.dtype, False, rw.shape)
        ctx.mark_non_differentiable(rw)
        return out, rw.detach(), handle

    @staticmethod
    def backward(ctx, g_out, _g_rw, _g_h):
        saved = ctx.saved_tensors
        layer, handle, in_dt, is_empty, rw_sh = ctx.meta
        need_w, need_up, need_dn = (
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
            bool(ctx.needs_input_grad[4]),
        )
        if is_empty:
            up_p, dn_p = saved
            grx = torch.zeros_like(g_out).contiguous()
            grw = torch.zeros(rw_sh, device=g_out.device, dtype=torch.float32) if need_w else None
            gx, gw = layer.dispatcher.backend.dispatch_backward(grx, grw, handle)
            return (
                gx.to(in_dt),
                None,
                gw if need_w else None,
                torch.zeros_like(up_p) if need_up else None,
                torch.zeros_like(dn_p) if need_dn else None,
                None,
            )
        s_tok, up_out, exp_out, up_p, dn_p, offs, st_idx, sw, imap, dest = saved
        if any(s == 0 for s in g_out.stride()):
            g_out = g_out.contiguous()
        ext = _load_sm90_ext()
        g_exp, g_sw = sm90_moe_weighted_unpermute_bwd(g_out, exp_out, sw, st_idx, need_w)
        grw = ext.sm90_moe_route_sort_bwd(g_sw, dest).view(rw_sh).contiguous() if need_w else None
        dn_b = dn_p if dn_p.dtype == torch.bfloat16 else dn_p.to(torch.bfloat16)
        up_b = up_p if up_p.dtype == torch.bfloat16 else up_p.to(torch.bfloat16)
        g_act = F.grouped_mm(g_exp, dn_b.transpose(-2, -1), offs=offs)
        g_up, act_out = ext.sm90_relu2_bwd_and_recompute_fwd(g_act, up_out)
        g_stok = F.grouped_mm(g_up, up_b.transpose(-2, -1), offs=offs)
        grx = sm90_moe_gather_reduce(g_stok, imap, None, None).contiguous()
        gx, gw, evt = layer.dispatcher.backend.dispatch_backward_async(grx, grw, handle)
        dw_dn = F.grouped_mm(act_out.transpose(-2, -1), g_exp, offs=offs) if need_dn else None
        dw_up = F.grouped_mm(s_tok.transpose(-2, -1), g_up, offs=offs) if need_up else None
        if evt is not None:
            evt.current_stream_wait()
            cur = torch.cuda.current_stream(gx.device)
            gx.record_stream(cur)
            if gw is not None:
                gw.record_stream(cur)
        del grx, grw
        return (
            gx.to(in_dt),
            None,
            gw if need_w else None,
            (dw_up.to(up_p.dtype) if dw_up is not None else None),
            (dw_dn.to(dn_p.dtype) if dw_dn is not None else None),
            None,
        )


class _EPNemotronCombineSharedOverlapFn(torch.autograd.Function):
    """Overlaps BOTH DeepEP combine_forward_async AND combine_backward_async behind shared_experts + fc2_latent."""

    @staticmethod
    def forward(ctx, out, recv_w, flat, fc2_w, sh_up_w, sh_dn_w, layer, handle, slot, is_rec):
        ext = _load_sm90_ext()
        if is_rec and slot is not None and "combined" in slot:
            combined_raw = slot["combined"]
            sh_cached = slot.get("sh_cache")
            if sh_cached is not None:
                sh_up, y_cached = sh_cached
                ctx.save_for_backward(flat, sh_up, combined_raw, fc2_w, sh_up_w, sh_dn_w)
                ctx.meta = (layer, handle)
                return y_cached.view_as(y_cached)
            sh_up = F.linear(flat, sh_up_w)
            y = F.linear(combined_raw, fc2_w) + F.linear(ext.sm90_relu2_fwd(sh_up), sh_dn_w)
            ctx.save_for_backward(flat, sh_up, combined_raw, fc2_w, sh_up_w, sh_dn_w)
            ctx.meta = (layer, handle)
            return y
        out_c = out.detach().contiguous()
        rw_c = recv_w.to(dtype=torch.float32).contiguous()
        combined_raw, evt = layer.dispatcher.backend.combine_forward_async(out_c, rw_c, handle)
        try:
            sh_up = F.linear(flat, sh_up_w)
            sh_out = F.linear(ext.sm90_relu2_fwd(sh_up), sh_dn_w)
        finally:
            if evt is not None:
                evt.current_stream_wait()
        if evt is not None:
            combined_raw.record_stream(torch.cuda.current_stream(combined_raw.device))
        del out_c, rw_c
        y = F.linear(combined_raw, fc2_w) + sh_out
        if not is_rec and slot is not None:
            slot["combined"] = combined_raw.detach()
            if _try_acquire_replay_lease(flat.device, sh_up.nbytes + y.nbytes, slot):
                slot["sh_cache"] = (sh_up.detach(), y.detach())
        ctx.save_for_backward(flat, sh_up, combined_raw, fc2_w, sh_up_w, sh_dn_w)
        ctx.meta = (layer, handle)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        flat, sh_up, combined_raw, fc2_w, sh_up_w, sh_dn_w = ctx.saved_tensors
        layer, handle = ctx.meta
        go = grad_y if grad_y.dtype == fc2_w.dtype else grad_y.to(fc2_w.dtype)
        g_comb = F.linear(go, fc2_w.t()).contiguous()
        # Enqueue DeepEP combine_backward_async FIRST (CUDA_DEVICE_MAX_CONNECTIONS=1), then fill 108 SMs with shared bwd + fc2 dW!
        gx_routed, evt = layer.dispatcher.backend.combine_backward_async(g_comb, handle)
        ext = _load_sm90_ext()
        dw_fc2 = (
            torch.mm(go.reshape(-1, go.shape[-1]).t(), combined_raw.reshape(-1, combined_raw.shape[-1]))
            if ctx.needs_input_grad[3]
            else None
        )
        g_sh_act = F.linear(go, sh_dn_w.t())
        g_sh_up, sh_act = ext.sm90_relu2_bwd_and_recompute_fwd(g_sh_act, sh_up)
        dw_sh_dn = (
            torch.mm(go.reshape(-1, go.shape[-1]).t(), sh_act.reshape(-1, sh_act.shape[-1]))
            if ctx.needs_input_grad[5]
            else None
        )
        dx_sh = F.linear(g_sh_up, sh_up_w.t()) if ctx.needs_input_grad[2] else None
        dw_sh_up = (
            torch.mm(g_sh_up.reshape(-1, g_sh_up.shape[-1]).t(), flat.reshape(-1, flat.shape[-1]))
            if ctx.needs_input_grad[4]
            else None
        )
        if evt is not None:
            evt.current_stream_wait()
            gx_routed.record_stream(torch.cuda.current_stream(gx_routed.device))
        del g_comb
        return gx_routed, None, dx_sh, dw_fc2, dw_sh_up, dw_sh_dn, None, None, None, None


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
        if shared_fn is not None and self._can_fused_ep_dispatch(flat, experts, input_dtype):
            out, recv_w, handle = self._run_fused_ep_dispatch(flat, experts, weights, input_dtype)
            scope = active_recompute_scope()
            se = getattr(self, "shared_experts", None)
            if (
                se is not None
                and type(getattr(se, "act_fn", None)).__name__ == "ReLUSquaredActivation"
                and _is_plain_bf16_linear(getattr(se, "up_proj", None))
                and _is_plain_bf16_linear(getattr(se, "down_proj", None))
                and _is_plain_bf16_linear(self.fc2_latent_proj)
                and (se.up_proj.out_features & 7) == 0
                and not se._forward_pre_hooks
                and not se._forward_hooks
            ):
                use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
                cslot = scope.slot(self, "combine_sh") if use_slot else None
                y_flat = _EPNemotronCombineSharedOverlapFn.apply(
                    out,
                    recv_w,
                    flat,
                    self.fc2_latent_proj.weight,
                    se.up_proj.weight,
                    se.down_proj.weight,
                    self,
                    handle,
                    cslot,
                    bool(scope is not None and scope.is_recompute),
                )
                return y_flat.view(*orig_shape)
            slot = scope.slot(self, "combine") if scope is not None else None
            if scope is not None and scope.is_recompute:
                combined = ReplayCombineFunction.apply(out, recv_w, handle, self.dispatcher, slot["combined"])
                shared = shared_fn()
            else:
                out_c = out.detach().contiguous()
                rw_c = recv_w.to(dtype=torch.float32).contiguous()
                combined_raw, evt = self.dispatcher.backend.combine_forward_async(out_c, rw_c, handle)
                try:
                    shared = shared_fn()
                finally:
                    if evt is not None:
                        evt.current_stream_wait()
                if evt is not None:
                    combined_raw.record_stream(torch.cuda.current_stream(combined_raw.device))
                del out_c, rw_c
                if slot is not None:
                    slot["combined"] = combined_raw.detach()
                combined = ReplayCombineFunction.apply(out, recv_w, handle, self.dispatcher, combined_raw)
            use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
            if use_slot and _is_plain_bf16_linear(self.fc2_latent_proj):
                routed = sm90_replay_linear(
                    combined, self.fc2_latent_proj.weight, scope.slot(self, "fc2_latent"), scope.is_recompute
                )
            else:
                routed = self.fc2_latent_proj(combined)
            return routed.view(*orig_shape) + shared
        return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)

    def _can_fused_ep_dispatch(self, flat: torch.Tensor, experts: torch.Tensor, input_dtype: torch.dtype) -> bool:
        return (
            self.ep_size > 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_adapters_enabled
            and getattr(self, "_use_sm90_relu2", False)
            and input_dtype == torch.bfloat16
            and flat.is_cuda
            and _sm90_ready(flat)
            and self.experts_per_rank <= 256
            and experts.shape[1] <= 32
            and (self.up_proj.shape[-1] & 7) == 0
            and (self.down_proj.shape[-1] & 7) == 0
        )

    def _run_fused_ep_dispatch(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ):
        scope = active_recompute_scope()
        use_slot = scope is not None and (scope.is_recompute or scope.grad_enabled)
        if use_slot and _is_plain_bf16_linear(self.fc1_latent_proj):
            latent = sm90_replay_linear(
                flat, self.fc1_latent_proj.weight, scope.slot(self, "fc1_latent"), scope.is_recompute
            )
        else:
            latent = self.fc1_latent_proj(flat)
        self._warm_expert_kernels(latent.device, input_dtype, latent.shape[-1], experts.shape[1])
        self._record_expert_load(experts)
        if self._capture_routing:
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))
        latent = self._rank_uniform_dispatch_input(latent, weights)
        return _EPNemotronFusedDispatchComputeFn.apply(latent, experts, weights, self.up_proj, self.down_proj, self)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if self._can_fused_ep_dispatch(flat, experts, input_dtype):
            out, recv_w, handle = self._run_fused_ep_dispatch(flat, experts, weights, input_dtype)
            return self.fc2_latent_proj(self.dispatcher.combine(out, recv_w, handle, owner=self))
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
