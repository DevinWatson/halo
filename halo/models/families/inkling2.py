"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.inkling2_sm90_ptx_flash import (
    _is_hopper_cuda,
    block_attn_residual_ptx,
    get_inkling2_sm90_ext,
    ink2_dual_rmsnorm_concat_ptx,
    ink2_dynamic_short_conv_ptx,
    ink2_fused_message_gate_proj_combine_ptx,
    ink2_fused_short_conv_ptx,
    ink2_l2_clip_ptx,
)
from halo.kernels.sm90_ptx_norms_and_loss import (
    _is_sharded_or_partial_dtensor,
    get_core_ptx_ext,
    ptx_rmsnorm,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states; routes through PTX BlockAttnResidual on Hopper CUDA."""
    if (
        block_states.is_cuda
        and partial_block_states.is_cuda
        and self.query.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _is_hopper_cuda(partial_block_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        eps = float(getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6)))
        return block_attn_residual_ptx(
            block_states, partial_block_states, self.query, eps=eps, norm_weight=getattr(self.norm, "weight", None)
        ).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message`` with fused Hopper PTX dual-RMSNorm & combine."""
    ok_n = "RMSNorm" in type(self.norm).__name__ and getattr(self.norm, "offset", 0.0) == 0.0
    if (
        ok_n
        and hidden_states.is_cuda
        and message.is_cuda
        and _is_hopper_cuda(hidden_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        eps = float(getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6)))
        nw = getattr(self.norm, "weight", None) if getattr(self.norm, "with_scale", True) else None
        gate_in = ink2_dual_rmsnorm_concat_ptx(hidden_states, message, nw, eps, self.down_proj.weight.dtype)
        if gate_in is not None:
            gh = self.down_proj(gate_in)
            out = ink2_fused_message_gate_proj_combine_ptx(
                hidden_states, message, gh, self.forget_gate_proj, self.message_gate_proj
            )
            if out is not None:
                return out
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: looped layer queries attend over previous pass's block states via Hopper PTX."""
    q_raw = self.query[loop_layer_idx]
    if (
        block_states.is_cuda
        and partial_block_states.is_cuda
        and q_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _is_hopper_cuda(partial_block_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        eps = float(getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6)))
        return block_attn_residual_ptx(
            block_states, partial_block_states, q_raw, eps=eps, norm_weight=getattr(self.norm, "weight", None)
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = q_raw.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        pb = (relative_states @ self.proj).transpose(1, 2)
        if pb.is_cuda and pb.dtype == torch.bfloat16 and torch.is_grad_enabled() and not self.proj.requires_grad:
            pb._ink2_rel_compact = (relative_states, self.proj)
        return pb

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _conv_positions(conv, hidden_states: torch.Tensor) -> torch.Tensor | None:
    pos = getattr(conv, "document_positions", None)
    if pos is None or pos.dim() != 2:
        return None
    if pos.shape[0] != hidden_states.shape[0]:
        return None if (pos.shape[0] == 1 and not _has_restart(pos)) else pos.expand(hidden_states.shape[0], -1)
    return pos


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less cross-document taps; on Hopper BF16 routes through PTX."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        ok_b = self.conv1d.bias is None or self.conv1d.bias.dtype == torch.bfloat16
        ok_x = cache is None and conv_mask is None and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        if (
            ok_x
            and 1 <= self.conv_kernel_size <= 4
            and (hidden_states.shape[-1] % 8) == 0
            and self.conv1d.weight.dtype == torch.bfloat16
            and ok_b
            and _is_hopper_cuda(hidden_states.device)
            and get_inkling2_sm90_ext() is not None
        ):
            return ink2_fused_short_conv_ptx(
                hidden_states, self.conv1d.weight, self.conv1d.bias, _conv_positions(self, hidden_states)
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        ok = (
            cache is None
            and conv_mask is None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and 1 <= self.conv_kernel_size <= 4
            and self.static_weight.shape == (self.conv_kernel_size, hidden_states.shape[-1])
        )
        if ok and _is_hopper_cuda(hidden_states.device) and get_inkling2_sm90_ext() is not None:
            dw = self.weight_proj(dynamic_input)
            if (
                out := ink2_dynamic_short_conv_ptx(
                    hidden_states, self.static_weight, dw, self.num_heads, _conv_positions(self, hidden_states)
                )
            ) is not None:
                return out
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _probe_l2_clip(mod: nn.Module, upstream, x: torch.Tensor, args: tuple, kwargs: dict):
    try:
        D, pos_in = x.shape[-1], (args[0] if args else kwargs.get("position_ids"))
        pdt = pos_in.dtype if isinstance(pos_in, torch.Tensor) else torch.long

        def call(t, p):
            kw = {**kwargs, "position_ids": p} if (not args and "position_ids" in kwargs) else kwargs
            return upstream(mod, t, *((p,) if args else ()), **kw)

        big = torch.zeros((1, 1, 1, D) if x.ndim == 4 else (1, 1, D), device=x.device, dtype=x.dtype)
        big[..., 0] = 1.0e4
        p0 = torch.zeros((1, 1), device=x.device, dtype=pdt) if pos_in is not None else None
        with torch.no_grad():
            thr = float(call(big, p0).float().norm(dim=-1).max().item())
        if not (0.5 < thr < 5.0e3):
            return False
        tsh = (1, 4, 4, D) if x.ndim == 4 else (1, 4, D)
        p4 = torch.tensor([[0, 1, 4095, 8191]], device=x.device, dtype=pdt) if pos_in is not None else None
        with torch.enable_grad():
            b = torch.randn(tsh, device=x.device, dtype=torch.float32)
            b = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sc = torch.tensor([0.5, 0.9, 1.5, 3.0], device=x.device).view((1, 4, 1, 1) if x.ndim == 4 else (1, 4, 1))
            t1 = (b * (sc * thr)).to(x.dtype).detach().requires_grad_(True)
            t2, g = t1.detach().clone().requires_grad_(True), torch.randn_like(t1)
            y_up, y_ptx = call(t1, p4), ink2_l2_clip_ptx(t2, thr)
            if y_ptx is None or not torch.allclose(y_up.float(), y_ptx.float(), rtol=2e-2, atol=2e-2):
                return False
            (y_up * g).sum().backward()
            (y_ptx * g).sum().backward()
            if not torch.allclose(t1.grad.float(), t2.grad.float(), rtol=2e-2, atol=2e-2):
                return False
        nf = int(getattr(mod, "n_floor", getattr(mod, "log_scaling_n_floor", 0)) or 0)
        if p4 is not None and nf == 0:
            ph = torch.tensor([[0, 1, 16384, 32768]], device=x.device, dtype=pdt)
            with torch.no_grad():
                if (call(t1.detach(), ph).float() - y_up.detach().float()).abs().max().item() > 1e-3:
                    nf = 8192
        return (thr, nf)
    except Exception:
        return False


def _l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float32) and len(args) <= 1:
            if (probe := getattr(self, "_ink2_l2clip_probe", None)) is None:
                probe = self._ink2_l2clip_probe = _probe_l2_clip(self, upstream, hidden_states, args, kwargs)
            if (
                probe
                and (probe[1] == 0 or max(hidden_states.shape[1:-1], default=0) <= probe[1])
                and (out := ink2_l2_clip_ptx(hidden_states, probe[0])) is not None
            ):
                return out
        return upstream(self, hidden_states, *args, **kwargs)

    return forward


def _unweighted_rmsnorm_forward(upstream):
    """Route Inkling 2's unweighted RMSNorm through Hopper PTX RMSNorm on CUDA."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not _is_sharded_or_partial_dtensor(hidden_states)
        ):
            eps = getattr(self, "variance_epsilon", getattr(self, "eps", None))
            if eps is not None and get_core_ptx_ext() is not None:
                return ptx_rmsnorm(hidden_states, None, float(eps), weight_offset=0.0, mul_in_fp32=True)
        return upstream(self, hidden_states)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    unweighted_cls = getattr(modeling, f"{prefix}UnweightedRMSNorm", None)
    if isinstance(unweighted_cls, type) and tuple(inspect.signature(unweighted_cls.forward).parameters) == (
        "self",
        "hidden_states",
    ):
        patch_layer_forward(unweighted_cls, _unweighted_rmsnorm_forward(unweighted_cls.forward))
    for nm in dir(modeling):
        if "L2Clip" in nm and isinstance((lc := getattr(modeling, nm, None)), type) and issubclass(lc, nn.Module):
            patch_layer_forward(lc, _l2_clip_forward(lc.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
