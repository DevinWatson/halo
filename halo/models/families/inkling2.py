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

import halo.kernels.inkling2_sm90_ptx_flash as _ink2_ptx
from halo.kernels.sm90_ptx_norms_and_loss import get_core_ptx_ext, is_sharded_or_partial_dtensor, ptx_rmsnorm
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import (
    CheckpointSkipBudget,
    active_recompute_scope,
    patch_layer_forward,
    register_checkpoint_skip_budget,
)
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_ink2_ptx.register_recompute_scope_getter(active_recompute_scope)

# Inkling-2-Mini's per-token costs, calibrated from the reference row's LoRA SFT peak memory on one H100 with Hopper
# fused kernels: full un-checkpointed forwards (48 layer calls) add ~10.4 MiB/token (60.1 and 70.5 GiB at 1k and 2k
# tokens above ~49.7 GiB static), while checkpointed forwards stay well under 2.9 MiB/token (70.1 GiB at 8k, 72.9 GiB
# at 16k). Splitting 2.9 + 8.0 MiB/token with a 6 GiB reserve lets 1k/2k skip all 48 calls, 4k and 6k skip their
# leading prefix within ~75.5 GiB, and 8k/16k keep full checkpointing.
CHECKPOINTED_BYTES_PER_TOKEN = int(2.9 * 2**20)
UNCHECKPOINTED_EXTRA_BYTES_PER_TOKEN = int(8.0 * 2**20)
RESERVE_BYTES = 6 * 2**30
register_checkpoint_skip_budget(
    ("inkling2_loop", "inkling2_loop_text"),
    CheckpointSkipBudget(CHECKPOINTED_BYTES_PER_TOKEN, UNCHECKPOINTED_EXTRA_BYTES_PER_TOKEN, RESERVE_BYTES),
)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
_PTX_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BF_FP32 = (torch.bfloat16, torch.float32)


def _norm_eps(norm: nn.Module) -> float:
    if (eps := getattr(norm, "_ink2_eps", None)) is None:
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        norm._ink2_eps = eps
    return eps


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


def _ptx_ready(t: torch.Tensor) -> bool:
    return t.is_cuda and _ink2_ptx.is_hopper_cuda(t.device) and _ink2_ptx.get_inkling2_sm90_ext() is not None


def _fp32_cached(mod: nn.Module, key: str, t: torch.Tensor | None) -> torch.Tensor | None:
    return t if (t is None or t.requires_grad) else _ink2_ptx.cast_cached(mod, key, t, torch.float32)


def _try_block_attn_residual_ptx(
    mod: nn.Module, block_states: torch.Tensor, partial_block_states: torch.Tensor, q_key: str, idx: int | None = None
) -> torch.Tensor | None:
    query = mod.query
    if not (block_states.is_cuda and _ptx_ready(partial_block_states) and query.dtype in _PTX_FLOAT_DTYPES):
        return None
    norm = mod._modules["norm"]
    nw = _fp32_cached(mod, "bnw", getattr(norm, "weight", None))
    q = _fp32_cached(mod, q_key, query)
    return _ink2_ptx.block_attn_residual_ptx(
        block_states, partial_block_states, q[idx] if idx is not None else q, eps=_norm_eps(norm), norm_weight=nw
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states; routes through PTX BlockAttnResidual on Hopper CUDA."""
    if (out := _try_block_attn_residual_ptx(self, block_states, partial_block_states, "bq")) is not None:
        return out.unbind(-2)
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
    mods = self._modules
    norm = mods["norm"]
    if (meta := getattr(norm, "_ink2_mg_norm", None)) is None:
        ok_n = "RMSNorm" in type(norm).__name__ and getattr(norm, "offset", 0.0) == 0.0
        meta = (ok_n, _norm_eps(norm), getattr(norm, "with_scale", True))
        norm._ink2_mg_norm = meta
    ok_n, eps, with_scale = meta
    if ok_n and message.is_cuda and _ptx_ready(hidden_states):
        nw = _fp32_cached(self, "mnw", getattr(norm, "weight", None) if with_scale else None)
        dp, fgp, mgp = mods["down_proj"], mods["forget_gate_proj"], mods["message_gate_proj"]
        if (
            out := _ink2_ptx.ink2_fused_message_gate_ptx(self, hidden_states, message, nw, eps, dp, fgp, mgp)
        ) is not None:
            return out
        if (
            gate_in := _ink2_ptx.ink2_dual_rmsnorm_concat_ptx(hidden_states, message, nw, eps, dp.weight.dtype)
        ) is not None:
            down = _ink2_ptx.ink2_frozen_linear_replay_ptx(dp, gate_in)
            if (
                out := _ink2_ptx.ink2_fused_message_gate_proj_combine_ptx(hidden_states, message, down, fgp, mgp)
            ) is not None:
                return out
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([norm(hidden_states), norm(message)], dim=-1)
    dp = mods["down_proj"]
    gate_hidden_states = dp(gate_hidden_states.to(dp.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(mods["forget_gate_proj"], gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(mods["message_gate_proj"], gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: looped layer queries attend over previous pass's block states via Hopper PTX."""
    if (
        out := _try_block_attn_residual_ptx(self, block_states, partial_block_states, "mq", loop_layer_idx)
    ) is not None:
        return out
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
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
        mods = self._modules
        relative_states = mods["linear"](hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = mods["norm"](relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        proj = self.proj
        pb = (relative_states @ proj).transpose(1, 2)
        if pb.is_cuda and pb.dtype == torch.bfloat16 and torch.is_grad_enabled() and not proj.requires_grad:
            pb._ink2_rel_compact = (relative_states, proj)
        return pb

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if (fast := getattr(self, "_ink2_layer_fast", None)) is None:
            attention = self.self_attn
            fast = (
                attention.relative_position_bias,
                attention.config,
                attention.k_proj.sconv,
                attention.v_proj.sconv,
                self.post_attention_convolution,
                self.post_mlp_convolution,
            )
            self._ink2_layer_fast = fast
        rpb, attn_cfg, c0, c1, c2, c3 = fast
        rpb.emits_compact_logits = attn_cfg._attn_implementation == INKLING2_RELATIVE_FLEX
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        c0.document_positions = c1.document_positions = c2.document_positions = c3.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            c0.document_positions = c1.document_positions = c2.document_positions = c3.document_positions = None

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
        if cache is None and conv_mask is None and hidden_states.dtype == torch.bfloat16:
            sh = hidden_states.shape
            c = self._modules["conv1d"]
            w, b = c.weight, c.bias
            if (
                1 <= self.conv_kernel_size <= 4
                and (sh[-1] & 7) == 0
                and sh[0] * ((sh[1] + 31) >> 5) <= 65535
                and w.dtype == torch.bfloat16
                and (b is None or b.dtype == torch.bfloat16)
                and _ptx_ready(hidden_states)
            ):
                return _ink2_ptx.ink2_fused_short_conv_ptx(hidden_states, w, b, _conv_positions(self, hidden_states))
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
        if cache is None and conv_mask is None and hidden_states.dtype == torch.bfloat16:
            k = self.conv_kernel_size
            sw_p = self.static_weight
            if 1 <= k <= 4 and sw_p.shape == (k, hidden_states.shape[-1]) and _ptx_ready(hidden_states):
                dw = self._modules["weight_proj"](dynamic_input)
                sw = _fp32_cached(self, "dsw", sw_p)
                if (
                    out := _ink2_ptx.ink2_dynamic_short_conv_ptx(
                        hidden_states, sw, dw, self.num_heads, _conv_positions(self, hidden_states)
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


def _ok_close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a.float(), b.float(), rtol=2e-2, atol=2e-2)


def _check_fwd_bwd_parity(
    y_up: torch.Tensor,
    y_ptx: torch.Tensor | None,
    in_up: tuple[torch.Tensor, ...],
    in_ptx: tuple[torch.Tensor, ...],
) -> bool:
    if y_ptx is None or not _ok_close(y_up, y_ptx):
        return False
    g = torch.randn_like(y_up)
    g1 = torch.autograd.grad((y_up * g).sum(), in_up)
    g2 = torch.autograd.grad((y_ptx * g).sum(), in_ptx)
    return all(_ok_close(a, b) for a, b in zip(g1, g2, strict=True))


def _probe_l2_clip(mod: nn.Module, upstream, x: torch.Tensor, args: tuple, kwargs: dict):
    # The probe's random draws must not advance the generator the training run uses.
    with torch.random.fork_rng(devices=[x.device]):
        if any(p.requires_grad for p in mod.parameters()):
            return False
        pos_in = args[0] if args else kwargs.get("position_ids")
        pdt = pos_in.dtype if isinstance(pos_in, torch.Tensor) else torch.long
        if x.ndim == 4 and isinstance(pos_in, torch.Tensor) and pos_in.shape[-1] in (x.shape[1], x.shape[2]):
            s_ax = 1 if x.shape[1] == pos_in.shape[-1] else 2
        else:
            s_ax = 1 if (x.ndim == 3 or x.shape[1] >= x.shape[2]) else 2
        hi, h_ax, dim = (s_ax == 1), (2 if s_ax == 1 else 1), x.shape[-1]
        w_raw = getattr(mod, "scale", None)
        w2 = (
            w_raw.detach().float().contiguous().reshape(x.shape[h_ax], dim)
            if isinstance(w_raw, torch.Tensor) and x.ndim == 4 and w_raw.numel() == x.shape[h_ax] * dim
            else None
        )
        wv = (w2.view(1, 1, -1, dim) if hi else w2.view(1, -1, 1, dim)) if w2 is not None else None

        def mk(sl: int) -> tuple[int, ...]:
            return tuple(1 if i == 0 else (sl if i == s_ax else d) for i, d in enumerate(x.shape))

        def call(t: torch.Tensor, p: torch.Tensor | None) -> torch.Tensor:
            kw = {**kwargs, "position_ids": p} if not args and "position_ids" in kwargs else kwargs
            return upstream(mod, t, *((p,) if args else ()), **kw)

        p0 = torch.zeros((1, 1), device=x.device, dtype=pdt) if pos_in is not None else None
        sm = torch.full(mk(1), 0.25 / math.sqrt(dim), device=x.device, dtype=x.dtype)
        big = torch.full(mk(1), 1.0e4 / math.sqrt(dim), device=x.device, dtype=x.dtype)
        with torch.no_grad():
            ysm, ybg = call(sm, p0), call(big, p0)
        if ysm.dtype != x.dtype or ybg.dtype != x.dtype:
            return False
        ref_sm = (sm.float() * wv) if wv is not None else sm.float()
        sc = float((ysm.float() * ref_sm).sum() / ref_sm.pow(2).sum().clamp(min=1e-12))
        if not (0.01 < abs(sc) < 100.0):
            return False
        bn = ybg.float().norm(dim=-1)
        thr2 = float((bn / abs(sc)).median().item())
        cands = (
            [(0, thr2, 1.0)]
            if w2 is None
            else [
                (1, float((bn / (abs(sc) * (wv / math.sqrt(dim)).norm(dim=-1)).clamp(min=1e-9)).median()), 1.0),
                (2, thr2, max(float(w2.pow(2).mean().sqrt()), 0.1)),
            ]
        )
        p4 = torch.tensor([[0, 1, 4095, 8191]], device=x.device, dtype=pdt) if pos_in is not None else None
        sc4 = torch.tensor([0.5, 0.9, 1.5, 3.0], device=x.device).view(*(4 if i == s_ax else 1 for i in range(x.ndim)))
        for mode, thr, wrms in cands:
            if not (0.5 < thr < 5.0e3):
                continue
            with torch.enable_grad():
                b = torch.randn(mk(4), device=x.device, dtype=torch.float32)
                b = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                t1 = (b * (sc4 * (thr / wrms))).to(x.dtype).detach().requires_grad_(True)
                t2 = t1.detach().clone().requires_grad_(True)
                y_up, y_ptx = call(t1, p4), _ink2_ptx.ink2_l2_clip_ptx(t2, thr, sc, w2, hi, mode)
                if not _check_fwd_bwd_parity(y_up, y_ptx, (t1,), (t2,)):
                    continue
            nf = int(getattr(mod, "n_floor", getattr(mod, "log_scaling_n_floor", 0)) or 0)
            if p4 is not None and nf == 0:
                ph = torch.tensor([[0, 1, 16384, 32768]], device=x.device, dtype=pdt)
                with torch.no_grad():
                    if (call(t1.detach(), ph).float() - y_up.detach().float()).abs().max().item() > 1e-3:
                        nf = 8192
            return (thr, sc, nf, mode, hi)
        return False


def _l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.dtype in _BF_FP32 and len(args) <= 1:
            if (probe := getattr(self, "_ink2_l2clip_probe", None)) is None:
                with _ink2_ptx.suppress_replay():
                    probe = self._ink2_l2clip_probe = _probe_l2_clip(self, upstream, hidden_states, args, kwargs)
            if probe:
                thr, sc, nf, mode, hi = probe
                if nf == 0:
                    wf = _ink2_ptx.cast_cached(self, "l2s", self.scale, torch.float32) if mode > 0 else None
                    if (out := _ink2_ptx.ink2_l2_clip_ptx(hidden_states, thr, sc, wf, hi, mode)) is not None:
                        return out
        return upstream(self, hidden_states, *args, **kwargs)

    return forward


def _probe_gated_o_proj(mod: nn.Module, upstream, a0: torch.Tensor, a1: torch.Tensor, kw_k: str | None):
    with torch.random.fork_rng(devices=[a0.device]):
        gp, lin = getattr(mod, "gate_proj", None), getattr(mod, "linear", None)
        gif = getattr(gp, "in_features", None)
        if gp is None or lin is None or not (a0.dtype == torch.bfloat16 == a1.dtype):
            return -1
        for gidx, (a, h) in ((1, (a0, a1)), (0, (a1, a0))):
            if h.shape[-1] != gif or a.shape[:2] != h.shape[:2]:
                continue
            with torch.enable_grad():
                ap = torch.randn((1, 2, *a.shape[2:]), device=a.device, dtype=a.dtype, requires_grad=True)
                hp = torch.randn((1, 2, *h.shape[2:]), device=h.device, dtype=h.dtype, requires_grad=True)
                ap2, hp2 = ap.detach().clone().requires_grad_(True), hp.detach().clone().requires_grad_(True)
                x0, x1 = (hp, ap) if gidx == 0 else (ap, hp)
                y_up = upstream(mod, x0, **{kw_k: x1}) if kw_k else upstream(mod, x0, x1)
                g = gp(hp2)
                gated = _ink2_ptx.ink2_sig_gate_mul_ptx(ap2, g) if g.numel() == ap2.numel() else None
                y_ptx = lin(gated) if gated is not None else None
                if _check_fwd_bwd_parity(y_up, y_ptx, (ap, hp), (ap2, hp2)):
                    return gidx
        return -1


def _gated_o_proj_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs) -> torch.Tensor:
        if not kwargs and len(args) == 2:
            a0, a1 = args
            kw_k = None
        elif len(args) == 1 and len(kwargs) == 1:
            kw_k = next(iter(kwargs))
            a0, a1 = args[0], kwargs[kw_k]
        else:
            return upstream(self, *args, **kwargs)
        if (
            isinstance(a0, torch.Tensor)
            and isinstance(a1, torch.Tensor)
            and a0.is_cuda
            and a0.dtype == torch.bfloat16 == a1.dtype
        ):
            if (gidx := getattr(self, "_ink2_gated_o_probe", None)) is None:
                with _ink2_ptx.suppress_replay():
                    gidx = self._ink2_gated_o_probe = _probe_gated_o_proj(self, upstream, a0, a1, kw_k)
            if gidx in (0, 1):
                a, h = (a1, a0) if gidx == 0 else (a0, a1)
                mods = self._modules
                if (gated := _ink2_ptx.ink2_sig_gate_mul_ptx(a, mods["gate_proj"](h))) is not None:
                    return mods["linear"](gated)
        return upstream(self, *args, **kwargs)

    return forward


def _unweighted_rmsnorm_forward(upstream):
    """Route Inkling 2's unweighted RMSNorm through Hopper PTX RMSNorm on CUDA."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in _PTX_FLOAT_DTYPES
            and not is_sharded_or_partial_dtensor(hidden_states)
        ):
            if (eps := getattr(self, "_ink2_eps", None)) is None:
                raw = getattr(self, "variance_epsilon", getattr(self, "eps", None))
                eps = self._ink2_eps = float(raw) if raw is not None else False
            if eps is not False and get_core_ptx_ext() is not None:
                return ptx_rmsnorm(hidden_states, None, eps, weight_offset=0.0, mul_in_fp32=True)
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
    if isinstance((go := getattr(modeling, f"{prefix}GatedOutputProjection", None)), type) and issubclass(
        go, nn.Module
    ):
        patch_layer_forward(go, _gated_o_proj_forward(go.forward))


def warm_inkling2_extension(model: nn.Module) -> None:
    """Builds the Hopper kernel extension at load, so it never compiles mid-run; any other model is left alone."""
    if model_type_matches(getattr(model, "config", None), "inkling2"):
        _ink2_ptx.get_inkling2_sm90_ext()


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(warm_inkling2_extension)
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
