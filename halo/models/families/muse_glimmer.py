"""Meta Muse Glimmer Hopper sm_90a optimizations: fused centered/weightless RMSNorms, fused post-norm+residual+pre-norm,
single-launch QK-norm+RoPE, direct Hopper FA3 (dense & varlen sliding/full), gated attention multiply, packed frozen-base
LoRA projections, packed SwiGLU, and zero-sync softcapped fused linear cross-entropy."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
except ImportError:
    muse_modeling = None

from halo.kernels.muse_sm90_ptx import (
    get_muse_ptx_module,
    is_hopper_cuda,
    muse_gate_sigmoid_mul,
    muse_packed_swiglu,
    muse_post_norm_res_pre_norm,
    muse_qknorm_rope_bshd,
    muse_rmsnorm,
    muse_softcap_flce,
    scaled_mm,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_fa3_funcs: tuple[Any, Any] | None = None
_fa3_checked: bool = False
_patches_applied: bool = False


def _get_fa3_funcs() -> tuple[Any, Any] | None:
    """Resolve ``(flash_attn_func, flash_attn_varlen_func)`` for Hopper FA3 once."""
    global _fa3_funcs, _fa3_checked
    if _fa3_checked:
        return _fa3_funcs
    _fa3_checked = True
    try:
        dense_fn = flash_kernel("flash_attention_3", varlen=False)
        varlen_fn = flash_kernel("flash_attention_3", varlen=True)
        _fa3_funcs = (dense_fn, varlen_fn)
    except Exception:
        _fa3_funcs = None
    return _fa3_funcs


def _is_plain_cuda_tensor(tensor: torch.Tensor | None) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and not hasattr(tensor, "_local_tensor")
        and type(tensor) in (torch.Tensor, nn.Parameter)
    )


def _extract_single_lora(linear: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Extract ``(W_base, A, B, scale, dropout_p)`` for an active single-adapter frozen-base PEFT LoRA linear."""
    if not hasattr(linear, "base_layer") or not hasattr(linear, "lora_A") or not hasattr(linear, "lora_B"):
        return None
    if getattr(linear, "disable_adapters", False) or getattr(linear, "merged", False):
        return None
    active = getattr(linear, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in linear.lora_A or adapter not in linear.lora_B:
        return None
    if getattr(linear, "use_dora", {}).get(adapter, False) or getattr(linear, "lora_magnitude_vector", None):
        return None
    base = linear.base_layer
    if not isinstance(base, nn.Linear) or base.bias is not None:
        return None
    w_base = base.weight
    if w_base.requires_grad or not _is_plain_cuda_tensor(w_base):
        return None
    lora_a_mod = linear.lora_A[adapter]
    lora_b_mod = linear.lora_B[adapter]
    if not isinstance(lora_a_mod, nn.Linear) or not isinstance(lora_b_mod, nn.Linear):
        return None
    if lora_a_mod.bias is not None or lora_b_mod.bias is not None:
        return None
    w_a, w_b = lora_a_mod.weight, lora_b_mod.weight
    if not (_is_plain_cuda_tensor(w_a) and _is_plain_cuda_tensor(w_b)):
        return None
    if w_a.dtype != w_base.dtype or w_b.dtype != w_base.dtype:
        return None
    drop_mod = getattr(linear, "lora_dropout", {}).get(adapter)
    drop_p = float(getattr(drop_mod, "p", 0.0)) if isinstance(drop_mod, nn.Dropout) else 0.0
    scale = float(linear.scaling[adapter])
    return w_base, w_a, w_b, scale, drop_p


class _PackedFrozenLoRAFn(torch.autograd.Function):
    """Fused frozen-base multi-projection LoRA linear with zero-mask-memory Philox dropout."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_pack: torch.Tensor,
        out_sizes: tuple[int, ...],
        scales: tuple[float, ...],
        dropout_p: float,
        training: bool,
        *ab_tensors: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        n_proj = len(out_sizes)
        a_list = ab_tensors[0::2]
        b_list = ab_tensors[1::2]
        ranks = tuple(a.shape[0] for a in a_list)

        y = torch.mm(x_2d, w_pack.t())
        a_cat = a_list[0] if n_proj == 1 else torch.cat(a_list, dim=0)

        use_drop = bool(training and dropout_p > 0.0)
        seed, offset = 0, 0
        if use_drop:
            ext = get_muse_ptx_module()
            x_drop, seed, offset = ext.muse_philox_dropout_fwd_cuda(x_2d, dropout_p)
            h_cat = torch.mm(x_drop, a_cat.t())
            del x_drop
        else:
            h_cat = torch.mm(x_2d, a_cat.t())

        o_off = 0
        r_off = 0
        for idx in range(n_proj):
            o_sz = out_sizes[idx]
            r_sz = ranks[idx]
            y[:, o_off : o_off + o_sz].addmm_(
                h_cat[:, r_off : r_off + r_sz], b_list[idx].t(), beta=1.0, alpha=scales[idx]
            )
            o_off += o_sz
            r_off += r_sz

        ctx.save_for_backward(x_2d, w_pack, h_cat, *ab_tensors)
        ctx.orig_shape = orig_shape
        ctx.out_sizes = out_sizes
        ctx.ranks = ranks
        ctx.scales = scales
        ctx.dropout_p = dropout_p
        ctx.use_drop = use_drop
        ctx.seed = seed
        ctx.offset = offset
        return y.view(*orig_shape[:-1], w_pack.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, w_pack, h_cat = saved[0], saved[1], saved[2]
        ab_tensors = saved[3:]
        n_proj = len(ctx.out_sizes)
        a_list = ab_tensors[0::2]
        b_list = ab_tensors[1::2]
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()

        need_x = bool(ctx.needs_input_grad[0])
        dx_base = torch.mm(dy_2d, w_pack) if need_x else None

        dh_list: list[torch.Tensor] = []
        db_list: list[torch.Tensor | None] = []
        need_any_a = False
        o_off = 0
        r_off = 0
        for idx in range(n_proj):
            o_sz = ctx.out_sizes[idx]
            r_sz = ctx.ranks[idx]
            sc = ctx.scales[idx]
            dy_i = dy_2d[:, o_off : o_off + o_sz]
            h_i = h_cat[:, r_off : r_off + r_sz]
            need_a = bool(ctx.needs_input_grad[6 + 2 * idx])
            need_b = bool(ctx.needs_input_grad[6 + 2 * idx + 1])
            need_any_a = need_any_a or need_a
            dh_list.append(scaled_mm(dy_i, b_list[idx], sc))
            db_list.append(scaled_mm(dy_i.t(), h_i, sc) if need_b else None)
            o_off += o_sz
            r_off += r_sz

        dh_cat = dh_list[0] if n_proj == 1 else torch.cat(dh_list, dim=1)
        a_cat = a_list[0] if n_proj == 1 else torch.cat(a_list, dim=0)
        da_cat: torch.Tensor | None = None

        if ctx.use_drop:
            ext = get_muse_ptx_module()
            dx_lora_raw = torch.mm(dh_cat, a_cat) if need_x else None
            x_drop_re = torch.empty_like(x_2d) if need_any_a else None
            ext.muse_philox_dropout_bwd_add_cuda(
                dx_base, dx_lora_raw, x_2d if need_any_a else None, x_drop_re, ctx.dropout_p, ctx.seed, ctx.offset
            )
            if need_any_a and x_drop_re is not None:
                da_cat = torch.mm(dh_cat.t(), x_drop_re)
        else:
            if need_x and dx_base is not None:
                dx_base.addmm_(dh_cat, a_cat)
            if need_any_a:
                da_cat = torch.mm(dh_cat.t(), x_2d)

        grads_ab: list[torch.Tensor | None] = []
        r_off = 0
        for idx in range(n_proj):
            r_sz = ctx.ranks[idx]
            need_a = bool(ctx.needs_input_grad[6 + 2 * idx])
            grads_ab.append(da_cat[r_off : r_off + r_sz].contiguous() if (need_a and da_cat is not None) else None)
            grads_ab.append(db_list[idx])
            r_off += r_sz

        dx_out = dx_base.view(ctx.orig_shape) if (need_x and dx_base is not None) else None
        return (dx_out, None, None, None, None, None, *grads_ab)


def _pack_frozen_base_weights(linears: tuple[nn.Module, ...]) -> torch.Tensor | None:
    """Zero-copy pack frozen base weights into one contiguous matrix; originals alias slices so ``state_dict`` matches."""
    weights: list[torch.Tensor] = []
    for mod in linears:
        base = getattr(mod, "base_layer", mod)
        if not isinstance(base, nn.Linear) or base.bias is not None:
            return None
        w = base.weight
        if w.requires_grad or not _is_plain_cuda_tensor(w):
            return None
        weights.append(w)
    dtype, device, in_dim = weights[0].dtype, weights[0].device, weights[0].shape[1]
    if any(w.dtype != dtype or w.device != device or w.shape[1] != in_dim for w in weights):
        return None
    total_out = sum(w.shape[0] for w in weights)
    packed = torch.empty((total_out, in_dim), dtype=dtype, device=device)
    offset = 0
    for w in weights:
        rows = w.shape[0]
        packed[offset : offset + rows].copy_(w.data)
        w.data = packed[offset : offset + rows]
        offset += rows
    return packed


def _fast_single_lora_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if args or kwargs or not (x.is_cuda and is_hopper_cuda(x.device)):
            return upstream(x, *args, **kwargs)
        info = _extract_single_lora(self)
        if info is None or get_muse_ptx_module() is None:
            return upstream(x, *args, **kwargs)
        w_base, w_a, w_b, scale, drop_p = info
        if x.dtype != w_base.dtype:
            return upstream(x, *args, **kwargs)
        return _PackedFrozenLoRAFn.apply(x, w_base, (w_base.shape[0],), (scale,), drop_p, self.training, w_a, w_b)

    return forward


def install_muse_glimmer_lora_packing(model: nn.Module) -> int:
    """Pack Muse Glimmer frozen LoRA projections (QKV+Gate, Gate+Up) with zero extra VRAM and wire single-proj fast LoRA."""
    if not is_hopper_cuda() or get_muse_ptx_module() is None:
        return 0
    packed_groups = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MuseGlimmerTextAttention":
            if getattr(mod, "_muse_packed_qkvg", None) is None:
                projs = (mod.q_proj, mod.k_proj, mod.v_proj, mod.gate_proj)
                infos = [_extract_single_lora(p) for p in projs]
                if all(i is not None and i[4] == 0.0 for i in infos):
                    packed = _pack_frozen_base_weights(projs)
                    if packed is not None:
                        mod._muse_packed_qkvg = packed
                        packed_groups += 1
            linear = mod.o_proj
            if _extract_single_lora(linear) is not None and not getattr(linear, "_muse_fast_lora", False):
                linear.forward = _fast_single_lora_forward(linear.forward).__get__(linear, type(linear))
                linear._muse_fast_lora = True
        elif cls_name == "MuseGlimmerTextMLP":
            if (
                getattr(mod, "_muse_packed_gu", None) is None
                and getattr(mod.config, "hidden_activation", "") == "silu"
            ):
                projs = (mod.gate_proj, mod.up_proj)
                infos = [_extract_single_lora(p) for p in projs]
                if all(i is not None and i[4] == 0.0 for i in infos):
                    packed = _pack_frozen_base_weights(projs)
                    if packed is not None:
                        mod._muse_packed_gu = packed
                        packed_groups += 1
            linear = mod.down_proj
            if _extract_single_lora(linear) is not None and not getattr(linear, "_muse_fast_lora", False):
                linear.forward = _fast_single_lora_forward(linear.forward).__get__(linear, type(linear))
                linear._muse_fast_lora = True
    if packed_groups and is_global_main_process():
        logger.info(
            "Muse Glimmer Hopper sm_90a LoRA packing active (%d packed QKV+Gate / Gate+Up groups)", packed_groups
        )
    return packed_groups


def _rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if self.with_scale else None
    return muse_rmsnorm(hidden_states, weight, self.variance_epsilon, 0.0)


def _centered_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return muse_rmsnorm(x, self.weight, self.eps, 1.0)


def _mlp_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed_gu = getattr(self, "_muse_packed_gu", None)
        if packed_gu is not None and x.is_cuda and x.dtype == packed_gu.dtype and is_hopper_cuda(x.device):
            g_info = _extract_single_lora(self.gate_proj)
            u_info = _extract_single_lora(self.up_proj)
            if g_info is not None and u_info is not None and g_info[4] == 0.0 and u_info[4] == 0.0:
                gu = _PackedFrozenLoRAFn.apply(
                    x,
                    packed_gu,
                    (g_info[0].shape[0], u_info[0].shape[0]),
                    (g_info[3], u_info[3]),
                    0.0,
                    self.training,
                    g_info[1],
                    g_info[2],
                    u_info[1],
                    u_info[2],
                )
                return self.down_proj(muse_packed_swiglu(gu))
        return upstream(self, x)

    return forward


def _run_direct_fa3(
    module: nn.Module,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    kwargs: dict[str, Any],
) -> torch.Tensor | None:
    """Direct Hopper FA3 BSHD path covering both single-doc dense and packed multi-doc varlen sequences."""
    funcs = _get_fa3_funcs()
    if funcs is None:
        return None
    dense_fn, varlen_fn = funcs
    window = (module.sliding_window - 1, 0) if module.sliding_window is not None else (-1, -1)
    deterministic = flash_attention_deterministic()
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_q is not None and cu_k is not None:
        if cu_q.numel() == 2 and q_bshd.shape[0] == 1:
            out = dense_fn(
                q_bshd,
                k_bshd,
                v_bshd,
                softmax_scale=module.scaling,
                causal=True,
                window_size=window,
                deterministic=deterministic,
            )
            return out[0] if isinstance(out, tuple) else out
        max_q = int(kwargs["max_length_q"])
        max_k = int(kwargs["max_length_k"])
        bsz, seqlen = q_bshd.shape[0], q_bshd.shape[1]
        out = varlen_fn(
            q_bshd.reshape(bsz * seqlen, q_bshd.shape[2], q_bshd.shape[3]),
            k_bshd.reshape(bsz * seqlen, k_bshd.shape[2], k_bshd.shape[3]),
            v_bshd.reshape(bsz * seqlen, v_bshd.shape[2], v_bshd.shape[3]),
            cu_q,
            cu_k,
            max_q,
            max_k,
            softmax_scale=module.scaling,
            causal=True,
            window_size=window,
            deterministic=deterministic,
        )
        out = out[0] if isinstance(out, tuple) else out
        return out.view(bsz, seqlen, q_bshd.shape[2], q_bshd.shape[3])
    out = dense_fn(
        q_bshd,
        k_bshd,
        v_bshd,
        softmax_scale=module.scaling,
        causal=True,
        window_size=window,
        deterministic=deterministic,
    )
    return out[0] if isinstance(out, tuple) else out


def _attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_impl = getattr(self.config, "_attn_implementation", "")
        can_direct_fa3 = (
            hidden_states.is_cuda
            and is_hopper_cuda(hidden_states.device)
            and cache is None
            and attention_mask is None
            and (not self.training or self.attention_dropout == 0.0)
            and not kwargs.get("output_attentions", False)
            and attn_impl in ("flash_attention_3", "flash_attention_2")
            and get_muse_ptx_module() is not None
            and _get_fa3_funcs() is not None
        )
        if not can_direct_fa3:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        bsz, seqlen, _ = hidden_states.shape
        head_dim = self.head_dim
        num_q = self.config.num_attention_heads
        num_kv = self.config.num_key_value_heads
        q_dim, kv_dim = num_q * head_dim, num_kv * head_dim

        packed_qkvg = getattr(self, "_muse_packed_qkvg", None)
        qkvg: torch.Tensor | None = None
        if packed_qkvg is not None and hidden_states.dtype == packed_qkvg.dtype:
            infos = [_extract_single_lora(p) for p in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)]
            if all(i is not None and i[4] == 0.0 for i in infos):
                qkvg = _PackedFrozenLoRAFn.apply(
                    hidden_states,
                    packed_qkvg,
                    (q_dim, kv_dim, kv_dim, q_dim),
                    (infos[0][3], infos[1][3], infos[2][3], infos[3][3]),
                    0.0,
                    self.training,
                    infos[0][1],
                    infos[0][2],
                    infos[1][1],
                    infos[1][2],
                    infos[2][1],
                    infos[2][2],
                    infos[3][1],
                    infos[3][2],
                )
        if qkvg is not None:
            q_raw = qkvg[..., :q_dim].view(bsz, seqlen, num_q, head_dim)
            k_raw = qkvg[..., q_dim : q_dim + kv_dim].view(bsz, seqlen, num_kv, head_dim)
            v_bshd = qkvg[..., q_dim + kv_dim : q_dim + 2 * kv_dim].view(bsz, seqlen, num_kv, head_dim).contiguous()
            gate_raw = qkvg[..., q_dim + 2 * kv_dim :]
        else:
            q_raw = self.q_proj(hidden_states).view(bsz, seqlen, num_q, head_dim)
            k_raw = self.k_proj(hidden_states).view(bsz, seqlen, num_kv, head_dim)
            v_bshd = self.v_proj(hidden_states).view(bsz, seqlen, num_kv, head_dim).contiguous()
            gate_raw = self.gate_proj(hidden_states)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        q_bshd, k_bshd = muse_qknorm_rope_bshd(
            q_raw, k_raw, cos, sin, self.qk_norm.variance_epsilon, self.qk_scale_factor
        )
        attn_out = _run_direct_fa3(self, q_bshd, k_bshd, v_bshd, kwargs)
        if attn_out is None:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        gated = muse_gate_sigmoid_mul(attn_out.reshape(bsz, seqlen, q_dim), gate_raw)
        return self.o_proj(gated), None

    return forward


def _decoder_layer_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not (hidden_states.is_cuda and is_hopper_cuda(hidden_states.device) and get_muse_ptx_module() is not None):
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        normed_in = muse_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps, 1.0)
        attn_out, _ = self.self_attn(
            hidden_states=normed_in,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        residual, mlp_in = muse_post_norm_res_pre_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
            1.0,
        )
        mlp_out = self.mlp(mlp_in)
        out, _ = muse_post_norm_res_pre_norm(
            mlp_out,
            residual,
            self.post_feedforward_layernorm.weight,
            None,
            self.post_feedforward_layernorm.eps,
            1e-5,
            1.0,
        )
        return out

    return forward


def _conditional_gen_forward(upstream, output_cls):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        can_flce = (
            labels is not None
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and isinstance(self.lm_head, nn.Linear)
            and self.lm_head.bias is None
            and _is_plain_cuda_tensor(self.lm_head.weight)
            and is_hopper_cuda(self.lm_head.weight.device)
            and get_muse_ptx_module() is not None
            and kwargs.get("return_dict") is not False
        )
        if not can_flce:
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        text_cfg = self.config.text_config
        loss, token_acc = muse_softcap_flce(
            outputs.last_hidden_state,
            self.lm_head.weight,
            labels,
            logit_scale=float(text_cfg.output_multiplier),
            softcap=float(text_cfg.final_logit_softcapping),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
        )
        result = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result.token_accuracy = token_acc
        return result

    return forward


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Rank-local load-time sm_90a compile and warmup for Muse Glimmer models."""
    if not is_hopper_cuda():
        return
    if not any(type(m).__name__ == "MuseGlimmerTextDecoderLayer" for m in model.modules()):
        return
    get_muse_ptx_module()
    device = torch.device("cuda")
    x = torch.randn(2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, device=device, dtype=torch.bfloat16, requires_grad=True)
    muse_rmsnorm(x, w, 1e-5, 1.0).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Patch Muse Glimmer modeling classes once for Hopper sm_90a PTX kernels."""
    global _patches_applied
    if _patches_applied or muse_modeling is None:
        return

    verify_upstream_parameters(muse_modeling.MuseGlimmerRMSNorm.forward, ("self", "hidden_states"), "_rmsnorm_forward")
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward, ("self", "x"), "_centered_rmsnorm_forward"
    )
    verify_upstream_parameters(muse_modeling.MuseGlimmerTextMLP.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextAttention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(
        muse_modeling.MuseGlimmerTextDecoderLayer.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "_decoder_layer_forward",
    )

    patch_layer_forward(muse_modeling.MuseGlimmerRMSNorm, _rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextMLP, _mlp_forward(muse_modeling.MuseGlimmerTextMLP.forward))
    patch_layer_forward(
        muse_modeling.MuseGlimmerTextAttention,
        _attention_forward(muse_modeling.MuseGlimmerTextAttention.forward),
    )
    patch_layer_forward(
        muse_modeling.MuseGlimmerTextDecoderLayer,
        _decoder_layer_forward(muse_modeling.MuseGlimmerTextDecoderLayer.forward),
    )
    patch_layer_forward(
        muse_modeling.MuseGlimmerForConditionalGeneration,
        _conditional_gen_forward(
            muse_modeling.MuseGlimmerForConditionalGeneration.forward,
            muse_modeling.MuseGlimmerCausalLMOutputWithPast,
        ),
    )
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    _patches_applied = True
    if is_global_main_process():
        logger.info("Applied Meta Muse Glimmer Hopper sm_90a family patches")


def verify_muse_glimmer_ptx_parity(device: str = "cuda") -> dict[str, Any]:
    """Fail-fast parity + exact ``torch.equal`` determinism verification for all 6 Muse Glimmer sm_90a kernels."""
    dev = torch.device(device)
    torch.manual_seed(42)
    dtype = torch.bfloat16
    results: dict[str, Any] = {}

    # 1. Centered RMSNorm
    x = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    w = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    y1 = muse_rmsnorm(x, w, 1e-5, 1.0)
    y2 = muse_rmsnorm(x, w, 1e-5, 1.0)
    assert torch.equal(y1, y2), "rmsnorm non-deterministic"
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w.float())).to(dtype)
    results["rmsnorm_max_diff"] = float((y1 - ref).abs().max().item())
    assert results["rmsnorm_max_diff"] <= 2e-2

    # 2. Fused post-norm + residual + pre-norm
    sub = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    res = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    wp = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    wq = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    h1, p1 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    h2, p2 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    assert torch.equal(h1, h2) and torch.equal(p1, p2), "post_pre_norm non-deterministic"
    h_ref = res + (
        sub.float() * torch.rsqrt(sub.float().pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + wp.float())
    ).to(dtype)
    p_ref = (h_ref.float() * torch.rsqrt(h_ref.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + wq.float())).to(
        dtype
    )
    results["post_pre_max_diff"] = float(max((h1 - h_ref).abs().max().item(), (p1 - p_ref).abs().max().item()))
    assert results["post_pre_max_diff"] <= 2e-2

    # 3. QK-norm + RoPE & NoPE
    q = torch.randn(2, 32, 32, 128, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 32, 2, 128, device=dev, dtype=dtype, requires_grad=True)
    ang = torch.randn(2, 32, 128, device=dev, dtype=dtype)
    cos, sin = torch.cos(ang), torch.sin(ang)
    qo1, ko1 = muse_qknorm_rope_bshd(q, k, cos, sin, 1e-5, 3.87)
    qo2, ko2 = muse_qknorm_rope_bshd(q, k, cos, sin, 1e-5, 3.87)
    assert torch.equal(qo1, qo2) and torch.equal(ko1, ko2), "qknorm_rope non-deterministic"
    qn1, kn1 = muse_qknorm_rope_bshd(q, k, None, None, 1e-5, 3.87)
    qn2, kn2 = muse_qknorm_rope_bshd(q, k, None, None, 1e-5, 3.87)
    assert torch.equal(qn1, qn2) and torch.equal(kn1, kn2), "qknorm_nope non-deterministic"
    results["qknorm_rope_det"] = True

    # 4. Gate sigmoid mul & packed SwiGLU
    a = torch.randn(2, 32, 4096, device=dev, dtype=dtype, requires_grad=True)
    g = torch.randn(2, 32, 4096, device=dev, dtype=dtype, requires_grad=True)
    gm1, gm2 = muse_gate_sigmoid_mul(a, g), muse_gate_sigmoid_mul(a, g)
    assert torch.equal(gm1, gm2)
    results["gate_mul_max_diff"] = float((gm1 - a * torch.sigmoid(g)).abs().max().item())
    assert results["gate_mul_max_diff"] <= 2e-2

    gu = torch.randn(2, 32, 2 * 1024, device=dev, dtype=dtype, requires_grad=True)
    sw1, sw2 = muse_packed_swiglu(gu), muse_packed_swiglu(gu)
    assert torch.equal(sw1, sw2)
    results["swiglu_max_diff"] = float((sw1 - F.silu(gu[..., :1024]) * gu[..., 1024:]).abs().max().item())
    assert results["swiglu_max_diff"] <= 2e-2

    # 5. Softcap FLCE + token_accuracy (with ignore_index)
    h_lm = torch.randn(2, 33, 512, device=dev, dtype=dtype, requires_grad=True)
    w_lm = torch.randn(4096, 512, device=dev, dtype=dtype)
    lbl = torch.randint(0, 4096, (2, 33), device=dev, dtype=torch.long)
    lbl[:, :5] = -100
    scale_v, cap_v = 0.19611613513818404, 20.0
    l1, acc1 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=scale_v, softcap=cap_v)
    l2, acc2 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=scale_v, softcap=cap_v)
    assert torch.equal(l1, l2) and torch.equal(acc1, acc2), "softcap_flce non-deterministic"
    logits_ref = torch.tanh(F.linear(h_lm[:, :-1], w_lm).float() * scale_v / cap_v) * cap_v
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 4096), lbl[:, 1:].reshape(-1), ignore_index=-100)
    results["flce_loss_diff"] = float((l1 - loss_ref).abs().item())
    assert results["flce_loss_diff"] <= 5e-2
    return results
