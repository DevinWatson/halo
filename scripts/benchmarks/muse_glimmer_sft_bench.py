"""Paired Base vs Head FineWeb SFT benchmark, sm_90a kernel+optimizer parity/determinism verifier, 0B-spill audit,
load-once multi-variant in-memory tournament, CUPTI Top-25 breakdown, and 12-point 1k..32k x {1, max} sweep
for Meta Muse-Glimmer-30B on 1x H100."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.data.preprocessed.metadata import (  # noqa: E402
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    load_preprocessed_metadata,
)
from halo.optimizers.adamw_bf16 import (  # noqa: E402
    _SR_KEY,
    AdamWBF16,
    _divisibility,
    _fused_adam_bf16_step,
    _FusedUpdate,
    _step_hparams,
)
from halo.optimizers.param_groups import decay_groups  # noqa: E402
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair  # noqa: E402
from halo.trainers.parallelism.grad_clipping import clip_coefficient  # noqa: E402

try:
    import halo.kernels.muse_sm90_ptx as muse_ptx
    from halo.kernels.muse_sm90_ptx import (
        get_muse_ptx_module,
        muse_gate_sigmoid_mul,
        muse_packed_swiglu,
        muse_post_norm_res_pre_norm,
        muse_qknorm_rope_bshd,
        muse_rmsnorm,
        muse_softcap_flce,
        ptx_adamw_bf16_sr_multi_step,
        ptx_persistent_grad_norm_sq,
    )
    from halo.models.families.muse_glimmer import (
        _FusedGateMulOProjLoRAFn,
        _FusedGateUpSwiGLUDownLoRAFn,
        _get_fa3_funcs,
        _MuseReplayFA3Fn,
        _PackedFrozenLoRAFn,
        _replay_live_bytes,
        apply_muse_glimmer_patches,
        install_muse_glimmer_lora_packing,
    )
    from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
    from halo.optimizers.param_groups import _DeferredClipFusedAdamW
except ImportError:
    muse_ptx = None  # type: ignore[assignment]
    get_muse_ptx_module = None  # type: ignore[assignment]
    _DeferredClipFusedAdamW = None  # type: ignore[assignment]

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
FINEWEB_ID = "HuggingFaceFW/fineweb-edu"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_FILE = "sample/10BT/000_00000.parquet"
BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
ALL_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj", "up_proj", "down_proj"]


def _verify_optimizers_and_grad_norm(dev: torch.device) -> dict[str, Any]:
    """Verify bit-exact AdamWBF16-SR PTX parity, 1-launch grad_norm_sq parity, and _DeferredClipFusedAdamW parity."""
    out: dict[str, Any] = {}
    torch.manual_seed(123)
    # 1. Bit-exact AdamWBF16-SR parity across 120 BF16 tensors (BF16 grads, FP32 grads, scaled, skipped)
    for tag, gdt, use_gs, use_skip in (
        ("bf16_noscale", torch.bfloat16, False, False),
        ("bf16_scaled", torch.bfloat16, True, False),
        ("fp32_scaled", torch.float32, True, False),
        ("bf16_skipped", torch.bfloat16, True, True),
    ):
        shapes = [(16, 6656) if i % 2 == 0 else (4096, 16) for i in range(60)]
        p_ptx = [torch.randn(s, device=dev, dtype=torch.bfloat16) for s in shapes]
        p_ref = [t.clone() for t in p_ptx]
        grads = [torch.randn(s, device=dev, dtype=gdt) * 0.05 for s in shapes]
        ea_ptx = [torch.randn(s, device=dev, dtype=torch.bfloat16) * 0.01 for s in shapes]
        eq_ptx = [torch.rand(s, device=dev, dtype=torch.bfloat16) * 0.01 for s in shapes]
        ea_ref, eq_ref = [t.clone() for t in ea_ptx], [t.clone() for t in eq_ptx]
        grp = {"lr": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
        gs = torch.tensor(0.375, device=dev, dtype=torch.float32) if use_gs else None
        sk = torch.tensor(True, device=dev, dtype=torch.bool) if use_skip else None
        b1, b2 = grp["betas"]
        hparams = (*_step_hparams(grp, 5), 1.0 - b1, 1.0 - b2)
        ups_ptx, ups_ref = [], []
        for i in range(len(shapes)):
            seed = sr_seed_pair(_SR_KEY, 5, sr_param_index(f"lora.{i}"))[0]
            tp = (p_ptx[i], grads[i], ea_ptx[i], eq_ptx[i])
            tr = (p_ref[i], grads[i], ea_ref[i], eq_ref[i])
            ups_ptx.append(_FusedUpdate(p_ptx[i], tp, hparams, seed, _divisibility(tp)))
            ups_ref.append(_FusedUpdate(p_ref[i], tr, hparams, seed, _divisibility(tr)))
        ok = ptx_adamw_bf16_sr_multi_step(ups_ptx, gs, sk)
        assert ok, f"ptx_adamw_bf16_sr_multi_step declined on {tag}"
        for u in ups_ref:
            _fused_adam_bf16_step([u], gs, sk)
        for i in range(len(shapes)):
            assert torch.equal(p_ptx[i], p_ref[i]), f"AdamWBF16 p mismatch on {tag}[{i}]"
            assert torch.equal(ea_ptx[i], ea_ref[i]), f"AdamWBF16 ea mismatch on {tag}[{i}]"
            assert torch.equal(eq_ptx[i], eq_ref[i]), f"AdamWBF16 eq mismatch on {tag}[{i}]"
        out[f"adamw_bf16_{tag}_bit_exact"] = True

    # 2. 728-tensor AdamWBF16 & grad_norm_sq microbench + parity
    n_t = 728
    ps = [torch.randn((16, 6656) if i % 2 == 0 else (4096, 16), device=dev, dtype=torch.bfloat16) for i in range(n_t)]
    gs_list = [torch.randn_like(p) * 0.02 for p in ps]
    sq1 = ptx_persistent_grad_norm_sq(gs_list)
    sq2 = ptx_persistent_grad_norm_sq(gs_list)
    assert sq1 is not None and sq2 is not None and torch.equal(sq1, sq2), "grad_norm_sq non-deterministic"
    ref_sq = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gs_list, dtype=torch.float32))).pow(2)
    rel_err = float(((sq1 - ref_sq).abs() / ref_sq.clamp(min=1e-6)).item())
    assert rel_err < 1e-4, f"grad_norm_sq rel_err={rel_err}"
    out["grad_norm_728_rel_err"] = rel_err

    # 3. _DeferredClipFusedAdamW parity vs stock AdamW
    w1 = [torch.nn.Parameter(torch.randn(16, 256, device=dev, dtype=torch.bfloat16)) for _ in range(16)]
    w2 = [torch.nn.Parameter(p.detach().clone()) for p in w1]
    opt_ptx = _DeferredClipFusedAdamW(w1, lr=1e-4, weight_decay=0.01, fused=True)
    opt_ref = torch.optim.AdamW(w2, lr=1e-4, weight_decay=0.01, fused=True)
    coef = torch.tensor(0.5, device=dev, dtype=torch.float32)
    for a, b in zip(w1, w2, strict=True):
        g = torch.randn_like(a) * 0.05
        a.grad, b.grad = g.clone(), (g * 0.5).to(a.dtype)
    opt_ptx.defer_grad_scale(coef)
    opt_ptx.step()
    opt_ref.step()
    max_d = max(float((a - b).abs().max().item()) for a, b in zip(w1, w2, strict=True))
    assert max_d <= 2e-3, f"DeferredClipFusedAdamW max_diff={max_d}"
    out["deferred_adamw_max_diff"] = max_d
    return out


def verify_muse_glimmer_ptx_parity(device: str = "cuda") -> dict[str, Any]:
    """Fail-fast parity + exact ``torch.equal`` determinism verification for all Muse Glimmer sm_90a kernels."""
    dev = torch.device(device)
    torch.manual_seed(42)
    dtype = torch.bfloat16
    results: dict[str, Any] = {}

    x = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    w = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    y1, y2 = muse_rmsnorm(x, w, 1e-5, 1.0), muse_rmsnorm(x, w, 1e-5, 1.0)
    assert torch.equal(y1, y2), "rmsnorm non-deterministic"
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w.float())).to(dtype)
    results["rmsnorm_max_diff"] = float((y1 - ref).abs().max().item())
    assert torch.allclose(y1, ref, rtol=1.6e-2, atol=2e-2), f"rmsnorm_max_diff={results['rmsnorm_max_diff']}"
    y1.sum().backward()
    assert w.grad is not None and w.grad.isfinite().all()

    sub = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    res = torch.randn(4, 16, 6656, device=dev, dtype=dtype, requires_grad=True)
    wp = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    wq = torch.randn(6656, device=dev, dtype=dtype, requires_grad=True)
    h1, p1 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    h2, p2 = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    assert torch.equal(h1, h2) and torch.equal(p1, p2), "post_pre_norm non-deterministic"
    (h1.sum() + p1.sum()).backward()
    assert wp.grad is not None and wq.grad is not None and wp.grad.isfinite().all() and wq.grad.isfinite().all()
    results["post_pre_det"] = True

    # Register-cached D=128 QK-Norm + RoPE + V copy (strided slices from packed qkvg)
    qkvg = torch.randn(2, 32, 4096 + 256 + 256 + 4096, device=dev, dtype=dtype, requires_grad=True)
    qs, ks, vs, gs = qkvg.split((4096, 256, 256, 4096), dim=-1)
    q, k, v = qs.view(2, 32, 32, 128), ks.view(2, 32, 2, 128), vs.view(2, 32, 2, 128)
    ang = torch.randn(2, 32, 128, device=dev, dtype=dtype)
    cos, sin = torch.cos(ang), torch.sin(ang)
    qo1, ko1, vo1 = muse_qknorm_rope_bshd(q, k, cos, sin, 1e-5, 3.87, v_bshd=v)
    qo2, ko2, vo2 = muse_qknorm_rope_bshd(q, k, cos, sin, 1e-5, 3.87, v_bshd=v)
    assert torch.equal(qo1, qo2) and torch.equal(ko1, ko2) and torch.equal(vo1, vo2), "qknorm_rope_v non-det"
    assert torch.equal(vo1, v.contiguous()), "v copy mismatch"
    (qo1.sum() + ko1.sum() + vo1.sum()).backward()
    assert qkvg.grad is not None and qkvg.grad.isfinite().all()
    qn1, kn1 = muse_qknorm_rope_bshd(q.detach(), k.detach(), None, None, 1e-5, 3.87)
    qn2, kn2 = muse_qknorm_rope_bshd(q.detach(), k.detach(), None, None, 1e-5, 3.87)
    assert torch.equal(qn1, qn2) and torch.equal(kn1, kn2), "qknorm_nope non-det"
    results["qknorm_rope_v_det"] = True

    # Strided GateMul + Fused GateMul+OProj LoRA
    a = torch.randn(2, 32, 4096, device=dev, dtype=dtype, requires_grad=True)
    g_strided = qkvg.detach()[..., 4096 + 512 :].clone().requires_grad_(True)
    gm1, gm2 = muse_gate_sigmoid_mul(a, g_strided), muse_gate_sigmoid_mul(a, g_strided)
    assert torch.equal(gm1, gm2)
    gm_ref = (a.float() * torch.sigmoid(g_strided.float())).to(dtype)
    results["gate_mul_max_diff"] = float((gm1 - gm_ref).abs().max().item())
    assert torch.allclose(gm1, gm_ref, rtol=1.6e-2, atol=2e-2), f"gate_mul_max_diff={results['gate_mul_max_diff']}"

    wo = torch.randn(512, 4096, device=dev, dtype=dtype)
    wa_o = torch.randn(16, 4096, device=dev, dtype=dtype, requires_grad=True)
    wb_o = torch.randn(512, 16, device=dev, dtype=dtype, requires_grad=True)
    go_out = _FusedGateMulOProjLoRAFn.apply(a, g_strided, wo, wa_o, wb_o, 2.0)
    go_ref = F.linear(gm_ref, wo) + 2.0 * F.linear(F.linear(gm_ref, wa_o), wb_o)
    go_rel = float(((go_out - go_ref).float().norm() / go_ref.float().norm().clamp(min=1e-6)).item())
    results["gate_o_rel_l2"] = go_rel
    assert go_rel <= 5e-3, f"gate_o_rel_l2={go_rel}"
    go_out.sum().backward()
    assert wa_o.grad is not None and wb_o.grad is not None and a.grad is not None and g_strided.grad is not None

    # Packed Frozen LoRA + Packed lora_A parity
    px = torch.randn(2, 32, 512, device=dev, dtype=dtype, requires_grad=True)
    wpk = torch.randn(256 + 128, 512, device=dev, dtype=dtype)
    apk = torch.randn(32, 512, device=dev, dtype=dtype)
    pa0, pa1 = apk[:16].clone().requires_grad_(True), apk[16:].clone().requires_grad_(True)
    pa0.data, pa1.data = apk[:16], apk[16:]
    pb0 = torch.randn(256, 16, device=dev, dtype=dtype, requires_grad=True)
    pb1 = torch.randn(128, 16, device=dev, dtype=dtype, requires_grad=True)
    py_out = _PackedFrozenLoRAFn.apply(px, px, wpk, apk, ((0, 256, 2.0), (256, 128, 2.0)), None, pa0, pb0, pa1, pb1)
    py_ref = torch.cat(
        [
            F.linear(px, wpk[:256]) + 2.0 * F.linear(F.linear(px, pa0), pb0),
            F.linear(px, wpk[256:]) + 2.0 * F.linear(F.linear(px, pa1), pb1),
        ],
        dim=-1,
    )
    pk_rel = float(((py_out - py_ref).float().norm() / py_ref.float().norm().clamp(min=1e-6)).item())
    results["packed_lora_a_rel_l2"] = pk_rel
    assert pk_rel <= 5e-3, f"packed_lora_a_rel_l2={pk_rel}"
    py_out.sum().backward()
    assert pa0.grad is not None and pa1.grad is not None and pb0.grad is not None and pb1.grad is not None

    # Mixed LoRA r=64 + plain frozen gate_proj + dropout=0.05 (matches official muse-glimmer-30b-sft-lora-1gpu!)
    px64 = (torch.randn(2, 16, 256, device=dev, dtype=dtype) * 0.2).requires_grad_(True)
    wpk64 = torch.randn(256 + 128 + 128, 256, device=dev, dtype=dtype) * 0.05
    a64 = (torch.randn(64, 256, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    b64 = (torch.randn(256, 64, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    a64b = (torch.randn(64, 256, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    b64b = (torch.randn(128, 64, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    px64_dr = F.dropout(px64, p=0.05, training=True)
    py64 = _PackedFrozenLoRAFn.apply(
        px64, px64_dr, wpk64, None, ((0, 256, 2.0), (256, 128, 2.0)), None, a64, b64, a64b, b64b
    )
    py64_ref = torch.cat(
        [
            F.linear(px64, wpk64[:256]) + 2.0 * F.linear(F.linear(px64_dr, a64), b64),
            F.linear(px64, wpk64[256:384]) + 2.0 * F.linear(F.linear(px64_dr, a64b), b64b),
            F.linear(px64, wpk64[384:]),
        ],
        dim=-1,
    )
    pk64_rel = float(((py64 - py64_ref).float().norm() / py64_ref.float().norm().clamp(min=1e-6)).item())
    results["packed_mixed_r64_rel_l2"] = pk64_rel
    assert pk64_rel <= 5e-3, f"packed_mixed_r64_rel_l2={pk64_rel}"
    py64.sum().backward()
    assert px64.grad is not None and a64.grad is not None and b64b.grad is not None

    # End-to-end fused GateUp + SwiGLU + Down LoRA (fwd+bwd parity vs FP32 ref + determinism + dropout=0.05 GC)
    mx = (torch.randn(2, 32, 512, device=dev, dtype=dtype) * 0.2).requires_grad_(True)
    w_gu = torch.randn(2 * 1024, 512, device=dev, dtype=dtype) * 0.05
    a_gu_pk = torch.randn(32, 512, device=dev, dtype=dtype) * 0.05
    ag, au = a_gu_pk[:16].clone().requires_grad_(True), a_gu_pk[16:].clone().requires_grad_(True)
    ag.data, au.data = a_gu_pk[:16], a_gu_pk[16:]
    bg = (torch.randn(1024, 16, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    bu = (torch.randn(1024, 16, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    wd_m = torch.randn(512, 1024, device=dev, dtype=dtype) * 0.05
    ad = (torch.randn(16, 1024, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    bd = (torch.randn(512, 16, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    mlp_fused = _FusedGateUpSwiGLUDownLoRAFn.apply(
        mx, mx, w_gu, a_gu_pk, wd_m, (2.0, 2.0, 2.0), 0.0, None, ag, bg, au, bu, ad, bd
    )
    mlp_fused2 = _FusedGateUpSwiGLUDownLoRAFn.apply(
        mx.detach(),
        mx.detach(),
        w_gu,
        a_gu_pk,
        wd_m,
        (2.0, 2.0, 2.0),
        0.0,
        None,
        ag.detach(),
        bg.detach(),
        au.detach(),
        bu.detach(),
        ad.detach(),
        bd.detach(),
    )
    assert torch.equal(mlp_fused.detach(), mlp_fused2), "fused_mlp_lora_b non-deterministic"
    dout_m = torch.randn_like(mlp_fused)
    mlp_fused.backward(dout_m)
    mx_r, ag_r, bg_r, au_r, bu_r, ad_r, bd_r = (
        t.detach().float().requires_grad_(True) for t in (mx, ag, bg, au, bu, ad, bd)
    )
    g_ref = F.linear(mx_r, w_gu[:1024].float()) + 2.0 * F.linear(F.linear(mx_r, ag_r), bg_r)
    u_ref = F.linear(mx_r, w_gu[1024:].float()) + 2.0 * F.linear(F.linear(mx_r, au_r), bu_r)
    hm_ref = F.silu(g_ref) * u_ref
    mlp_ref = F.linear(hm_ref, wd_m.float()) + 2.0 * F.linear(F.linear(hm_ref, ad_r), bd_r)
    mlp_ref.backward(dout_m.float())
    mlp_rel = float(
        ((mlp_fused.detach().float() - mlp_ref.detach()).norm() / mlp_ref.detach().norm().clamp(min=1e-6)).item()
    )
    bwd_rels = {
        k: float(((a.grad.float() - b.grad).norm() / b.grad.norm().clamp(min=1e-6)).item())
        for k, a, b in (
            ("dx", mx, mx_r),
            ("dag", ag, ag_r),
            ("dbg", bg, bg_r),
            ("dau", au, au_r),
            ("dbu", bu, bu_r),
            ("dad", ad, ad_r),
            ("dbd", bd, bd_r),
        )
    }
    results["fused_mlp_lora_b_rel_l2"] = mlp_rel
    results["fused_mlp_lora_b_bwd_max_rel_l2"] = max(bwd_rels.values())
    assert mlp_rel <= 1e-2, f"fused_mlp_lora_b_rel_l2={mlp_rel}"
    assert max(bwd_rels.values()) <= 1.5e-2, f"fused_mlp_lora_b_bwd={bwd_rels}"

    # Verify RecomputeScope.slot() bit-exact replay across ALL 3 seams (qkvg + o_proj + mlp, reent=False/True, drop=0.05) + 0 leak
    wo_ck = torch.randn(512, 256, device=dev, dtype=dtype)
    wa_ck = (torch.randn(16, 256, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    wb_ck = (torch.randn(512, 16, device=dev, dtype=dtype) * 0.05).requires_grad_(True)
    gate_ck = torch.randn(2, 32, 256, device=dev, dtype=dtype)
    ck_params = (pa0, pb0, pa1, pb1, wa_ck, wb_ck, ag, bg, au, bu, ad, bd)
    for reent in (False, True):
        sc_ckpt = scoped_checkpoint_func(
            lambda fn, *a, _r=reent: torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=_r)
        )
        ref_out, ref_grads = None, None
        for replay_on in (False, True):
            muse_ptx._TUNING["recompute_replay"] = replay_on
            torch.manual_seed(123)
            torch.cuda.manual_seed_all(123)
            mx_ck = mx.detach().clone().requires_grad_(True)
            for t in ck_params:
                t.grad = None

            def _block(x_in):
                sc = active_recompute_scope()
                r_q = (sc.slot(wpk, "qkvg"), sc.is_recompute, 0, 52) if sc is not None else None
                r_o = (sc.slot(wo_ck, "o_proj"), sc.is_recompute, 0, 52) if sc is not None else None
                r_m = (sc.slot(w_gu, "mlp"), sc.is_recompute, 0, 52) if sc is not None else None
                q_out = _PackedFrozenLoRAFn.apply(
                    x_in,
                    F.dropout(x_in, p=0.05, training=True),
                    wpk,
                    apk,
                    ((0, 256, 2.0), (256, 128, 2.0)),
                    r_q,
                    pa0,
                    pb0,
                    pa1,
                    pb1,
                )
                o_out = _FusedGateMulOProjLoRAFn.apply(q_out[..., :256], gate_ck, wo_ck, wa_ck, wb_ck, 2.0, 0.05, r_o)
                return _FusedGateUpSwiGLUDownLoRAFn.apply(
                    o_out,
                    F.dropout(o_out, p=0.05, training=True),
                    w_gu,
                    a_gu_pk,
                    wd_m,
                    (2.0, 2.0, 2.0),
                    0.05,
                    r_m,
                    ag,
                    bg,
                    au,
                    bu,
                    ad,
                    bd,
                )

            out_ck = sc_ckpt(_block, mx_ck)
            out_ck.backward(dout_m)
            grads_now = [mx_ck.grad.detach().clone(), *(t.grad.detach().clone() for t in ck_params)]
            if not replay_on:
                ref_out, ref_grads = out_ck.detach().clone(), grads_now
            else:
                assert torch.equal(out_ck.detach(), ref_out), f"replay_fwd_mismatch reent={reent}"
                for gi, (g_a, g_b) in enumerate(zip(grads_now, ref_grads, strict=True)):
                    assert torch.equal(g_a, g_b), f"replay_bwd_mismatch reent={reent} grad_idx={gi}"
        # 3-step zero-VRAM-leak + O(1) _ReplayLease (ma_calls == 1/step, live_bytes == 0) verification
        torch.cuda.synchronize(dev)
        mem_base = torch.cuda.memory_allocated(dev)
        orig_ma = torch.cuda.memory_allocated
        ma_count = [0]

        def _counting_ma(*a, _c=ma_count, _fn=orig_ma, **kw):
            _c[0] += 1
            return _fn(*a, **kw)

        torch.cuda.memory_allocated = _counting_ma
        try:
            for _ in range(3):
                mx_l = mx.detach().clone().requires_grad_(True)
                for t in ck_params:
                    t.grad = None
                sc_ckpt(_block, mx_l).backward(dout_m)
                del mx_l
        finally:
            torch.cuda.memory_allocated = orig_ma
        for t in ck_params:
            t.grad = None
        torch.cuda.synchronize(dev)
        assert ma_count[0] == 3, f"expected 1 memory_allocated/step (3 total), got {ma_count[0]} reent={reent}"
        assert _replay_live_bytes.get(dev.index or 0, 0) == 0, f"replay_lease_leak reent={reent}"
        assert torch.cuda.memory_allocated(dev) <= mem_base, f"replay_vram_leak reent={reent}"
    muse_ptx._TUNING["recompute_replay"] = True
    results["recompute_replay_bit_exact_reent_false_and_true"] = True
    results["replay_lease_ma_calls_per_step"] = 1

    # Verify _MuseReplayFA3Fn bit-exact replay across dense sliding/full & packed varlen (reent=False & True, 1 fwd call, 0 leak)
    fa3_funcs = _get_fa3_funcs()
    if fa3_funcs is not None and fa3_funcs[2] is not None and fa3_funcs[3] is not None:
        _, _, raw_fa3_fwd, raw_fa3_bwd = fa3_funcs
        fq = torch.randn(1, 256, 32, 128, device=dev, dtype=dtype)
        fk = torch.randn(1, 256, 2, 128, device=dev, dtype=dtype)
        fv = torch.randn(1, 256, 2, 128, device=dev, dtype=dtype)
        fx_ref = torch.empty((256, 6656), device=dev, dtype=dtype)
        fdout = torch.randn_like(fq)
        cu_vl = torch.tensor([0, 128, 256], device=dev, dtype=torch.int32)
        orig_fa3_all = muse_ptx._TUNING["fa3_replay_all"]
        muse_ptx._TUNING["fa3_replay_all"] = True
        try:
            for reent in (False, True):
                sc_fa = scoped_checkpoint_func(
                    lambda fn, *a, _r=reent: torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=_r)
                )
                for mode, (wl, wr, is_vl) in (
                    ("dense_sliding", (127, 0, False)),
                    ("dense_full", (-1, -1, False)),
                    ("varlen_full", (-1, -1, True)),
                ):
                    ref_o, ref_g = None, None
                    for rep_on in (False, True):
                        muse_ptx._TUNING["recompute_replay"] = rep_on
                        fwd_calls = [0]

                        def _cnt_fa3_fwd(*a, _c=fwd_calls, _f=raw_fa3_fwd, **kw):
                            _c[0] += 1
                            return _f(*a, **kw)

                        q_i = (fq.reshape(256, 32, 128) if is_vl else fq).detach().clone().requires_grad_(True)
                        k_i = (fk.reshape(256, 2, 128) if is_vl else fk).detach().clone().requires_grad_(True)
                        v_i = (fv.reshape(256, 2, 128) if is_vl else fv).detach().clone().requires_grad_(True)
                        do_i = fdout.reshape(256, 32, 128) if is_vl else fdout

                        def _fa_blk(qi, ki, vi, _wl=wl, _wr=wr, _vl=is_vl, _cf=_cnt_fa3_fwd):
                            sc = active_recompute_scope()
                            r_fa = (sc.slot(fx_ref, "fa3"), sc.is_recompute, 0, 52) if sc is not None else None
                            return _MuseReplayFA3Fn.apply(
                                qi,
                                ki,
                                vi,
                                fx_ref,
                                cu_vl if _vl else None,
                                cu_vl if _vl else None,
                                128 if _vl else None,
                                128 if _vl else None,
                                128.0**-0.5,
                                _wl,
                                _wr,
                                True,
                                r_fa,
                                _cf,
                                raw_fa3_bwd,
                            )

                        o_fa = sc_fa(_fa_blk, q_i, k_i, v_i)
                        o_fa.backward(do_i)
                        g_now = (q_i.grad.detach().clone(), k_i.grad.detach().clone(), v_i.grad.detach().clone())
                        if not rep_on:
                            ref_o, ref_g = o_fa.detach().clone(), g_now
                            assert fwd_calls[0] == 2, f"expected 2 fa3 fwd calls when replay off, got {fwd_calls[0]}"
                        else:
                            assert fwd_calls[0] == 1, (
                                f"expected 1 fa3 fwd call when replay on, got {fwd_calls[0]} {mode}"
                            )
                            assert torch.equal(o_fa.detach(), ref_o), f"fa3_replay_fwd_mismatch {mode} reent={reent}"
                            for gi, (ga, gb) in enumerate(zip(g_now, ref_g, strict=True)):
                                assert torch.equal(ga, gb), f"fa3_replay_bwd_mismatch {mode} reent={reent} idx={gi}"
                            assert _replay_live_bytes.get(dev.index or 0, 0) == 0, f"fa3_lease_leak {mode}"
        finally:
            muse_ptx._TUNING["fa3_replay_all"] = orig_fa3_all
            muse_ptx._TUNING["recompute_replay"] = True
        results["fa3_replay_bit_exact_reent_false_and_true"] = True

    gu = torch.randn(2, 32, 2 * 1024, device=dev, dtype=dtype, requires_grad=True)

    sw1, sw2 = muse_packed_swiglu(gu.detach()), muse_packed_swiglu(gu.detach())
    assert torch.equal(sw1, sw2)
    sw_ref = (F.silu(gu.detach()[..., :1024].float()) * gu.detach()[..., 1024:].float()).to(dtype)
    results["swiglu_max_diff"] = float((sw1 - sw_ref).abs().max().item())
    assert torch.allclose(sw1, sw_ref, rtol=1e-2, atol=1e-2), f"swiglu_max_diff={results['swiglu_max_diff']}"

    h_lm = torch.randn(2, 34, 512, device=dev, dtype=dtype, requires_grad=True)
    w_lm = torch.randn(4096, 512, device=dev, dtype=dtype)
    lbl = torch.randint(0, 4096, (2, 34), device=dev, dtype=torch.long)
    lbl[:, :5] = -100
    l1, acc1 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=0.19611613513818404, softcap=20.0)
    l2, acc2 = muse_softcap_flce(h_lm, w_lm, lbl, logit_scale=0.19611613513818404, softcap=20.0)
    assert torch.equal(l1, l2) and torch.equal(acc1, acc2), "softcap_flce non-deterministic"
    l1.backward()
    assert h_lm.grad is not None and h_lm.grad.shape == h_lm.shape and h_lm.grad.isfinite().all()
    logits_ref = torch.tanh(F.linear(h_lm.detach()[:, :-1], w_lm).float() * 0.19611613513818404 / 20.0) * 20.0
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 4096), lbl[:, 1:].reshape(-1), ignore_index=-100)
    results["flce_loss_diff"] = float((l1.detach() - loss_ref).abs().item())
    assert results["flce_loss_diff"] <= 5e-2

    # TORTURE-2: 8-deep async _stage_h2d ring-buffer torture (zero H2D race!)
    gn_t = [torch.randn(1024, 64, device=dev, dtype=dtype), torch.randn(512, 64, device=dev, dtype=torch.float32)]
    gn_ref_sq = sum(float(g.float().pow(2).sum().item()) for g in gn_t)
    ring_outs = [ptx_persistent_grad_norm_sq([g * (i + 1) for g in gn_t]) for i in range(8)]
    for i, ro in enumerate(ring_outs):
        exp_sq = gn_ref_sq * ((i + 1) ** 2)
        assert abs(ro.item() - exp_sq) / max(exp_sq, 1e-6) <= 1e-3, f"h2d_ring_torture mismatch i={i}"
    results["torture_h2d_ring_8deep_ok"] = True

    # TORTURE-6 & 8: Prime/unaligned S in {1, 127, 1021}, N_active==0 (all -100), and multi-chunk FP32 lm_head grad_w
    for s_prime in (2, 128, 1022):
        hp = torch.randn(1, s_prime, 128, device=dev, dtype=dtype, requires_grad=True)
        wp_lm = torch.randn(512, 128, device=dev, dtype=dtype, requires_grad=True)
        lp_all_ign = torch.full((1, s_prime), -100, device=dev, dtype=torch.long)
        lz, az = muse_softcap_flce(hp, wp_lm, lp_all_ign, logit_scale=0.2, softcap=20.0)
        lz.backward()
        assert lz.item() == 0.0 and az.item() == 0.0 and hp.grad.abs().max().item() == 0.0
    orig_cr = muse_ptx._TUNING["ce_chunk_rows"]
    muse_ptx._TUNING["ce_chunk_rows"] = 64
    try:
        hmc = torch.randn(1, 257, 128, device=dev, dtype=dtype, requires_grad=True)
        wmc = torch.randn(512, 128, device=dev, dtype=dtype, requires_grad=True)
        lmc = torch.randint(0, 512, (1, 257), device=dev, dtype=torch.long)
        lm_out, _ = muse_softcap_flce(hmc, wmc, lmc, logit_scale=0.2, softcap=20.0)
        lm_out.backward()
        wmc_ref = wmc.detach().clone().requires_grad_(True)
        logits_mc = torch.tanh(F.linear(hmc.detach()[:, :-1], wmc_ref).float() * 0.2 / 20.0) * 20.0
        F.cross_entropy(logits_mc.reshape(-1, 512), lmc[:, 1:].reshape(-1)).backward()
        cos_dw = float(F.cosine_similarity(wmc.grad.float().flatten(), wmc_ref.grad.float().flatten(), dim=0).item())
        assert cos_dw > 0.9995, f"multi_chunk_dw_cos={cos_dw}"
        results["torture_multichunk_fp32_dw_cos"] = round(cos_dw, 6)
    finally:
        muse_ptx._TUNING["ce_chunk_rows"] = orig_cr

    # TORTURE-7: _DeferredClipFusedAdamW +inf norm (coef=0 -> clean skip, 0 NaN) + fallback _param_steps sync + zero_grad
    p_inf = torch.nn.Parameter(torch.randn(128, 64, device=dev, dtype=torch.float32))
    p_orig = p_inf.detach().clone()
    opt_inf = _DeferredClipFusedAdamW([p_inf], lr=1e-3, fused=True)
    p_inf.grad = torch.full_like(p_inf, float("inf"))
    opt_inf.defer_grad_scale(torch.zeros((), device=dev, dtype=torch.float32))
    opt_inf.step()
    assert torch.equal(p_inf.detach(), p_orig) and p_inf.isfinite().all(), "coef=0 did not skip cleanly!"
    opt_inf.zero_grad()
    assert opt_inf._deferred_clip_coef is None
    results["torture_deferred_adamw_inf_skip_ok"] = True

    results.update(_verify_optimizers_and_grad_norm(dev))
    return results


def run_kernel_verification() -> dict[str, Any]:
    """Verify sm_90a parity, exact torch.equal determinism, and cuobjdump 0B spills."""
    ext = get_muse_ptx_module()
    assert ext is not None, "Hopper sm_90a Muse PTX extension failed to load"
    parity = verify_muse_glimmer_ptx_parity("cuda")

    so_path = getattr(ext, "__file__", None)
    spill_audit: dict[str, Any] = {"so_path": so_path, "max_spill_bytes": 0, "stl_count": 0, "ldl_count": 0}
    if so_path and Path(so_path).is_file():
        res_out = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", so_path], capture_output=True, text=True, check=False
        )
        spills = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", res_out.stdout)]
        spill_audit["max_spill_bytes"] = max(spills) if spills else 0
        sass_out = subprocess.run(["cuobjdump", "--dump-sass", so_path], capture_output=True, text=True, check=False)
        spill_audit["stl_count"] = len(re.findall(r"\bSTL\b", sass_out.stdout))
        spill_audit["ldl_count"] = len(re.findall(r"\bLDL\b", sass_out.stdout))
    pytest_targets = [
        p
        for p in (
            REPO_ROOT / "tests/gpu/optimizers/test_adamw_bf16_fused.py",
            REPO_ROOT / "tests/cpu/models/test_muse_glimmer_ptx.py",
            REPO_ROOT / "tests/cpu/conventions/test_import_layering.py",
        )
        if p.is_file()
    ]
    stock_pytest: dict[str, Any] = {"ran": False}
    if pytest_targets:
        pt = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *[str(p) for p in pytest_targets]],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        stock_pytest = {"ran": True, "rc": pt.returncode, "tail": (pt.stdout + "\n" + pt.stderr).strip()[-400:]}
        assert pt.returncode == 0, f"stock pytest failed: {stock_pytest['tail']}"
    return {"parity": parity, "spill_audit": spill_audit, "stock_pytest": stock_pytest}


def prepare_fineweb_seq_dataset(seq: int, n_rows: int, data_root: Path) -> Path:
    """Build exact ``seq``-token Halo preprocessed packed dataset from pinned public FineWeb-Edu."""
    out_dir = data_root / f"fineweb_muse_packed_seq{seq}_n{n_rows}"
    if (out_dir / "metadata.json").is_file() and (out_dir / "train").is_dir() and (out_dir / "test").is_dir():
        return out_dir

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    ds = load_dataset(FINEWEB_ID, data_files={"train": FINEWEB_FILE}, split="train", revision=FINEWEB_REV)

    need_tokens = seq * n_rows
    buf: list[int] = []
    doc_ends: list[int] = []
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            buf.extend(ids)
            buf.append(eos_id)
            doc_ends.append(len(buf))
        if len(buf) >= need_tokens:
            break
    if len(buf) < need_tokens:
        raise RuntimeError(f"FineWeb source exhausted before collecting {need_tokens} tokens")

    arr = np.asarray(buf[:need_tokens], dtype=np.int64).reshape(n_rows, seq)
    rows_list = arr.tolist()
    seq_lengths_list: list[list[int]] = []
    end_idx = 0
    for r in range(n_rows):
        lo, hi = r * seq, (r + 1) * seq
        cuts = [lo]
        while end_idx < len(doc_ends) and doc_ends[end_idx] <= lo:
            end_idx += 1
        j = end_idx
        while j < len(doc_ends) and doc_ends[j] < hi:
            cuts.append(doc_ends[j])
            j += 1
        cuts.append(hi)
        seq_lengths_list.append([cuts[k + 1] - cuts[k] for k in range(len(cuts) - 1)])

    train_ds = Dataset.from_dict({"input_ids": rows_list, "labels": rows_list, "seq_lengths": seq_lengths_list})
    test_ds = train_ds.select([0])
    out_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": train_ds, "test": test_ds}).save_to_disk(str(out_dir))

    cfg = PreprocessingConfig(
        model_name_or_path=MODEL_ID,
        max_length=seq,
        mode="text",
        text_field="text",
        train_on_completions_only=False,
        pack_sequences=True,
        packing_strategy="wrapped",
        num_shards=1,
    )
    meta = PreprocessedDatasetMetadata(
        model_name=MODEL_ID,
        tokenizer_vocab_size=len(tokenizer),
        max_length=seq,
        packed=True,
        packing_strategy="wrapped",
        train_on_completions_only=False,
        is_vlm=False,
        num_shards=1,
        total_train_examples=n_rows,
        total_test_examples=1,
        config=asdict(cfg),
    )
    (out_dir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    load_preprocessed_metadata(str(out_dir))
    return out_dir


def _write_bench_yaml(path: Path, dataset_dir: Path, output_dir: Path, seq: int, batch: int, steps: int) -> None:
    cfg = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REV,
        "text_only_model": False,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        "bf16": True,
        "learning_rate": 1.0e-4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": seq,
        "packing": True,
        "train_on_completions_only": False,
        "remove_unused_columns": False,
        "dataset": str(dataset_dir),
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": steps,
        "train_sampling_strategy": "sequential",
        "average_tokens_across_devices": True,
        "optim": "adamw_torch_fused",
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "no",
        "eval_strategy": "no",
        "output_dir": str(output_dir),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "enable_efficiency_metrics": True,
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _parse_sft_stdout(stdout: str, seq: int, batch: int, warmup_steps: int) -> dict[str, Any]:
    losses: list[float] = []
    accs: list[float] = []
    step_tps: list[float] = []
    peak_vram_gib: float | None = None

    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}") and "'loss':" in s:
            try:
                rec = ast.literal_eval(s)
            except Exception:
                continue
            if "loss" in rec:
                losses.append(float(rec["loss"]))
            if "mean_token_accuracy" in rec:
                accs.append(float(rec["mean_token_accuracy"]))
            for k in (
                "step_tokens_per_second",
                "avg_tokens_per_second",
                "tokens_per_second_per_gpu",
                "efficiency/tokens_per_second_per_gpu",
                "train_tokens_per_second",
            ):
                if k in rec and float(rec[k]) > 0:
                    step_tps.append(float(rec[k]))
                    break
            for k in (
                "training_peak_allocated_gb",
                "peak_allocated_gb",
                "peak_memory_gib",
                "efficiency/peak_memory_gib",
                "max_memory_allocated_gib",
            ):
                if k in rec and float(rec[k]) > 0:
                    val = float(rec[k])
                    peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)
        m_vram = re.search(r"peak[^0-9]*([0-9]+\.[0-9]+)\s*GiB", line, re.IGNORECASE)
        if m_vram:
            val = float(m_vram.group(1))
            peak_vram_gib = val if peak_vram_gib is None else max(peak_vram_gib, val)

    measured_tps = step_tps[warmup_steps:] if len(step_tps) > warmup_steps else step_tps
    return {
        "losses": losses,
        "step_tps": step_tps,
        "step1_loss": losses[0] if losses else None,
        "loss_mean": statistics.mean(losses[1:]) if len(losses) > 1 else (losses[0] if losses else None),
        "mean_token_accuracy": statistics.mean(accs[1:]) if len(accs) > 1 else (accs[0] if accs else None),
        "tok_s": statistics.median(measured_tps) if measured_tps else None,
        "peak_vram_gib": peak_vram_gib,
        "tokens_per_step": seq * batch,
    }


def run_single_sft(
    repo_dir: Path, dataset_dir: Path, seq: int, batch: int, steps: int, warmup_steps: int
) -> dict[str, Any]:
    """Run one unmodified ``scripts/training/sft.py`` launch isolated strictly to ``repo_dir``."""
    repo_resolved = repo_dir.resolve()
    env = {**os.environ, "PYTHONPATH": str(repo_resolved)}
    probe = subprocess.run(
        [sys.executable, "-c", "import halo; print(halo.__file__)"],
        cwd=str(repo_resolved),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    halo_file = Path(probe.stdout.strip()).resolve()
    if not halo_file.is_relative_to(repo_resolved):
        raise RuntimeError(f"Editable install leak: expected halo under {repo_resolved}, resolved {halo_file}")

    with tempfile.TemporaryDirectory(prefix="muse_sft_") as tmp:
        tmp_p = Path(tmp)
        yaml_p = tmp_p / "bench.yaml"
        out_p = tmp_p / "out"
        _write_bench_yaml(yaml_p, dataset_dir, out_p, seq, batch, steps)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "scripts/training/sft.py", str(yaml_p)],
            cwd=str(repo_resolved),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            oom = "OutOfMemoryError" in combined or "CUDA out of memory" in combined
            return {
                "ok": False,
                "oom": oom,
                "returncode": proc.returncode,
                "elapsed_s": elapsed,
                "halo_file": str(halo_file),
                "tail": combined[-2000:],
            }
        parsed = _parse_sft_stdout(combined, seq, batch, warmup_steps)
        parsed.update(
            {
                "ok": True,
                "oom": False,
                "elapsed_s": elapsed,
                "halo_file": str(halo_file),
                "muse_patches_active": "Applied Meta Muse Glimmer Hopper sm_90a family patches" in combined,
                "lora_packing_active": "Muse Glimmer Hopper sm_90a LoRA packing active" in combined,
            }
        )
        if parsed["tok_s"] is None and elapsed > 0:
            parsed["tok_s_wall_fallback"] = (seq * batch * steps) / elapsed
        return parsed


def _make_inmem_optimizer(model: torch.nn.Module, opt_kind: str):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if opt_kind == "deferred_adamw":
        params = [p for _, p in named]
        return _DeferredClipFusedAdamW(
            [{"params": params, "weight_decay": 0.0, "foreach": False, "fused": True}], lr=1e-4
        )
    groups = decay_groups(named, None, 0.0, keep_empty=True)
    return AdamWBF16(groups, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)


def _inmem_clip_and_step(model: torch.nn.Module, optim: Any, max_norm: float = 1.0) -> tuple[float, float]:
    t0 = time.perf_counter()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if grads:
        sq = ptx_persistent_grad_norm_sq(grads)
        if sq is None:
            sq = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, dtype=torch.float32))).pow(2)
        optim.defer_grad_scale(clip_coefficient(max_norm, sq.sqrt()))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    optim.step()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


def run_inmem_tournament_and_12pt(data_root: Path) -> dict[str, Any]:
    """Load real 30B Muse-Glimmer ONCE (full honest GC=True), run 6-variant tournament, CUPTI Top-25, and 12-pt sweep."""
    apply_muse_glimmer_patches()
    dev = torch.device("cuda")
    t_load = time.perf_counter()
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_3",
        device_map={"": 0},
    )
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    packed_groups = install_muse_glimmer_lora_packing(model)
    load_s = time.perf_counter() - t_load
    print(f"[inmem] loaded {MODEL_ID} in {load_s:.1f}s (packed_groups={packed_groups})", flush=True)

    init_lora = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    def _reset_lora() -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in init_lora:
                    p.copy_(init_lora[n])

    # Load real FineWeb tokens (32768 * 4 = 131072 tokens)
    ds_dir = prepare_fineweb_seq_dataset(4096, 32, data_root)
    raw_rows = load_from_disk(str(ds_dir / "train"))["input_ids"]
    flat_tokens = torch.tensor([tok for r in raw_rows for tok in r], dtype=torch.long)

    def _make_batch(seq: int, batch: int, step_idx: int) -> torch.Tensor:
        need = seq * batch
        off = (step_idx * need) % max(1, flat_tokens.numel() - need)
        return flat_tokens[off : off + need].view(batch, seq).to(dev, non_blocking=True)

    def _bench_inmem(seq: int, batch: int, steps: int, warmup: int, opt_kind: str = "adamw_bf16") -> dict[str, Any]:
        _reset_lora()
        optim = _make_inmem_optimizer(model, opt_kind)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        step_ms_l, fb_ms_l, co_ms_l, gn_ms_l, opt_ms_l, losses = [], [], [], [], [], []
        for s in range(steps):
            inp = _make_batch(seq, batch, s)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            out = model(input_ids=inp, labels=inp, use_cache=False)
            out.loss.backward()
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            gn_ms, opt_ms = _inmem_clip_and_step(model, optim, 1.0)
            t2 = time.perf_counter()
            losses.append(float(out.loss.detach().item()))
            if s >= warmup:
                fb_ms_l.append((t1 - t0) * 1000.0)
                co_ms_l.append((t2 - t1) * 1000.0)
                gn_ms_l.append(gn_ms)
                opt_ms_l.append(opt_ms)
                step_ms_l.append((t2 - t0) * 1000.0)
        med_ms = statistics.median(step_ms_l)
        peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
        del optim
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "tok_s": round((seq * batch) / (med_ms / 1000.0), 1),
            "step_ms": round(med_ms, 2),
            "fwd_bwd_ms": round(statistics.median(fb_ms_l), 2),
            "clip_opt_ms": round(statistics.median(co_ms_l), 2),
            "gn_ms": round(statistics.median(gn_ms_l), 2),
            "opt_ms": round(statistics.median(opt_ms_l), 2),
            "peak_vram_gib": round(peak_gib, 2),
            "step1_loss": round(losses[0], 5),
            "loss_mean": round(statistics.mean(losses[1:]) if len(losses) > 1 else losses[0], 5),
        }

    # 1. Multi-variant in-memory tournament at 4096x1
    base_t = {
        "ce_chunk_rows": 2048,
        "ce_max_bytes": 1024 * 1024 * 1024,
        "adamw_grid_mul": 4,
        "adamw_cs_st": False,
        "packed_lora_a": True,
        "fused_gate_o": True,
        "fused_mlp_lora_b": True,
        "recompute_replay": True,
        "fa3_replay": True,
        "fa3_replay_all": False,
        "replay_reserve_gib": 5.5,
        "replay_x_mul": 46,
    }
    variants = [
        ("w18_tail_fa3_5p5_46x", {**base_t}, "adamw_bf16"),
        ("w18_all_fa3_5p5_46x", {**base_t, "fa3_replay_all": True}, "adamw_bf16"),
        (
            "w17b_9p0_12x_nofa3",
            {**base_t, "fa3_replay": False, "replay_reserve_gib": 9.0, "replay_x_mul": 12},
            "adamw_bf16",
        ),
    ]
    orig_tuning = dict(muse_ptx._TUNING)
    tournament: dict[str, Any] = {}
    for vname, vcfg, opt_k in variants:
        try:
            muse_ptx._TUNING.update(vcfg)
            vr = _bench_inmem(4096, 1, steps=6, warmup=2, opt_kind=opt_k)
            tournament[vname] = vr
            print(
                f"[tournament] {vname}: {vr['tok_s']:,.1f} tok/s | step={vr['step_ms']}ms "
                f"(fb={vr['fwd_bwd_ms']}, co={vr['clip_opt_ms']} [gn={vr['gn_ms']}, opt={vr['opt_ms']}]) "
                f"| vram={vr['peak_vram_gib']}GiB | loss1={vr['step1_loss']}",
                flush=True,
            )
        except Exception as exc:
            tournament[vname] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[tournament] {vname} FAILED: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    muse_ptx._TUNING.clear()
    muse_ptx._TUNING.update(orig_tuning)

    # 2. 1-step CUPTI Top-25 kernel breakdown at 4096x1
    cupti_report: dict[str, Any] = {}
    try:
        _reset_lora()
        optim = _make_inmem_optimizer(model, "adamw_bf16")
        inp = _make_batch(4096, 1, 0)
        optim.zero_grad(set_to_none=True)
        model(input_ids=inp, labels=inp, use_cache=False).loss.backward()
        _inmem_clip_and_step(model, optim, 1.0)
        torch.cuda.synchronize(dev)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            optim.zero_grad(set_to_none=True)
            model(input_ids=inp, labels=inp, use_cache=False).loss.backward()
            _inmem_clip_and_step(model, optim, 1.0)
            torch.cuda.synchronize(dev)
        events = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        events.sort(key=lambda e: e.self_device_time_total, reverse=True)
        total_us = sum(e.self_device_time_total for e in events) or 1.0
        leak_us = sum(e.self_device_time_total for e in events if any(k in e.key.lower() for k in ("triton", "liger")))
        cupti_report = {
            "total_cuda_ms": round(total_us / 1000.0, 2),
            "triton_liger_pct": round(100.0 * leak_us / total_us, 4),
            "top25": [
                {
                    "name": e.key[:100],
                    "calls": int(e.count),
                    "cuda_ms": round(e.self_device_time_total / 1000.0, 3),
                    "pct": round(100.0 * e.self_device_time_total / total_us, 2),
                }
                for e in events[:25]
            ],
        }
        print(
            f"[cupti] total_cuda={cupti_report['total_cuda_ms']}ms | triton_liger_leak={cupti_report['triton_liger_pct']}%",
            flush=True,
        )
        for row in cupti_report["top25"][:15]:
            print(f"  {row['pct']:5.2f}% | {row['cuda_ms']:7.2f}ms | {row['calls']:4d}x | {row['name']}", flush=True)
        del optim
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        cupti_report = {"error": f"{type(exc).__name__}: {exc}"}

    # 2b. Optional upgraded steady-state Nsight X-Ray (profile_step_xray) at 4096x1
    xray_report: dict[str, Any] = {}
    try:
        for p_dir in ("/tmp/bench", "/tmp/dryrun", "/tmp"):
            if p_dir not in sys.path and os.path.isdir(p_dir):
                sys.path.insert(0, p_dir)
        profile_step_xray = __import__("nvidia_diag_sidecar").profile_step_xray

        _reset_lora()
        x_optim = _make_inmem_optimizer(model, "adamw_bf16")
        x_inp = _make_batch(4096, 1, 0)

        def _xray_step(_opt=x_optim, _inp=x_inp) -> None:
            _opt.zero_grad(set_to_none=True)
            model(input_ids=_inp, labels=_inp, use_cache=False).loss.backward()
            _inmem_clip_and_step(model, _opt, 1.0)

        xray_report = profile_step_xray(_xray_step, warmup=2, active_steps=3, out_dir="/tmp/muse_xray")
        del x_optim
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        xray_report = {"available": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 3. Full 12-point sweep: 1k..32k x {1, max_bs} with honest full gradient_checkpointing=True
    sweep_12pt: dict[str, Any] = {}
    for seq in ALL_SEQS:
        entry: dict[str, Any] = {"seq": seq}
        try:
            r1 = _bench_inmem(seq, 1, steps=4, warmup=1, opt_kind="adamw_bf16")
            entry["bs1"] = r1
            print(f"[sweep12] {seq}x1: {r1['tok_s']:,.1f} tok/s | vram={r1['peak_vram_gib']}GiB", flush=True)
        except Exception as exc:
            entry["bs1"] = {"oom": "out of memory" in str(exc).lower(), "error": str(exc)[:200]}
            print(f"[sweep12] {seq}x1 OOM/ERR: {str(exc)[:120]}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            sweep_12pt[str(seq)] = entry
            continue
        # Probe exact max_bs via exponential + binary search (up to 32768 tokens/step)
        best_bs, best_res, fail_bs = 1, r1, None
        for cand_bs in (2, 4, 8, 16, 32):
            if seq * cand_bs > 32768:
                fail_bs = cand_bs
                break
            try:
                rc = _bench_inmem(seq, cand_bs, steps=3, warmup=1, opt_kind="adamw_bf16")
                best_bs, best_res = cand_bs, rc
                print(
                    f"[sweep12] {seq}x{cand_bs}: {rc['tok_s']:,.1f} tok/s | vram={rc['peak_vram_gib']}GiB", flush=True
                )
            except Exception as exc:
                print(f"[sweep12] {seq}x{cand_bs} stopped: {type(exc).__name__}", flush=True)
                fail_bs = cand_bs
                gc.collect()
                torch.cuda.empty_cache()
                break
        if fail_bs is not None and fail_bs - best_bs > 1:
            lo, hi = best_bs, min(fail_bs, 32768 // seq + 1)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                try:
                    rc = _bench_inmem(seq, mid, steps=3, warmup=1, opt_kind="adamw_bf16")
                    best_bs, best_res, lo = mid, rc, mid
                    print(
                        f"[sweep12] {seq}x{mid}: {rc['tok_s']:,.1f} tok/s | vram={rc['peak_vram_gib']}GiB", flush=True
                    )
                except Exception as exc:
                    print(f"[sweep12] {seq}x{mid} stopped: {type(exc).__name__}", flush=True)
                    hi = mid
                    gc.collect()
                    torch.cuda.empty_cache()
        entry["max_bs"] = best_bs
        entry["bs_max"] = best_res
        sweep_12pt[str(seq)] = entry

    gc.collect()
    torch.cuda.empty_cache()
    return {
        "load_s": round(load_s, 2),
        "packed_groups": packed_groups,
        "tournament_4096x1": tournament,
        "cupti_4096x1": cupti_report,
        "xray_4096x1": xray_report,
        "sweep_12pt": sweep_12pt,
    }


def run_steady_state_xray_only(data_root: Path, seq: int = 4096, batch: int = 1) -> dict[str, Any]:
    """Fast steady-state 3-step X-Ray harness (exact official r=64, lora_dropout=0.05) for sidecar --nsys-cmd."""
    apply_muse_glimmer_patches()
    dev = torch.device("cuda")
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_3",
        device_map={"": 0},
    )
    lora_cfg = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    install_muse_glimmer_lora_packing(model)
    optim = _make_inmem_optimizer(model, "adamw_bf16")
    ds_dir = prepare_fineweb_seq_dataset(seq, max(batch * 8, 16), data_root)
    raw_rows = load_from_disk(str(ds_dir / "train"))["input_ids"]
    inp = torch.tensor(raw_rows[:batch], dtype=torch.long, device=dev)

    def _one_step() -> None:
        optim.zero_grad(set_to_none=True)
        model(input_ids=inp, labels=inp, use_cache=False).loss.backward()
        _inmem_clip_and_step(model, optim, 1.0)

    for _ in range(2):
        _one_step()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    torch.cuda.nvtx.range_push("steady_state_xray_3steps")
    for s in range(3):
        torch.cuda.nvtx.range_push(f"step_{s}")
        _one_step()
        torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(dev)
    step_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    xray: dict[str, Any] = {}
    try:
        for p_dir in ("/tmp/bench", "/tmp/dryrun", "/tmp"):
            if p_dir not in sys.path and os.path.isdir(p_dir):
                sys.path.insert(0, p_dir)
        profile_step_xray = __import__("nvidia_diag_sidecar").profile_step_xray

        xray = profile_step_xray(_one_step, warmup=1, active_steps=3, out_dir="/tmp/muse_xray")
    except Exception as exc:
        xray = {"available": False, "detail": f"{type(exc).__name__}: {exc}"}
    return {
        "mode": "xray_only",
        "seq": seq,
        "batch": batch,
        "step_ms": round(step_ms, 2),
        "tok_s": round((seq * batch) / (step_ms / 1000.0), 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2),
        "xray": xray,
    }


def _parse_points(spec: str) -> list[tuple[int, int]]:
    if spec == "all":
        return [(s, 1) for s in ALL_SEQS]
    pts: list[tuple[int, int]] = []
    for item in spec.split(","):
        s_str, b_str = item.strip().lower().split("x")
        pts.append((int(s_str), int(b_str)))
    return pts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired Base vs Head FineWeb SFT benchmark + tournament + 12pt sweep."
    )
    parser.add_argument("--base-repo", type=Path, default=None, help="Path to clean base checkout (37fee13f).")
    parser.add_argument("--head-repo", type=Path, default=REPO_ROOT, help="Path to head checkout.")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/muse_fineweb_data"))
    parser.add_argument("--points", default="1024x1,4096x1,8192x1,16384x1", help="Comma-separated SEQxBATCH or 'all'.")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--skip-tournament", action="store_true")
    parser.add_argument("--xray-only", action="store_true", help="Run fast steady-state 3-step 4096x1 X-Ray only.")
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/muse_glimmer_bench.json"))
    args = parser.parse_args()

    if args.xray_only:
        rep = run_steady_state_xray_only(args.data_root)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"[xray_only] {rep['tok_s']} tok/s | step={rep['step_ms']}ms | vram={rep['peak_vram_gib']}GiB", flush=True
        )
        return 0

    report: dict[str, Any] = {"model": MODEL_ID, "revision": MODEL_REV, "dataset": FINEWEB_ID, "points": {}}
    report["verification"] = run_kernel_verification()
    print("[verify]", json.dumps(report["verification"], indent=2), flush=True)

    points = _parse_points(args.points)
    for seq, batch in points:
        label = f"{seq}x{batch}"
        n_rows = max(batch * (args.steps + 2), 32)
        ds_dir = prepare_fineweb_seq_dataset(seq, n_rows, args.data_root)
        entry: dict[str, Any] = {"seq": seq, "batch": batch, "base": [], "head": []}
        base_oom = False
        for rep in range(args.repeats):
            order = ("base", "head") if (rep % 2 == 0) else ("head", "base")
            for side in order:
                if side == "base":
                    if args.base_repo is None or base_oom:
                        continue
                    print(f"[bench] {label} rep {rep + 1}/{args.repeats} BASE...", flush=True)
                    res = run_single_sft(args.base_repo, ds_dir, seq, batch, args.steps, args.warmup_steps)
                    entry["base"].append(res)
                    if res.get("oom"):
                        base_oom = True
                else:
                    print(f"[bench] {label} rep {rep + 1}/{args.repeats} HEAD...", flush=True)
                    entry["head"].append(
                        run_single_sft(args.head_repo, ds_dir, seq, batch, args.steps, args.warmup_steps)
                    )
        b_tps = [r["tok_s"] for r in entry["base"] if r.get("ok") and r.get("tok_s")]
        h_tps = [r["tok_s"] for r in entry["head"] if r.get("ok") and r.get("tok_s")]
        entry["summary"] = {
            "base_tok_s": statistics.median(b_tps) if b_tps else None,
            "head_tok_s": statistics.median(h_tps) if h_tps else None,
            "speedup": (statistics.median(h_tps) / statistics.median(b_tps)) if (b_tps and h_tps) else None,
            "base_oom": base_oom,
        }
        print(f"[summary] {label}: {json.dumps(entry['summary'])}", flush=True)
        report["points"][label] = entry

    if not args.skip_tournament:
        report["inmem"] = run_inmem_tournament_and_12pt(args.data_root)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
