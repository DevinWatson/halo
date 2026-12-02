"""CPU unit tests for Meta Muse Glimmer PTX eager parity, packed weight state_dict unaliasing, and DeferredClipAdamW."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.muse_sm90_ptx import (
    muse_gate_sigmoid_mul,
    muse_packed_swiglu,
    muse_post_norm_res_pre_norm,
    muse_qknorm_rope_bshd,
    muse_rmsnorm,
    muse_softcap_flce,
)
from halo.models.families.muse_glimmer import _unalias_packed_state_dict
from halo.models.head_transform import HeadTransform, MuseHeadTransform
from halo.optimizers.param_groups import _DeferredClipFusedAdamW


@pytest.mark.cpu
def test_muse_glimmer_head_transform():
    text_cfg = SimpleNamespace(output_multiplier=0.19611613513818404, final_logit_softcapping=20.0)
    cfg = SimpleNamespace(text_config=text_cfg, get_text_config=lambda: text_cfg)
    t = MuseHeadTransform.transform(cfg)
    assert t == HeadTransform(logit_scale=0.19611613513818404, softcap=20.0)
    logits = torch.randn(2, 4, 16)
    expected = torch.tanh(logits * 0.19611613513818404 / 20.0) * 20.0
    assert torch.allclose(t.scale_logits(logits), expected, atol=1e-6)


@pytest.mark.cpu
def test_muse_kernels_cpu_eager_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64)
    w = torch.randn(64)
    y = muse_rmsnorm(x, w, 1e-5, 1.0)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w)
    assert torch.allclose(y, ref, atol=1e-5)

    sub, res = torch.randn(2, 8, 64), torch.randn(2, 8, 64)
    wp, wq = torch.randn(64), torch.randn(64)
    hn, yp = muse_post_norm_res_pre_norm(sub, res, wp, wq, 1e-8, 1e-5, 1.0)
    h_ref = res + muse_rmsnorm(sub, wp, 1e-8, 1.0)
    assert torch.allclose(hn, h_ref, atol=1e-5)
    assert torch.allclose(yp, muse_rmsnorm(h_ref, wq, 1e-5, 1.0), atol=1e-5)

    q, k, v = torch.randn(2, 8, 4, 16), torch.randn(2, 8, 2, 16), torch.randn(2, 8, 2, 16)
    ang = torch.randn(2, 8, 16)
    qo, ko = muse_qknorm_rope_bshd(q, k, torch.cos(ang), torch.sin(ang), 1e-5, 3.87)
    assert qo.shape == q.shape and ko.shape == k.shape
    qn, kn, vo = muse_qknorm_rope_bshd(q, k, None, None, 1e-5, 3.87, v_bshd=v)
    assert torch.allclose(qn, muse_rmsnorm(q, None, 1e-5, 0.0) * 3.87, atol=1e-5)
    assert torch.allclose(kn, muse_rmsnorm(k, None, 1e-5, 0.0), atol=1e-5) and torch.equal(vo, v)

    a, g = torch.randn(2, 8, 32), torch.randn(2, 8, 32)
    assert torch.allclose(muse_gate_sigmoid_mul(a, g), a * torch.sigmoid(g), atol=1e-6)
    gu = torch.randn(2, 8, 64)
    assert torch.allclose(muse_packed_swiglu(gu), F.silu(gu[..., :32]) * gu[..., 32:], atol=1e-6)

    h = torch.randn(2, 9, 32, requires_grad=True)
    w_lm = torch.randn(64, 32)
    labels = torch.randint(0, 64, (2, 9))
    labels[:, :3] = -100
    loss, acc = muse_softcap_flce(h, w_lm, labels, logit_scale=0.19611613513818404, softcap=20.0)
    loss.backward()
    assert loss.isfinite() and 0.0 <= float(acc) <= 1.0 and h.grad is not None and h.grad.isfinite().all()


@pytest.mark.cpu
def test_zero_copy_packed_weight_and_deferred_adamw():
    parent = nn.Module()
    parent.m1 = nn.Linear(16, 8, bias=False)
    parent.m2 = nn.Linear(16, 4, bias=False)
    orig1, orig2 = parent.m1.weight.detach().clone(), parent.m2.weight.detach().clone()
    packed = torch.empty((12, 16), dtype=orig1.dtype)
    packed[:8].copy_(orig1)
    packed[8:].copy_(orig2)
    parent.m1.weight.data, parent.m2.weight.data = packed[:8], packed[8:]
    parent._muse_packed_gu = packed
    parent._register_state_dict_hook(_unalias_packed_state_dict)
    sd = parent.state_dict()
    assert torch.equal(sd["m1.weight"], orig1) and torch.equal(sd["m2.weight"], orig2)
    assert packed.untyped_storage().data_ptr() not in {t.untyped_storage().data_ptr() for t in sd.values()}

    p = nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt = _DeferredClipFusedAdamW([p], lr=1e-2, weight_decay=0.0)
    p.grad = torch.ones(8, dtype=torch.float32)
    opt.defer_grad_scale(torch.tensor(0.5))
    opt.step()
    assert torch.all(p.data < 1.0)
