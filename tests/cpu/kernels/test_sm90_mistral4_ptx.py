"""Numerical forward/backward parity and fallback tests for Mistral Small 4 MLA and router kernels."""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import sm90_mistral4_ptx as m4


def _ref_router_softmax_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(logits.float(), dim=-1)
    scores = probs.detach() + (bias.float() if bias is not None else 0.0)
    idx = torch.topk(scores, top_k, dim=-1, sorted=True).indices
    weights = probs.gather(-1, idx)
    if norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return idx, weights * routed_scaling_factor


def _ref_mla_prep_qkv(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    k_rot_shared: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    position_ids: torch.Tensor | None,
    nope_dim: int,
    rot_dim: int,
    v_dim: int,
    v_pad_dim: int,
    interleaved: bool,
    deinterleave_out: bool,
    beta: float,
    orig_max_pe: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seqlen, n_heads, _ = q_bshd.shape
    half = rot_dim // 2
    c = cos[:, :seqlen, :].float()
    s = sin[:, :seqlen, :].float()
    c0, s0 = c[..., :half], s[..., :half]
    c1, s1 = (c0, s0) if c.shape[-1] == half else (c[..., half:rot_dim], s[..., half:rot_dim])

    def _rot(x: torch.Tensor, has_heads: bool) -> torch.Tensor:
        xf = x.float()
        x0, x1 = (xf[..., 0::2], xf[..., 1::2]) if interleaved else (xf[..., :half], xf[..., half:])
        cc0, ss0 = (c0.unsqueeze(2), s0.unsqueeze(2)) if has_heads else (c0, s0)
        cc1, ss1 = (c1.unsqueeze(2), s1.unsqueeze(2)) if has_heads else (c1, s1)
        y0 = x0 * cc0 - x1 * ss0
        y1 = x1 * cc1 + x0 * ss1
        if interleaved and not deinterleave_out:
            return torch.stack((y0, y1), dim=-1).flatten(-2)
        return torch.cat((y0, y1), dim=-1)

    q_nope = q_bshd[..., :nope_dim].float()
    q_rot = _rot(q_bshd[..., nope_dim : nope_dim + rot_dim], has_heads=True)
    if position_ids is not None and beta != 0.0 and orig_max_pe > 0.0:
        bucket = torch.floor(position_ids.float() / orig_max_pe)
        qsc = (1.0 + beta * torch.log(1.0 + bucket)).unsqueeze(-1).unsqueeze(-1)
        q_nope = q_nope * qsc
        q_rot = q_rot * qsc

    k_nope = kv_bshd[..., :nope_dim].float()
    k_rot = _rot(k_rot_shared[..., :rot_dim], has_heads=False).unsqueeze(2).expand(bsz, seqlen, n_heads, rot_dim)
    v = kv_bshd[..., nope_dim : nope_dim + v_dim].float()
    if v_pad_dim > v_dim:
        v = F.pad(v, (0, v_pad_dim - v_dim))
    q_out = torch.cat((q_nope, q_rot), dim=-1).transpose(1, 2)
    k_out = torch.cat((k_nope, k_rot), dim=-1).transpose(1, 2)
    return q_out, k_out, v.transpose(1, 2)


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available() and m4.get_mistral4_ptx_ext() is not None:
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
def test_router_softmax_topk_numerical_parity(device: str, norm_topk_prob: bool, use_bias: bool):
    """Non-vacuous forward & backward parity using random upstream gradients (never w.sum())."""
    torch.manual_seed(42)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    logits = torch.randn((32, 128), device=device, dtype=dtype, requires_grad=True)
    logits_ref = logits.detach().float().clone().requires_grad_(True)
    bias = torch.randn((128,), device=device, dtype=torch.float32) * 0.05 if use_bias else None

    idx, weights = m4.ptx_mistral4_router_softmax_topk(
        logits, bias, top_k=4, norm_topk_prob=norm_topk_prob, routed_scaling_factor=2.5
    )
    idx_ref, weights_ref = _ref_router_softmax_topk(
        logits_ref, bias, top_k=4, norm_topk_prob=norm_topk_prob, routed_scaling_factor=2.5
    )

    assert torch.equal(idx, idx_ref)
    torch.testing.assert_close(weights.float(), weights_ref.float(), atol=1e-4, rtol=1e-3)

    # Non-uniform upstream grad so renormalized top-k weights have non-zero gradients wrt logits.
    grad_w = torch.randn_like(weights_ref)
    (weights.float() * grad_w).sum().backward()
    (weights_ref * grad_w).sum().backward()

    assert logits.grad is not None and logits_ref.grad is not None
    assert logits_ref.grad.abs().max().item() > 1e-2, "upstream gradient must be non-vacuous"
    atol = 2e-3 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(logits.grad.float(), logits_ref.grad.float(), atol=atol, rtol=1e-2)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("out_bshd", [False, True])
def test_mla_prep_qkv_numerical_parity(device: str, out_bshd: bool):
    """Forward and backward numerical parity for MLA Q/K/V prep (RoPE, Llama-4 log-scale, V-pad/slice)."""
    torch.manual_seed(7)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    bsz, seqlen, heads = 2, 16, 8
    q = torch.randn((bsz, seqlen, heads, 192), device=device, dtype=dtype, requires_grad=True)
    kv = torch.randn((bsz, seqlen, heads, 256), device=device, dtype=dtype, requires_grad=True)
    kr = torch.randn((bsz, seqlen, 64), device=device, dtype=dtype, requires_grad=True)
    q_ref = q.detach().float().clone().requires_grad_(True)
    kv_ref = kv.detach().float().clone().requires_grad_(True)
    kr_ref = kr.detach().float().clone().requires_grad_(True)

    angles = torch.randn((1, seqlen, 64), device=device, dtype=torch.float32)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)
    pos = (torch.arange(seqlen, device=device, dtype=torch.long) * 1024).unsqueeze(0).expand(bsz, -1)

    qo, ko, vo = m4.ptx_mistral4_mla_prep_qkv(
        q,
        kv,
        kr,
        cos,
        sin,
        position_ids=pos,
        nope_dim=128,
        rot_dim=64,
        v_dim=128,
        v_pad_dim=192,
        interleaved=True,
        deinterleave_out=True,
        out_bshd=out_bshd,
        beta=0.1,
        orig_max_pe=8192.0,
    )
    vc = m4.ptx_slice_pad_last_dim(vo, 128)

    qo_ref, ko_ref, vo_ref = _ref_mla_prep_qkv(
        q_ref,
        kv_ref,
        kr_ref,
        cos.float(),
        sin.float(),
        position_ids=pos,
        nope_dim=128,
        rot_dim=64,
        v_dim=128,
        v_pad_dim=192,
        interleaved=True,
        deinterleave_out=True,
        beta=0.1,
        orig_max_pe=8192.0,
    )
    vc_ref = vo_ref[..., :128]

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(qo.float(), qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko.float(), ko_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(vo.float(), vo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(vc.float(), vc_ref, atol=atol, rtol=rtol)

    dq = torch.randn_like(qo_ref)
    dk = torch.randn_like(ko_ref)
    dv = torch.randn_like(vc_ref)
    (qo.float() * dq).sum().add((ko.float() * dk).sum()).add((vc.float() * dv).sum()).backward()
    (qo_ref * dq).sum().add((ko_ref * dk).sum()).add((vc_ref * dv).sum()).backward()

    for actual, ref in ((q.grad, q_ref.grad), (kv.grad, kv_ref.grad), (kr.grad, kr_ref.grad)):
        assert actual is not None and ref is not None
        torch.testing.assert_close(actual.float(), ref, atol=atol * 2, rtol=rtol * 2)


def test_get_mistral4_ptx_ext_compile_failure_falls_back_gracefully(monkeypatch, caplog, tmp_path):
    """A missing nvcc/ninja or build error logs once, caches None, and falls back without crashing."""
    monkeypatch.setattr(m4, "_ext_module", False)
    monkeypatch.setattr(m4, "_fallback_logged", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(m4, "_current_cuda_capability", lambda: (9, 0))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))

    def _boom(**_kwargs):
        raise RuntimeError("simulated nvcc failure")

    monkeypatch.setattr(m4, "load_inline", _boom)

    with caplog.at_level(logging.INFO, logger=m4.logger.name):
        assert m4.get_mistral4_ptx_ext() is None
        assert m4.get_mistral4_ptx_ext() is None

    fallback_lines = [r.message for r in caplog.records if "extension build failed" in r.message]
    assert len(fallback_lines) == 1
