"""Hopper RMSNorm and a chunked softcap cross-entropy for Inkling 2. The logits of each chunk of rows come from cuBLAS
matmuls; one row-wise kernel then produces the loss, the accuracy and the logit gradient in place."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from halo.kernels.inkling2_sm90_ptx_flash import _replay_pop, _replay_put, _replay_scope, get_inkling2_sm90_ext
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

DEFAULT_CHUNK_ROWS: int = 4096
_HALF_DTS = (torch.bfloat16, torch.float16)
get_core_ptx_ext = get_inkling2_sm90_ext


def _is_sharded_or_partial_dtensor(t: Any) -> bool:
    if type(t) is torch.Tensor:
        return False
    ps = getattr(t, "placements", None)
    return bool(
        ps and any(getattr(p, "is_shard", lambda: False)() or getattr(p, "is_partial", lambda: False)() for p in ps)
    )


def _unwrap_dtensor(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None or type(t) is torch.Tensor:
        return t
    return t.to_local() if (hasattr(t, "to_local") and not _is_sharded_or_partial_dtensor(t)) else t


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor | None, eps: float, w_off: float, mul_fp32: bool):
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x2, wc = x.contiguous().view(-1, x.shape[-1]), (w.contiguous() if w is not None else None)
        sc_r = _replay_scope()
        slot = sc_r.slot(_PTXRMSNormFn, "rn") if sc_r is not None else None
        cached = _replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached[0].shape == x2.shape and cached[0].dtype == x2.dtype:
            y, rstd = cached[0].detach(), cached[1].detach()
        else:
            y, rstd = ext.rmsnorm_fwd_cuda(x2, wc, float(eps), float(w_off), bool(mul_fp32))
            if slot is not None and not sc_r.is_recompute:
                _replay_put(slot, (y.detach(), rstd.detach()), x2.device, x2.size(0), y.nbytes + rstd.nbytes, 2)
        ctx.save_for_backward(x2, wc, rstd)
        ctx.meta = (x.shape, float(w_off), w is not None)
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x2, wc, rstd = ctx.saved_tensors
        osh, w_off, has_w = ctx.meta
        dy2, ndw = dy.contiguous().view(-1, osh[-1]), bool(has_w and ctx.needs_input_grad[1])
        dx, dw = ext.rmsnorm_bwd_cuda(dy2, x2, wc, rstd, w_off, ndw)
        if ndw and (dw is None or dw.numel() == 0):
            dw = (dy2.float() * (x2.float() * rstd.unsqueeze(-1))).sum(dim=0).to(wc.dtype)
        return dx.view(osh) if ctx.needs_input_grad[0] else None, dw if ndw else None, None, None, None


def ptx_rmsnorm(x, weight, eps: float, *, weight_offset: float = 0.0, mul_in_fp32: bool = True) -> torch.Tensor:
    xl, wl = _unwrap_dtensor(x), _unwrap_dtensor(weight)
    assert xl is not None
    return _PTXRMSNormFn.apply(xl, wl, float(eps), float(weight_offset), bool(mul_in_fp32))


def _accum_dw(dst: torch.Tensor, g: torch.Tensor, h: torch.Tensor, first: bool) -> None:
    gt = g.t()
    if dst.dtype == g.dtype:
        torch.mm(gt, h, out=dst) if first else dst.addmm_(gt, h)
    else:
        p = torch.mm(gt, h)
        dst.copy_(p) if first else dst.add_(p)


class _PTXCublasActiveSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, w, y, softcap, unpad_v, ignore_idx: int, red: str, chunk: int, comp_acc: bool):
        osh, H, full_v = h.shape, h.shape[-1], w.shape[0]
        hf, yf = h.reshape(-1, H), y.reshape(-1).to(torch.long)
        v_eff = int(unpad_v) if (unpad_v is not None and 0 < int(unpad_v) < full_v) else full_v
        w_eff = w[:v_eff] if v_eff < full_v else w
        gdt = torch.promote_types(hf.dtype, w_eff.dtype)
        adt = torch.float64 if gdt == torch.float64 else torch.float32
        use_split = gdt in _HALF_DTS and v_eff >= 64 and (v_eff % 8) != 0
        v_main, v_buf = ((v_eff // 64) * 64, ((v_eff + 63) // 64) * 64) if use_split else (v_eff, v_eff)
        mw, ndh, ndw = hf.shape[0], bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg = red in ("mean", "sum") and (ndh or ndw)
        big = hf.is_cuda and torch.cuda.get_device_properties(hf.device).total_memory >= 75 * (1024**3)
        budget = 1024 * 1024 * 1024 if (not ndw and big and 0 < mw <= 4096) else 512 * 1024 * 1024
        row_b = max(1, v_buf * torch.empty((), dtype=gdt).element_size())
        ec = max(1, min(int(chunk), max(64, ((budget // row_b) // 64) * 64)))
        wc = (w_eff if w_eff.dtype == gdt else w_eff.to(gdt)).contiguous()
        has_sc, scv = (softcap is not None and float(softcap) > 0.0), float(softcap or 1.0)
        loss_w = torch.zeros((mw,), device=hf.device, dtype=adt)
        corr_w = torch.zeros((mw,), device=hf.device, dtype=torch.float32) if comp_acc else None
        gh_w = torch.empty((mw, H), device=hf.device, dtype=gdt) if (wg and ndh) else None
        n_chunks = (mw + ec - 1) // ec if mw > 0 else 0
        gw_dt = adt if n_chunks > 1 else (gdt if (w.dtype == gdt and gdt in _HALF_DTS) else adt)
        gw_a = torch.zeros((v_eff, H), device=w.device, dtype=gw_dt) if (wg and ndw) else None
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        if mw > 0:
            br = min(mw, ec)
            brp = ((br + 7) // 8) * 8 if gdt in _HALF_DTS else br
            lbuf = torch.empty((brp, v_buf), device=hf.device, dtype=gdt)
            dhp = torch.empty((brp, H), device=hf.device, dtype=gdt) if (wg and ndh and gdt in _HALF_DTS) else None
            wm, wt = (wc[:v_main], wc[v_main:v_eff]) if use_split else (wc, None)
            for s in range(0, mw, ec):
                e = min(s + ec, mw)
                r = e - s
                hc, yc = (hf[s:e] if hf.dtype == gdt else hf[s:e].to(gdt)).contiguous(), yf[s:e].contiguous()
                rp = ((r + 7) // 8) * 8 if (gdt in _HALF_DTS and (r % 8) != 0) else r
                hg, lf = (F.pad(hc, (0, 0, 0, rp - r)) if rp > r else hc), lbuf[:rp]
                if use_split:
                    torch.mm(hg, wm.t(), out=lf[:, :v_main])
                    torch.mm(hg, wt.t(), out=lf[:, v_main:v_eff])  # type: ignore[union-attr]
                else:
                    torch.mm(hg, wc.t(), out=lf[:, :v_eff])
                lc, co = lf[:r, :v_eff], (corr_w[s:e] if corr_w is not None else None)
                ext.rowwise_softcap_ce_inplace_cuda(
                    lc, yc, loss_w[s:e], None, co, int(ignore_idx), int(v_eff), scv, has_sc, 1.0, False, False, wg
                )
                if wg and ndh and gh_w is not None:
                    dst = gh_w[s:e] if rp == r else dhp[:rp]  # type: ignore[index]
                    if use_split:
                        torch.mm(lf[:, :v_main], wm, out=dst)
                        dst.addmm_(lf[:, v_main:v_eff], wt)  # type: ignore[arg-type]
                    else:
                        torch.mm(lf[:, :v_eff], wc, out=dst)
                    if rp > r:
                        gh_w[s:e].copy_(dst[:r])
                if wg and ndw and gw_a is not None:
                    if use_split:
                        _accum_dw(gw_a[:v_main], lc[:, :v_main], hc, s == 0)
                        _accum_dw(gw_a[v_main:v_eff], lc[:, v_main:v_eff], hc, s == 0)
                    else:
                        _accum_dw(gw_a, lc, hc, s == 0)
            del lbuf
        vc = ((yf != ignore_idx) & (yf >= 0) & (yf < v_eff)).to(adt).sum() if (red == "mean" or comp_acc) else None
        has_acc = comp_acc and corr_w is not None and vc is not None
        acc = (
            (corr_w.sum() / vc.float().clamp(min=1.0)).detach()
            if has_acc
            else torch.empty(0, device=hf.device, dtype=torch.float32)
        )  # type: ignore[union-attr]
        ctx.mark_non_differentiable(acc)
        inv_d = (
            vc.clamp(min=1.0).reciprocal()
            if (red == "mean" and vc is not None)
            else torch.ones((), device=hf.device, dtype=adt)
        )
        ctx.save_for_backward(gh_w, gw_a, inv_d)
        ctx.meta = (osh, h.dtype, w.dtype, full_v, v_eff)
        return (loss_w.sum() * inv_d if red == "mean" else loss_w.sum()), acc

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor, _ga: Any):
        gh_w, gw_a, inv_d = ctx.saved_tensors
        osh, hdt, wdt, full_v, v_eff = ctx.meta
        sc = go.to(inv_d.dtype) * inv_d
        gh = (gh_w.to(inv_d.dtype) * sc).to(hdt).view(osh) if gh_w is not None else None
        gw = None
        if gw_a is not None:
            gwe = gw_a.mul_(sc.to(gw_a.dtype)) if gw_a.dtype == wdt else (gw_a * sc).to(wdt)
            gw = gwe if v_eff == full_v else F.pad(gwe, (0, 0, 0, full_v - v_eff))
        return gh, gw, None, None, None, None, None, None, None


def ptx_cublas_active_softcap_ce(hidden, weight, labels, softcap=None, ignore_index=LABEL_IGNORE_INDEX, **kw):
    hl, wl, yl = _unwrap_dtensor(hidden), _unwrap_dtensor(weight), _unwrap_dtensor(labels)
    assert hl is not None and wl is not None and yl is not None
    ra, ch = bool(kw.get("return_token_accuracy", False)), int(kw.get("chunk_rows", DEFAULT_CHUNK_ROWS))
    args = (hl, wl, yl, softcap, kw.get("unpadded_vocab_size"), int(ignore_index), kw.get("reduction", "mean"), ch, ra)
    loss, acc = _PTXCublasActiveSoftcapCEFn.apply(*args)
    return (loss, acc) if ra else loss


def causal_lm_ptx_softcap_loss(hidden_states, lm_head_weight, labels=None, **kw):
    sl = kw.get("shift_labels")
    if sl is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, sl = hidden_states[..., :-1, :], labels[..., 1:]
    nib, ra = kw.get("num_items_in_batch"), bool(kw.get("return_token_accuracy", False))
    ign, ch = int(kw.get("ignore_index", LABEL_IGNORE_INDEX)), int(kw.get("chunk_rows", DEFAULT_CHUNK_ROWS))
    red = "sum" if nib is not None else "mean"
    res = ptx_cublas_active_softcap_ce(
        hidden_states,
        lm_head_weight,
        sl,
        kw.get("softcap"),
        ign,
        chunk_rows=ch,
        return_token_accuracy=ra,
        unpadded_vocab_size=kw.get("unpadded_vocab_size"),
        reduction=red,
    )
    loss, acc = res if ra else (res, None)
    if nib is not None:
        rd = _unwrap_dtensor(nib) if isinstance(nib, torch.Tensor) else None
        denom = (
            rd.to(loss.device, loss.dtype)
            if rd is not None
            else torch.tensor(float(nib), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return (loss, acc) if ra else loss
