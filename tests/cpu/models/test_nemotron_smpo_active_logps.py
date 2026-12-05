#!/usr/bin/env python
"""CPU unit tests for Nemotron-H Mamba-2 alignment helpers and active-token SMPO mean-logit identity."""

import pytest
import torch
import torch.nn as nn

from halo.models.families.nemotron_h import _sm90_ssd_aligned
from halo.trainers.preference.smpo import SMPOTrainer


def test_nemotron_ssd_alignment_and_cpu_smpo_fallback():
    aligned = torch.empty((2, 8, 16), dtype=torch.bfloat16)
    unaligned_width = torch.empty((2, 8, 12), dtype=torch.bfloat16)
    misaligned_view = torch.empty((2, 8, 18), dtype=torch.bfloat16)[:, :, 1:17]
    assert _sm90_ssd_aligned(aligned) is True
    assert _sm90_ssd_aligned(unaligned_width) is False
    assert _sm90_ssd_aligned(misaligned_view) is False

    # CPU inputs cleanly bypass the SM90+ SMPO fast path without loading any CUDA extension.
    trainer = object.__new__(SMPOTrainer)
    ids = torch.ones((2, 4), dtype=torch.long)
    mask = torch.ones((2, 4), dtype=torch.long)
    labels = torch.tensor([[-100, 3, 4, 5], [-100, -100, 2, 1]], dtype=torch.long)
    assert trainer._try_sm90_fused_concat_forward(nn.Linear(8, 8), ids, mask, labels, 1) is None


def test_nemotron_smpo_mean_logit_linear_identity():
    """Over active tokens, mean(hidden @ W.T) equals (mean_active_hidden @ mean_vocab_row(W))."""
    torch.manual_seed(23)
    hidden = torch.randn(4, 6, 16, dtype=torch.float32)
    weight = torch.randn(32, 16, dtype=torch.float32)
    loss_mask = torch.tensor(
        [[False, True, True, False, True, False], [False, False, True, True, True, True]] * 2,
        dtype=torch.bool,
    )
    full_logits = hidden @ weight.t()
    expected_chosen = full_logits[:2][loss_mask[:2]].mean()
    expected_rejected = full_logits[2:][loss_mask[2:]].mean()

    wm = weight.mean(dim=0)
    c_h = (loss_mask[:2].reshape(1, -1).float() @ hidden[:2].reshape(-1, 16)).squeeze(0)
    r_h = (loss_mask[2:].reshape(1, -1).float() @ hidden[2:].reshape(-1, 16)).squeeze(0)
    got_chosen = (c_h @ wm) / loss_mask[:2].sum().float()
    got_rejected = (r_h @ wm) / loss_mask[2:].sum().float()

    torch.testing.assert_close(got_chosen, expected_chosen, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(got_rejected, expected_rejected, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
