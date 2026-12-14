#!/usr/bin/env python
"""CPU tests for Inkling-2 3-tier replay leases and frozen MoE replay under partial prefix checkpoint skipping."""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import halo.kernels.inkling2_sm90_ptx_flash as ink_flash
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.gradient_checkpointing import (
    RecomputeScope,
    active_recompute_scope,
    counts_toward_expert_load,
    scoped_checkpoint_func,
)

GIB = 2**30


@pytest.fixture(autouse=True)
def _clean_replay_state():
    ink_flash.reset_replay_headroom()
    ink_flash._replay_live.clear()
    prev_getter = ink_flash._replay_budget_context_getter
    prev_scope_getter = ink_flash._recompute_scope_getter
    ink_flash.register_recompute_scope_getter(active_recompute_scope)
    ink_flash.register_replay_budget_context_getter(None)
    yield
    ink_flash.reset_replay_headroom()
    ink_flash._replay_live.clear()
    ink_flash.register_replay_budget_context_getter(prev_getter)
    ink_flash.register_recompute_scope_getter(prev_scope_getter)


def test_partial_skip_scales_tier_reservations_without_double_spending(monkeypatch):
    """After skipped prefix layers consume HBM, _replay_room reads post-skip headroom once and scales r0/r1 by rem_frac."""
    dev = torch.device("cuda", 0)
    n_tokens = 4096
    # Simulate post-skip headroom (e.g. 29.9 GiB initial minus ~15.9 GiB skipped activations = 14.0 GiB = 15.0e9 B).
    calls = []

    def fake_headroom(_dev):
        calls.append(1)
        return 15_000_000_000

    monkeypatch.setattr(ink_flash, "device_headroom_bytes", fake_headroom)
    # total_budget = 15.0e9 - 4096*2.2e6 (9.0112e9) - 2.6e9 = 3.3888e9 B.
    # At rem_frac=1.0, r0 = 4096*1.1e6 = 4.5056e9 > total_budget -> Tier 1 gets 0.
    assert not ink_flash._replay_room(dev, n_tokens, 500_000_000, tier=1)
    assert len(calls) == 1

    # At rem_frac=0.5 (half layers skipped), r0 = 2.2528e9 -> Tier 1 gets 1.136e9 B within the SAME total_budget!
    ink_flash.register_replay_budget_context_getter(lambda: (0.5, 0))
    slot = {}
    assert ink_flash.replay_put(slot, "moe", dev, n_tokens, 1_000_000_000, tier=1)
    assert ink_flash.replay_live_total(0) == 1_000_000_000
    # Total budget ceiling (3.3888e9) is never exceeded even across Tier 0 + Tier 1.
    assert not ink_flash._replay_room(dev, n_tokens, 2_500_000_000, tier=0)
    assert ink_flash._replay_room(dev, n_tokens, 2_000_000_000, tier=0)
    # Releasing all leases clears cached headroom for the next microbatch.
    assert ink_flash.replay_pop(slot, True) == "moe"
    assert ink_flash.replay_live_total(0) == 0
    assert 0 not in ink_flash._replay_headroom_bytes


def test_replay_room_avoids_headroom_query_storm_within_scope(monkeypatch):
    """When total_budget <= 0, _replay_room queries device_headroom_bytes once per scope, not on every op."""
    dev = torch.device("cuda", 0)
    queries = []

    def fake_headroom(_dev):
        queries.append(1)
        return 10_000_000_000

    monkeypatch.setattr(ink_flash, "device_headroom_bytes", fake_headroom)
    scope1, scope2 = RecomputeScope(), RecomputeScope()
    with scope1:
        for _ in range(12):
            assert not ink_flash._replay_room(dev, 4096, 1_000_000, tier=0)
    assert len(queries) == 1
    # Next scope (or next microbatch) re-samples fresh headroom.
    with scope2:
        assert not ink_flash._replay_room(dev, 4096, 1_000_000, tier=0)
    assert len(queries) == 2


def test_replay_put_overwrite_releases_previous_lease(monkeypatch):
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(ink_flash, "device_headroom_bytes", lambda _d: 32 * GIB)
    slot = {}
    assert ink_flash.replay_put(slot, "a", dev, 4096, 100_000_000, tier=1)
    assert ink_flash.replay_live_total(0) == 100_000_000
    assert ink_flash.replay_put(slot, "b", dev, 4096, 200_000_000, tier=1)
    assert ink_flash.replay_live_total(0) == 200_000_000
    assert ink_flash.replay_pop(slot, True) == "b"
    assert ink_flash.replay_live_total(0) == 0


class _DummyReplayMoE(EPInkling2MoELayer):
    """Minimal harness exercising EPInkling2MoELayer.forward's replay/load-count branching on CPU."""

    def __init__(self, *, allow_replay_put: bool = True):
        nn.Module.__init__(self)
        self.training = True
        self.allow_replay_put = allow_replay_put
        self.load_events: list[bool] = []
        self.super_calls = 0
        self.replay_calls = 0
        self.pass1_calls = 0
        self.scale = nn.Parameter(torch.ones(1))

    def _can_frozen_moe_replay(self, flat: torch.Tensor) -> bool:
        return True

    def _record_expert_load(self, indices: torch.Tensor) -> None:
        if self.training and counts_toward_expert_load():
            self.load_events.append(True)

    def _run_frozen_moe_pass1(self, flat: torch.Tensor, record_load: bool = True):
        self.pass1_calls += 1
        topk = torch.zeros((flat.shape[0], 2), dtype=torch.long)
        if record_load:
            self._record_expert_load(topk)
        out = flat.detach() * 2.0
        payload = (out, flat.detach(), flat.detach(), flat.detach(), topk, topk, topk, topk, topk, topk, topk)
        return out, payload

    def _replay_frozen_moe(self, flat: torch.Tensor, cached: tuple) -> torch.Tensor:
        self.replay_calls += 1
        return flat * 2.0


@pytest.mark.parametrize("k_skip", [0, 2, 4])
@pytest.mark.parametrize("replay_hit", [True, False])
def test_partial_skip_moe_load_counts_and_grads(monkeypatch, k_skip: int, replay_hit: bool):
    """Across k_skip in {0, partial, all} and replay hit/miss, expert load counts once per call and grads are exact."""
    total_calls = 4
    moe = _DummyReplayMoE()

    def _fake_super_forward(self, h, **kw):
        self.super_calls += 1
        self._record_expert_load(torch.zeros((h.shape[0], 2), dtype=torch.long))
        return h * 2.0

    monkeypatch.setattr(EPGroupLimitedMoELayerBase, "forward", _fake_super_forward)
    monkeypatch.setattr(
        "halo.distributed.expert_parallel.families.inkling2.replay_put",
        lambda slot, val, dev, nt, nb, tier=0: (slot.__setitem__("v", val) or True) if replay_hit else False,
    )

    ckpt_run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))
    lora_w = nn.Parameter(torch.ones(4, 4))
    x = torch.ones(2, 4, requires_grad=True)
    h = x
    for idx in range(total_calls):

        def layer_fn(inp):
            return moe(inp @ lora_w)

        h = layer_fn(h) if idx < k_skip else ckpt_run(layer_fn, h)

    h.sum().backward()
    assert len(moe.load_events) == total_calls, f"expected {total_calls} load records, got {len(moe.load_events)}"
    assert x.grad is not None and torch.allclose(x.grad, torch.full_like(x, float((2 * 4) ** total_calls)))
    assert lora_w.grad is not None and lora_w.grad.abs().sum().item() > 0


def test_suppress_replay_inside_scope_does_not_take_skipped_branch(monkeypatch):
    """Under suppress_replay() inside a RecomputeScope, forward falls back to super() instead of the skipped path."""

    def _fake_super_forward(self, h, **kw):
        self.super_calls += 1
        return h * 3.0

    monkeypatch.setattr(EPGroupLimitedMoELayerBase, "forward", _fake_super_forward)
    moe = _DummyReplayMoE()
    x = torch.ones(2, 4, requires_grad=True)
    scope = RecomputeScope()
    with scope, ink_flash.suppress_replay():
        out = moe(x)
    assert moe.super_calls == 1
    assert moe.pass1_calls == 0
    assert torch.allclose(out, x * 3.0)


def test_skipped_layer_without_input_grad_skips_replay_autograd_node():
    """When flat.requires_grad is False in an uncheckpointed call, _replay_frozen_moe is bypassed."""
    moe = _DummyReplayMoE()
    x = torch.ones(2, 4, requires_grad=False)
    out = moe(x)
    assert moe.pass1_calls == 1
    assert moe.replay_calls == 0
    assert not out.requires_grad
    assert len(moe.load_events) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
