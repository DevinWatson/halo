#!/usr/bin/env python
"""The live-memory rule that lets a family skip activation checkpointing, on the numbers Inkling-2-Mini registers."""

import pytest
import torch
import torch.nn as nn

from halo.models.families.inkling2 import (
    CHECKPOINTED_BYTES_PER_TOKEN,
    RESERVE_BYTES,
    UNCHECKPOINTED_EXTRA_BYTES_PER_TOKEN,
    apply_inkling2_patches,
)
from halo.models.gradient_checkpointing import (
    CheckpointSkipBudget,
    _skip_decisions,
    enable_scoped_gradient_checkpointing,
    find_checkpoint_skip_budget,
    install_recompute_scopes,
    register_checkpoint_skip_budget,
    should_skip_checkpoint,
    skippable_layers,
)
from halo.models.introspection.loops import layer_passes
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

GIB = 2**30
MIB = 2**20
BUDGET = CheckpointSkipBudget(
    checkpointed_bytes_per_token=4 * MIB, uncheckpointed_extra_bytes_per_token=6 * MIB, reserve_bytes=6 * GIB
)
INKLING2_MINI_BUDGET = CheckpointSkipBudget(
    CHECKPOINTED_BYTES_PER_TOKEN, UNCHECKPOINTED_EXTRA_BYTES_PER_TOKEN, RESERVE_BYTES
)


@pytest.mark.parametrize(
    ("n_tokens", "headroom_gib", "expected"),
    [
        (1024, 30, True),
        (2048, 30, True),
        (4096, 30, False),
        (1024, 16, True),
        (1024, 15, False),
        (0, 6, True),
        (1, 5, False),
    ],
)
def test_skip_needs_the_whole_forward_plus_the_reserve(n_tokens, headroom_gib, expected):
    assert should_skip_checkpoint(n_tokens, headroom_gib * GIB, BUDGET) is expected


def test_the_boundary_is_inclusive():
    need = 1000 * 10 * MIB + BUDGET.reserve_bytes
    assert should_skip_checkpoint(1000, need, BUDGET)
    assert not should_skip_checkpoint(1000, need - 1, BUDGET)


def test_skippable_layers_scales_prefix_and_keeps_long_sequences_checkpointed():
    headroom = 29 * GIB
    assert skippable_layers(1024, headroom, 48, INKLING2_MINI_BUDGET) == 48
    assert skippable_layers(2048, headroom, 48, INKLING2_MINI_BUDGET) == 48
    k_4k = skippable_layers(4096, headroom, 48, INKLING2_MINI_BUDGET)
    k_6k = skippable_layers(6144, headroom, 48, INKLING2_MINI_BUDGET)
    assert 12 <= k_4k < 48
    assert 4 <= k_6k < k_4k
    assert skippable_layers(8192, headroom, 48, INKLING2_MINI_BUDGET) == 0
    assert skippable_layers(16384, headroom, 48, INKLING2_MINI_BUDGET) == 0
    assert skippable_layers(1024, headroom, 0, INKLING2_MINI_BUDGET) == 0
    assert skippable_layers(0, RESERVE_BYTES, 48, INKLING2_MINI_BUDGET) == 48
    assert skippable_layers(0, RESERVE_BYTES - 1, 48, INKLING2_MINI_BUDGET) == 0


def test_the_budget_is_found_by_the_model_type_of_either_config_level():
    class _Config:
        def __init__(self, model_type, text=None):
            self.model_type = model_type
            self._text = text

        def get_text_config(self):
            return self._text or self

    register_checkpoint_skip_budget(("budget_test_text",), BUDGET)
    model = nn.Linear(1, 1)
    model.config = _Config("composite", _Config("budget_test_text"))
    assert find_checkpoint_skip_budget(model) is BUDGET
    model.config = _Config("other")
    assert find_checkpoint_skip_budget(model) is None
    assert find_checkpoint_skip_budget(nn.Linear(1, 1)) is None


def test_no_budget_leaves_the_checkpoint_function_without_a_skip():
    model = nn.Sequential(nn.Linear(1, 1))
    model[0]._gradient_checkpointing_func = lambda function, *args, **kwargs: function(*args, **kwargs)
    assert install_recompute_scopes(model) == 1
    assert not model._forward_pre_hooks


def _tiny_loop_run(k_skip: int, *, use_reentrant: bool, freeze_embeddings: bool):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    if freeze_embeddings:
        for name, param in model.named_parameters():
            param.requires_grad_(("self_attn." in name and ".linear." in name) or "lm_head" in name)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    decision = _skip_decisions[model]
    total_calls = sum(layer_passes(model.config))
    assert decision.num_calls == total_calls

    def force_skip(*_):
        decision.skip_count = k_skip

    model.register_forward_pre_hook(force_skip)
    body_calls = 0
    for layer in model.model.layers:
        layer.self_attn.register_forward_pre_hook(lambda *_: nonlocal_inc())

    def nonlocal_inc():
        nonlocal body_calls
        body_calls += 1

    input_ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(7)
    )
    logits = model(input_ids=input_ids).logits.float()
    logits.square().mean().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    assert all(g is not None for g in grads.values())
    return logits.detach(), grads, body_calls, total_calls


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
@pytest.mark.parametrize("freeze_embeddings", [False, True], ids=["full_grad", "lora_like_frozen_embed"])
def test_partial_prefix_skip_matches_full_checkpoint_on_looped_inkling2(use_reentrant, freeze_embeddings):
    ref_logits, ref_grads, ref_calls, total_calls = _tiny_loop_run(
        0, use_reentrant=use_reentrant, freeze_embeddings=freeze_embeddings
    )
    assert ref_calls == 2 * total_calls
    for k_skip in (1, 2, 4, total_calls - 1, total_calls):
        logits, grads, body_calls, _ = _tiny_loop_run(
            k_skip, use_reentrant=use_reentrant, freeze_embeddings=freeze_embeddings
        )
        assert body_calls == 2 * total_calls - k_skip
        torch.testing.assert_close(logits, ref_logits, rtol=1e-5, atol=1e-5)
        assert grads.keys() == ref_grads.keys()
        for name, grad in grads.items():
            torch.testing.assert_close(grad, ref_grads[name], rtol=1e-4, atol=1e-4, msg=f"k_skip={k_skip} {name}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
