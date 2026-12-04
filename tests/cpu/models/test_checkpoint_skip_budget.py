#!/usr/bin/env python
"""The live-memory rule that lets a family skip activation checkpointing, on the numbers Inkling-2-Mini registers."""

import pytest
import torch.nn as nn

from halo.models.gradient_checkpointing import (
    CheckpointSkipBudget,
    find_checkpoint_skip_budget,
    install_recompute_scopes,
    register_checkpoint_skip_budget,
    should_skip_checkpoint,
)

GIB = 2**30
MIB = 2**20
BUDGET = CheckpointSkipBudget(
    checkpointed_bytes_per_token=4 * MIB, uncheckpointed_extra_bytes_per_token=6 * MIB, reserve_bytes=6 * GIB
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
