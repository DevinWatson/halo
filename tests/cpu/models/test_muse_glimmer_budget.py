"""The checkpoint-skip and replay budget of Muse Glimmer reads live free memory and decides without token constants."""

import pytest
import torch

from halo.models.families import muse_glimmer as mg

GIB = 1024**3
HIDDEN = 6656
LAYERS = 52


def _x_bytes(n_tokens: int) -> int:
    return n_tokens * HIDDEN * 2


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    for table in (
        mg._replay_headroom_bytes,
        mg._step_headroom_bytes,
        mg._replay_live_bytes,
        mg._gc_skip_count,
        mg._logged_budget,
    ):
        table.clear()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def test_headroom_is_free_memory_plus_cached_but_unused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (5 * GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 60 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 57 * GIB)
    assert mg._live_headroom(torch.device("cuda", 0)) == 8 * GIB


def test_the_step_budget_is_the_measured_per_token_growth():
    """3.38 MiB per token from the committed artifact's 61.05 GiB at 1,024 tokens and 77.97 GiB at 6,144."""
    assert pytest.approx(3.38 * 1024**2, rel=0.01) == mg._CKPT_STEP_BYTES_PER_TOKEN
    need = 4096 * mg._CKPT_STEP_BYTES_PER_TOKEN
    assert mg._step_fits(need, 4096)
    assert not mg._step_fits(need - 1, 4096)


def test_nothing_is_spent_when_the_checkpointed_step_does_not_fit():
    """At 8,192 tokens, 21 GiB free is below the 27 GiB the step itself needs, so no layer skips checkpointing."""
    assert not mg._step_fits(21 * GIB, 8192)
    assert mg._skippable_layers(21 * GIB, 8192, LAYERS, _x_bytes(8192)) == 0


def test_a_step_that_fits_with_no_room_over_still_skips_nothing():
    """At 6,144 tokens the step fits in 21 GiB, but full replay of 52 layers does not."""
    assert mg._step_fits(21 * GIB, 6144)
    assert mg._skippable_layers(21 * GIB, 6144, LAYERS, _x_bytes(6144)) == 0


def test_skipped_layers_grow_with_headroom_and_cap_at_the_layer_count():
    counts = [mg._skippable_layers(h * GIB, 2048, LAYERS, _x_bytes(2048)) for h in range(0, 61, 4)]
    assert counts == sorted(counts)
    assert counts[0] == 0
    assert counts[-1] == LAYERS
    assert 0 < mg._skippable_layers(25 * GIB, 2048, LAYERS, _x_bytes(2048)) < LAYERS


def test_replay_slack_falls_with_live_slots_and_rises_with_skipped_layers():
    x = _x_bytes(4096)
    base = mg._replay_slack(20 * GIB, 0, LAYERS, 0, x)
    assert mg._replay_slack(20 * GIB, GIB, LAYERS, 0, x) == base - GIB
    assert mg._replay_slack(20 * GIB, 0, LAYERS, 10, x) == base + 10 * x


def test_a_replay_slot_is_refused_when_the_step_does_not_fit_and_granted_when_there_is_room(monkeypatch):
    x_2d = torch.empty((8192, 1), dtype=torch.bfloat16)
    monkeypatch.setattr(mg, "_live_headroom", lambda device: 21 * GIB)
    assert mg._acquire_replay_lease(x_2d, 1024, 0, LAYERS) is None

    mg._replay_live_bytes.clear()
    monkeypatch.setattr(mg, "_live_headroom", lambda device: 60 * GIB)
    lease = mg._acquire_replay_lease(x_2d, 1024, 0, LAYERS)
    assert lease is not None
    assert mg._replay_live_bytes[0] == 1024
    lease.release()
    assert mg._replay_live_bytes[0] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
