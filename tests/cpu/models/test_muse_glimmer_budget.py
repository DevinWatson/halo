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
    """1.13 MiB per token from the chunked-head artifact's 63.23 GiB at 8,192 tokens and 72.24 GiB at 16,384."""
    assert pytest.approx(1.126 * 1024**2, rel=0.01) == mg._CKPT_STEP_BYTES_PER_TOKEN
    need = 4096 * mg._CKPT_STEP_BYTES_PER_TOKEN
    assert mg._step_fits(need, 4096)
    assert not mg._step_fits(need - 1, 4096)


def test_nothing_is_spent_when_the_checkpointed_step_does_not_fit():
    """At 32,768 tokens, 21 GiB free is below the 36 GiB the step itself needs, so no layer skips checkpointing."""
    assert not mg._step_fits(21 * GIB, 32768)
    assert mg._skippable_layers(21 * GIB, 32768, LAYERS, _x_bytes(32768)) == 0
    assert mg._skippable_layers(21 * GIB, 0, LAYERS, 0) == 0


def test_a_step_that_fits_with_no_room_over_still_skips_nothing():
    """At 6,144, 8,192 and 16,384 tokens the step fits in 21 GiB, but full replay of 52 layers does not."""
    for n_tokens in (6144, 8192, 16384):
        assert mg._step_fits(21 * GIB, n_tokens)
        assert mg._skippable_layers(21 * GIB, n_tokens, LAYERS, _x_bytes(n_tokens)) == 0
    # 16,384 tokens leaves no replay slack at 21 GiB headroom so it stays pure checkpointed.
    assert mg._replay_slack(21 * GIB, 0, LAYERS, 0, _x_bytes(16384)) < 0


def test_mid_length_batches_get_replay_slack_under_clean_and_busy_headroom():
    """4k, 6k and 8k batches all get positive replay slack on an H100 (clean ~22 GiB and busy ~19 GiB)."""
    for headroom_gib in (22, 19):
        for n_tokens in (4096, 6144, 8192):
            assert mg._step_fits(headroom_gib * GIB, n_tokens)
            assert mg._replay_slack(headroom_gib * GIB, 0, LAYERS, 0, _x_bytes(n_tokens)) > 5 * GIB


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
    x_2d = torch.empty((32768, 1), dtype=torch.bfloat16)
    monkeypatch.setattr(mg, "_live_headroom", lambda device: 21 * GIB)
    assert mg._acquire_replay_lease(x_2d, 1024, 0, LAYERS) is None

    mg._replay_live_bytes.clear()
    monkeypatch.setattr(mg, "_live_headroom", lambda device: 60 * GIB)
    lease = mg._acquire_replay_lease(x_2d, 1024, 0, LAYERS)
    assert lease is not None
    assert mg._replay_live_bytes[0] == 1024
    lease.release()
    assert mg._replay_live_bytes[0] == 0


def test_tiered_replay_prioritizes_light_slots_across_all_layers_before_gu_base(monkeypatch):
    """When full 52-layer gu_base exceeds budget, all 52 layers get light slots first and leftover buys gu_base."""
    n_tokens = 4096
    x_2d = torch.empty((n_tokens, HIDDEN), dtype=torch.bfloat16)
    x_bytes = _x_bytes(n_tokens)
    qkvg = n_tokens * (4096 + 256 + 256 + 4096 + 192) * 2
    fa3 = n_tokens * (4096 * 2 + 32 * 4)
    oproj = n_tokens * (HIDDEN + 64) * 2
    mlp_light = n_tokens * (HIDDEN + 128 + 64) * 2
    gu_base = n_tokens * (2 * 19968) * 2
    assert qkvg + fa3 + oproj + mlp_light == mg._replay_light_bytes_per_layer(x_bytes)

    # 21 GiB headroom at 4096 tokens: 52x light (~10.56 GiB) fits, 52x full (~26.41 GiB) does not.
    monkeypatch.setattr(mg, "_live_headroom", lambda device: 21 * GIB)
    monkeypatch.setattr(mg, "_step_fits", lambda headroom, n: True)
    leases = []
    counts = {"qkvg": 0, "fa3": 0, "oproj": 0, "mlp_light": 0, "gu_base": 0}
    for layer in range(LAYERS):
        for name, sz in (("qkvg", qkvg), ("fa3", fa3), ("oproj", oproj)):
            if (lease := mg._acquire_replay_lease(x_2d, sz, layer, LAYERS)) is not None:
                leases.append(lease)
                counts[name] += 1
        reserve = max(0, LAYERS - 1 - layer) * mg._replay_light_bytes_per_layer(x_bytes)
        lease = mg._acquire_replay_lease(x_2d, mlp_light + gu_base, layer, LAYERS, reserve_bytes=reserve)
        if lease is not None:
            leases.append(lease)
            counts["mlp_light"] += 1
            counts["gu_base"] += 1
        elif (lease := mg._acquire_replay_lease(x_2d, mlp_light, layer, LAYERS)) is not None:
            leases.append(lease)
            counts["mlp_light"] += 1

    assert counts["qkvg"] == LAYERS
    assert counts["fa3"] == LAYERS
    assert counts["oproj"] == LAYERS
    assert counts["mlp_light"] == LAYERS
    assert 0 < counts["gu_base"] < LAYERS
    assert mg._replay_slack(21 * GIB, mg._replay_live_bytes[0], LAYERS, 0, x_bytes) >= 0
    for lease in leases:
        lease.release()
    assert mg._replay_live_bytes[0] == 0


def test_tiered_replay_skips_gu_base_when_light_tier_exceeds_budget(monkeypatch):
    """At 6144 tokens under tight budget, gu_base takes 0 leases so light slots cover the most layers."""
    n_tokens = 6144
    x_2d = torch.empty((n_tokens, HIDDEN), dtype=torch.bfloat16)
    x_bytes = _x_bytes(n_tokens)
    qkvg = n_tokens * (4096 + 256 + 256 + 4096 + 192) * 2
    fa3 = n_tokens * (4096 * 2 + 32 * 4)
    oproj = n_tokens * (HIDDEN + 64) * 2
    mlp_light = n_tokens * (HIDDEN + 128 + 64) * 2
    gu_base = n_tokens * (2 * 19968) * 2

    monkeypatch.setattr(mg, "_live_headroom", lambda device: 21 * GIB)
    monkeypatch.setattr(mg, "_step_fits", lambda headroom, n: True)
    leases = []
    counts = {"qkvg": 0, "fa3": 0, "oproj": 0, "mlp_light": 0, "gu_base": 0}
    for layer in range(LAYERS):
        for name, sz in (("qkvg", qkvg), ("fa3", fa3), ("oproj", oproj)):
            if (lease := mg._acquire_replay_lease(x_2d, sz, layer, LAYERS)) is not None:
                leases.append(lease)
                counts[name] += 1
        reserve = max(0, LAYERS - 1 - layer) * mg._replay_light_bytes_per_layer(x_bytes)
        lease = mg._acquire_replay_lease(x_2d, mlp_light + gu_base, layer, LAYERS, reserve_bytes=reserve)
        if lease is not None:
            leases.append(lease)
            counts["mlp_light"] += 1
            counts["gu_base"] += 1
        elif (lease := mg._acquire_replay_lease(x_2d, mlp_light, layer, LAYERS)) is not None:
            leases.append(lease)
            counts["mlp_light"] += 1

    assert counts["gu_base"] == 0
    assert counts["mlp_light"] >= 25
    assert mg._replay_slack(21 * GIB, mg._replay_live_bytes[0], LAYERS, 0, x_bytes) >= 0
    for lease in leases:
        lease.release()


def test_mlp_light_replay_matches_unreplayed_forward_and_backward_on_cpu(monkeypatch):
    """Pass-2 MLP replay without cached gu_base recomputes gu_base bit-identically and matches all gradients."""

    class _CpuSwiGLUStub:
        @staticmethod
        def muse_packed_swiglu_fwd_cuda(gu: torch.Tensor) -> torch.Tensor:
            g, u = gu.chunk(2, dim=-1)
            return torch.nn.functional.silu(g) * u

        @staticmethod
        def muse_packed_swiglu_bwd_cuda(
            dh: torch.Tensor, gu: torch.Tensor, need_h: bool, mask_d: torch.Tensor | None, inv_k: float
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            g, u = gu.chunk(2, dim=-1)
            sig = torch.sigmoid(g)
            silu_g = g * sig
            du = dh * silu_g
            dg = dh * u * (sig * (1.0 + g * (1.0 - sig)))
            h_rec = (silu_g * u) if need_h else None
            return torch.cat((dg, du), dim=-1), h_rec

    monkeypatch.setattr(mg, "get_muse_ptx_module", lambda: _CpuSwiGLUStub)
    torch.manual_seed(0)
    n_rows, h_dim, m_dim, r = 8, 16, 24, 4
    w_gu = torch.randn(2 * m_dim, h_dim)
    w_down = torch.randn(h_dim, m_dim)
    scales = (0.5, 0.5, 0.5)
    dout = torch.randn(1, n_rows, h_dim)

    def _run(use_light_replay: bool):
        x = torch.randn(1, n_rows, h_dim, requires_grad=True)
        a_g = torch.randn(r, h_dim, requires_grad=True)
        b_g = torch.randn(m_dim, r, requires_grad=True)
        a_u = torch.randn(r, h_dim, requires_grad=True)
        b_u = torch.randn(m_dim, r, requires_grad=True)
        a_d = torch.randn(r, m_dim, requires_grad=True)
        b_d = torch.randn(h_dim, r, requires_grad=True)
        params = (x, a_g, b_g, a_u, b_u, a_d, b_d)

        if not use_light_replay:
            out = mg._FusedGateUpSwiGLUDownLoRAFn.apply(
                x, w_gu, None, w_down, scales, (0.05, 0.05, 0.05), None, a_g, b_g, a_u, b_u, a_d, b_d
            )
            out.backward(dout)
            return out.detach(), [p.grad.detach().clone() for p in params]

        # Force Pass-1 light-only lease (deny full_need with reserve_bytes > 0, allow light_need with reserve_bytes == 0)
        def _fake_lease(x_2d, need_bytes, layer_idx, num_layers, *, reserve_bytes=0):
            return None if reserve_bytes > 0 else mg._ReplayLease(0, need_bytes)

        monkeypatch.setattr(mg, "_acquire_replay_lease", _fake_lease)
        slot: dict = {}
        with torch.no_grad():
            out1 = mg._FusedGateUpSwiGLUDownLoRAFn.apply(
                x,
                w_gu,
                None,
                w_down,
                scales,
                (0.05, 0.05, 0.05),
                (slot, False, 0, LAYERS),
                a_g,
                b_g,
                a_u,
                b_u,
                a_d,
                b_d,
            )
        assert "gu" not in slot
        assert {"out", "h_gu", "h_d", "_lease"}.issubset(slot)
        out2 = mg._FusedGateUpSwiGLUDownLoRAFn.apply(
            x,
            w_gu,
            None,
            w_down,
            scales,
            (0.05, 0.05, 0.05),
            (slot, True, 0, LAYERS),
            a_g,
            b_g,
            a_u,
            b_u,
            a_d,
            b_d,
        )
        assert not slot
        assert mg._replay_live_bytes.get(0, 0) == 0
        assert torch.equal(out1, out2.detach())
        out2.backward(dout)
        return out2.detach(), [p.grad.detach().clone() for p in params]

    torch.manual_seed(123)
    ref_out, ref_grads = _run(use_light_replay=False)
    torch.manual_seed(123)
    rep_out, rep_grads = _run(use_light_replay=True)

    assert torch.equal(ref_out, rep_out)
    for g_ref, g_rep in zip(ref_grads, rep_grads, strict=True):
        assert torch.equal(g_ref, g_rep)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
