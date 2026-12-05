#!/usr/bin/env python
"""CPU unit test for Gemma-4 attention QKV/QK and dense MLP gate_up linear packing and state_dict round-trip."""

import copy

import pytest
import torch
import torch.nn as nn

from halo.model_loading.liger.fused_modules import _GLU_MUL_ATTR, pack_gemma4_linears


def _tagged_attn_forward(self, x: torch.Tensor) -> torch.Tensor:
    return x


_tagged_attn_forward._halo_ptx_gemma4_attn = True  # type: ignore[attr-defined]


class Gemma4TextAttention(nn.Module):
    forward = _tagged_attn_forward

    def __init__(self, hidden: int = 32, *, k_eq_v: bool = False, is_kv_shared: bool = False):
        super().__init__()
        self.is_kv_shared_layer = is_kv_shared
        self.q_proj = nn.Linear(hidden, 32, bias=False)
        self.k_proj = nn.Linear(hidden, 16, bias=False)
        self.v_proj = None if k_eq_v else nn.Linear(hidden, 16, bias=False)


class Gemma4TextMLP(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 48):
        super().__init__()
        setattr(self, _GLU_MUL_ATTR, torch.tanh)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _DummyGemma4Root(nn.Module):
    def __init__(self):
        super().__init__()
        self.swa_attn = Gemma4TextAttention(k_eq_v=False, is_kv_shared=False)
        self.global_attn = Gemma4TextAttention(k_eq_v=True, is_kv_shared=False)
        self.shared_attn = Gemma4TextAttention(k_eq_v=False, is_kv_shared=True)
        self.mlp = Gemma4TextMLP()


def test_pack_gemma4_linears_packs_attention_and_mlp_and_roundtrips_state_dict():
    torch.manual_seed(11)
    unpacked = _DummyGemma4Root()
    packed = copy.deepcopy(unpacked)
    opt = torch.optim.AdamW(packed.parameters(), lr=1e-4)

    count = pack_gemma4_linears(packed, optimizer=opt, allow_cpu=True)
    assert count == 3
    assert hasattr(packed.swa_attn, "qkv_proj") and packed.swa_attn._halo_qkv_dims == (32, 16, 16)
    assert hasattr(packed.global_attn, "qkv_proj") and packed.global_attn._halo_qkv_dims == (32, 16)
    assert hasattr(packed.shared_attn, "q_proj") and not hasattr(packed.shared_attn, "qkv_proj")
    assert hasattr(packed.mlp, "gate_up_proj") and packed.mlp._halo_mlp_dims == (48, 48)

    x = torch.randn(2, 4, 32)
    g_got, u_got = packed.mlp.gate_up_proj(x).split(packed.mlp._halo_mlp_dims, dim=-1)
    torch.testing.assert_close(g_got, unpacked.mlp.gate_proj(x))
    torch.testing.assert_close(u_got, unpacked.mlp.up_proj(x))

    exported = packed.state_dict()
    assert set(exported) == set(unpacked.state_dict())
    for key, val in unpacked.state_dict().items():
        torch.testing.assert_close(exported[key], val)

    reloaded = _DummyGemma4Root()
    assert pack_gemma4_linears(reloaded, allow_cpu=True) == 3
    with torch.no_grad():
        for p in reloaded.parameters():
            p.zero_()
    reloaded.load_state_dict(exported, strict=True)
    torch.testing.assert_close(reloaded.swa_attn.qkv_proj.weight, packed.swa_attn.qkv_proj.weight)
    torch.testing.assert_close(reloaded.global_attn.qkv_proj.weight, packed.global_attn.qkv_proj.weight)
    torch.testing.assert_close(reloaded.mlp.gate_up_proj.weight, packed.mlp.gate_up_proj.weight)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
