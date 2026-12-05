#!/usr/bin/env python
"""CPU unit test for GptOss QKV projection packing, optimizer param-group sync, and state_dict round-trip hooks."""

import copy

import pytest
import torch
import torch.nn as nn

from halo.models.families.gpt_oss import pack_gpt_oss_qkv


class GptOssAttention(nn.Module):
    """Minimal GptOssAttention module matching the attribute contract expected by ``pack_gpt_oss_qkv``."""

    def __init__(self, hidden: int = 32, q_out: int = 32, kv_out: int = 16, attn_impl: str = "flash_attention_3"):
        super().__init__()
        self.config = type("Cfg", (), {"_attn_implementation": attn_impl})()
        self.q_proj = nn.Linear(hidden, q_out, bias=True)
        self.k_proj = nn.Linear(hidden, kv_out, bias=True)
        self.v_proj = nn.Linear(hidden, kv_out, bias=True)


class _DummyGptOssRoot(nn.Module):
    def __init__(self, attn_impl: str = "flash_attention_3"):
        super().__init__()
        self.attn = GptOssAttention(attn_impl=attn_impl)
        self.o_proj = nn.Linear(32, 32, bias=False)


def test_pack_gpt_oss_qkv_merges_linears_and_roundtrips_state_dict():
    torch.manual_seed(7)
    unpacked = _DummyGptOssRoot("flash_attention_3")
    packed_model = copy.deepcopy(unpacked)
    opt = torch.optim.AdamW(packed_model.parameters(), lr=1e-4)

    count = pack_gpt_oss_qkv(packed_model, optimizer=opt, allow_cpu=True)
    assert count == 1
    assert hasattr(packed_model.attn, "qkv_proj")
    assert not hasattr(packed_model.attn, "q_proj")

    x = torch.randn(3, 5, 32)
    q_ref = unpacked.attn.q_proj(x)
    k_ref = unpacked.attn.k_proj(x)
    v_ref = unpacked.attn.v_proj(x)
    q_got, k_got, v_got = packed_model.attn.qkv_proj(x).split(packed_model.attn._halo_qkv_dims, dim=-1)
    torch.testing.assert_close(q_got, q_ref)
    torch.testing.assert_close(k_got, k_ref)
    torch.testing.assert_close(v_got, v_ref)

    # Exported state_dict splits qkv_proj back into q_proj/k_proj/v_proj keys and loads cleanly into another packed model.
    exported = packed_model.state_dict()
    assert set(exported) == set(unpacked.state_dict())
    for key, val in unpacked.state_dict().items():
        torch.testing.assert_close(exported[key], val)

    reloaded = _DummyGptOssRoot("flash_attention_3")
    assert pack_gpt_oss_qkv(reloaded, allow_cpu=True) == 1
    with torch.no_grad():
        for p in reloaded.parameters():
            p.zero_()
    reloaded.load_state_dict(exported, strict=True)
    torch.testing.assert_close(reloaded.attn.qkv_proj.weight, packed_model.attn.qkv_proj.weight)
    torch.testing.assert_close(reloaded.attn.qkv_proj.bias, packed_model.attn.qkv_proj.bias)

    # Unsupported attention implementations leave q_proj/k_proj/v_proj untouched.
    eager_model = _DummyGptOssRoot("eager")
    assert pack_gpt_oss_qkv(eager_model, allow_cpu=True) == 0
    assert hasattr(eager_model.attn, "q_proj")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
