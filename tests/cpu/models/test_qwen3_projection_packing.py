"""The Hopper Qwen3 fusions pack the QKV and the gate/up projections into one weight each. Packing keeps the checkpoint
names and values, and leaves a layer unpacked when one of the projections it would merge does not train. The kernels
themselves run in ``tests/gpu``."""

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3 import modeling_qwen3

from halo.models.families.qwen3_sm90_ptx import _fuse_dense_attn, _fuse_dense_mlp

HEAD_DIM = 128


def _layer() -> modeling_qwen3.Qwen3DecoderLayer:
    config = Qwen3Config(
        hidden_size=2 * HEAD_DIM,
        intermediate_size=4 * HEAD_DIM,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=HEAD_DIM,
        vocab_size=64,
    )
    return modeling_qwen3.Qwen3DecoderLayer(config, 0)


def test_packing_keeps_the_checkpoint_names_and_values():
    layer = _layer()
    before = {name: value.clone() for name, value in layer.state_dict().items()}
    assert _fuse_dense_attn(layer.self_attn)
    assert _fuse_dense_mlp(layer.mlp)
    after = layer.state_dict()
    assert after.keys() == before.keys()
    for name, value in before.items():
        torch.testing.assert_close(after[name], value, rtol=0, atol=0)
    parameter_names = {name for name, _ in layer.named_parameters()}
    assert {"self_attn.qkv_weight", "mlp.gate_up_weight"} <= parameter_names
    assert not {"self_attn.q_proj.weight", "mlp.gate_proj.weight"} & parameter_names


def test_a_stock_state_dict_loads_into_a_packed_layer():
    packed, stock = _layer(), _layer()
    assert _fuse_dense_attn(packed.self_attn)
    assert _fuse_dense_mlp(packed.mlp)
    packed.load_state_dict(stock.state_dict())
    torch.testing.assert_close(
        packed.state_dict()["self_attn.k_proj.weight"], stock.self_attn.k_proj.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(packed.state_dict()["mlp.up_proj.weight"], stock.mlp.up_proj.weight, rtol=0, atol=0)


@pytest.mark.parametrize("frozen", ["q_proj", "k_proj", "v_proj"])
def test_a_frozen_attention_projection_leaves_the_layer_unpacked(frozen):
    layer = _layer()
    getattr(layer.self_attn, frozen).weight.requires_grad_(False)
    assert not _fuse_dense_attn(layer.self_attn)
    assert not hasattr(layer.self_attn, "qkv_weight")
    assert hasattr(layer.self_attn, frozen)


@pytest.mark.parametrize("frozen", ["gate_proj", "up_proj"])
def test_a_frozen_mlp_projection_leaves_the_layer_unpacked(frozen):
    layer = _layer()
    getattr(layer.mlp, frozen).weight.requires_grad_(False)
    assert not _fuse_dense_mlp(layer.mlp)
    assert not hasattr(layer.mlp, "gate_up_weight")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
