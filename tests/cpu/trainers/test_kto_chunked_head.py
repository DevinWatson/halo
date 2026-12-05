#!/usr/bin/env python
"""CPU parity pins for DistributedKTOTrainer's hidden-state HeadProjector loss, concatenated reference forward,
and right-padded Qwen3.5 SDPA mask specialization."""

import contextlib
import copy
import types
from collections import defaultdict

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import KTOConfig

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.preference.kto import DistributedKTOTrainer, _backbone_attention_mask, _right_pad_2d
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG


@pytest.fixture(scope="module")
def tiny_qwen3_tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-kto-tok")
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=256,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(["What is 2 + 2? The answer is 4.", "Wrong answer 9."], trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        chat_template="{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}",
    )
    tok.save_pretrained(path)
    return tok


def _tiny_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": "2 + 2?"}],
                "completion": [{"role": "assistant", "content": "4"}],
                "label": True,
            },
            {
                "prompt": [{"role": "user", "content": "3 + 3?"}],
                "completion": [{"role": "assistant", "content": "9"}],
                "label": False,
            },
            {
                "prompt": [{"role": "user", "content": "1 + 1?"}],
                "completion": [{"role": "assistant", "content": "2"}],
                "label": True,
            },
            {
                "prompt": [{"role": "user", "content": "4 + 4?"}],
                "completion": [{"role": "assistant", "content": "7"}],
                "label": False,
            },
        ]
    )


def test_chunked_kto_loss_and_grads_match_full_logits_trl(tiny_qwen3_tokenizer, tmp_path):
    torch.manual_seed(17)
    cfg = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": len(tiny_qwen3_tokenizer)})
    policy_chunked = Qwen3ForCausalLM(cfg)
    ref_chunked = Qwen3ForCausalLM(cfg)
    torch.manual_seed(29)
    with torch.no_grad():
        for p in ref_chunked.parameters():
            p.add_(0.05 * torch.randn_like(p))
    policy_full = copy.deepcopy(policy_chunked)
    ref_full = copy.deepcopy(ref_chunked)

    args = KTOConfig(
        output_dir=str(tmp_path / "kto"),
        max_steps=1,
        per_device_train_batch_size=4,
        beta=0.3,
        desirable_weight=1.25,
        undesirable_weight=0.75,
        bf16=False,
        use_cpu=True,
        save_strategy="no",
        report_to="none",
        max_length=64,
        dataset_num_proc=1,
        dataloader_num_workers=0,
    )
    args_full = copy.deepcopy(args)
    trainer_chunked = DistributedKTOTrainer(
        model=policy_chunked,
        ref_model=ref_chunked,
        args=args,
        train_dataset=_tiny_dataset(),
        processing_class=tiny_qwen3_tokenizer,
        parallelism_config=ParallelismConfig(),
    )
    trainer_full = DistributedKTOTrainer(
        model=policy_full,
        ref_model=ref_full,
        args=args_full,
        train_dataset=_tiny_dataset(),
        processing_class=tiny_qwen3_tokenizer,
        parallelism_config=ParallelismConfig(),
    )
    trainer_full._can_use_chunked_kto = lambda *_a, **_kw: False

    batch = next(iter(trainer_chunked.get_train_dataloader()))
    assert trainer_chunked._can_use_chunked_kto(trainer_chunked.model, batch, return_outputs=False) is True

    loss_chunked = trainer_chunked.compute_loss(trainer_chunked.model, batch)
    loss_full = trainer_full.compute_loss(trainer_full.model, batch)
    assert torch.allclose(loss_chunked, loss_full, atol=1e-5, rtol=1e-5)

    loss_chunked.backward()
    loss_full.backward()
    for (name, p_c), (_, p_f) in zip(policy_chunked.named_parameters(), policy_full.named_parameters(), strict=True):
        assert p_c.grad is not None and p_f.grad is not None, name
        assert torch.allclose(p_c.grad, p_f.grad, atol=1e-5, rtol=1e-4), name

    for metric_key in ("kl", "entropy", "logps/chosen", "logps/rejected", "rewards/chosen", "rewards/rejected"):
        assert (
            abs(trainer_chunked._metrics["train"][metric_key][-1] - trainer_full._metrics["train"][metric_key][-1])
            < 1e-4
        )


def test_right_pad_and_hybrid_sdpa_mask_gate():
    t = torch.tensor([[1, 2], [3, 4]])
    assert torch.equal(_right_pad_2d(t, 4, 9), torch.tensor([[1, 2, 9, 9], [3, 4, 9, 9]]))

    class _DummyQwen35(torch.nn.Module):
        def __init__(self, attn_impl: str):
            super().__init__()
            self.config = type("Cfg", (), {"model_type": "qwen3_5_text", "_attn_implementation": attn_impl})()

    right_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    left_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0]])
    mapped = _backbone_attention_mask(_DummyQwen35("sdpa"), right_mask)
    assert isinstance(mapped, dict) and mapped["full_attention"] is None
    assert torch.equal(mapped["linear_attention"], right_mask)
    assert torch.is_tensor(_backbone_attention_mask(_DummyQwen35("sdpa"), left_mask))
    assert torch.is_tensor(_backbone_attention_mask(_DummyQwen35("flash_attention_2"), right_mask))


def _bare_kto_trainer(policy: torch.nn.Module, ref: torch.nn.Module) -> DistributedKTOTrainer:
    trainer = object.__new__(DistributedKTOTrainer)
    trainer.model = policy
    trainer.ref_model = ref
    trainer.args = types.SimpleNamespace(gradient_checkpointing_kwargs=None)
    trainer.accelerator = types.SimpleNamespace(
        device=torch.device("cpu"),
        unwrap_model=lambda module: module,
        autocast=contextlib.nullcontext,
        gather_for_metrics=lambda tensor: tensor,
    )
    trainer.is_encoder_decoder = False
    trainer.aux_loss_enabled = False
    trainer._tp_size = 1
    trainer._pp_runner = None
    trainer.precompute_ref_logps = False
    trainer.calculate_KL = True
    trainer.loss_type = "kto"
    trainer.beta = 0.2
    trainer.desirable_weight = 1.25
    trainer.undesirable_weight = 0.75
    trainer.padding_value = 0
    trainer._total_train_tokens = 0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return trainer


def _kto_zero3_worker(rank: int, nprocs: int) -> None:
    del rank
    torch.manual_seed(17)
    cfg = Qwen3Config(
        **{**TINY_QWEN3_CONFIG, "vocab_size": 64, "tie_word_embeddings": False, "attn_implementation": "eager"}
    )
    base_policy = Qwen3ForCausalLM(cfg).train()
    base_ref = Qwen3ForCausalLM(cfg)
    torch.manual_seed(29)
    with torch.no_grad():
        for p in base_ref.parameters():
            p.add_(0.05 * torch.randn_like(p))
    base_ref.eval().requires_grad_(False)

    batch = {
        "input_ids": torch.tensor([[2, 4, 5, 6, 0], [2, 7, 8, 0, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long),
        "completion_mask": torch.tensor([[0, 0, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.long),
        "KL_input_ids": torch.tensor([[2, 4, 9, 0], [2, 7, 10, 11]], dtype=torch.long),
        "KL_attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long),
        "KL_completion_mask": torch.tensor([[0, 0, 1, 0], [0, 1, 1, 1]], dtype=torch.long),
        "label": torch.tensor([True, False], dtype=torch.bool),
    }

    unsharded_policy = copy.deepcopy(base_policy).train()
    unsharded_ref = copy.deepcopy(base_ref).eval().requires_grad_(False)
    trainer_unsharded = _bare_kto_trainer(unsharded_policy, unsharded_ref)
    expected_loss = trainer_unsharded.compute_loss(unsharded_policy, batch)
    expected_loss.backward()

    sharded_policy = copy.deepcopy(base_policy).train()
    sharded_ref = copy.deepcopy(base_ref).eval().requires_grad_(False)
    mp = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    mesh = init_device_mesh("cpu", (nprocs,))
    apply_fsdp2_per_layer(sharded_policy, mesh, mp, True, IdentityParamSet())
    apply_fsdp2_per_layer(sharded_ref, mesh, mp, True, IdentityParamSet())

    trainer_fsdp = _bare_kto_trainer(sharded_policy, sharded_ref)
    assert trainer_fsdp._can_use_chunked_kto(sharded_policy, batch, return_outputs=False) is True
    fsdp_loss = trainer_fsdp.compute_loss(sharded_policy, batch)
    torch.testing.assert_close(fsdp_loss, expected_loss, atol=1e-5, rtol=1e-5)
    fsdp_loss.backward()
    assert isinstance(sharded_policy.lm_head.weight, DTensor)
    for name in ("lm_head.weight", "model.embed_tokens.weight"):
        got = dict(sharded_policy.named_parameters())[name].grad.full_tensor()
        want = dict(unsharded_policy.named_parameters())[name].grad
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4, msg=name)


def test_chunked_kto_zero3_regathers_resharded_head():
    run_gloo_ranks(_kto_zero3_worker, 2, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
