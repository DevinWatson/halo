"""Parity and edge-case pins for batched Arrow-native raw-text tokenization and single-process Parquet loading."""

import logging
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_dataset
from datasets.table import InMemoryTable
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import batched_text_tokenization as btt
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source
from halo.model_loading import tokenizer_backend as tb

_WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "omega", "12345", "Ünïcodé", "🚀")
_EOS = "<eos>"


@pytest.fixture(scope="module")
def tiny_bpe_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-bpe")
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=[_EOS, "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    rng = random.Random(7)
    corpus = [" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(2, 24))) for _ in range(64)]
    backend.train_from_iterator(corpus, trainer)
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=_EOS, pad_token="<pad>").save_pretrained(path)
    return path


def _reference_rows(texts: list[str | None], tokenizer, config: PreprocessingConfig) -> dict[str, list[list[int]]]:
    proc = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    ids, masks = [], []
    for text in texts:
        out = proc({config.text_field: text})
        if out["input_ids"] and any(out["attention_mask"]):
            ids.append(out["input_ids"])
            masks.append(out["attention_mask"])
    return {"input_ids": ids, "attention_mask": masks}


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_batched_text_tokenization_matches_row_processor(tiny_bpe_dir, append_eos, pack_sequences, num_proc):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_bpe_dir))
    rng = random.Random(11)
    texts = [
        "",
        "short doc",
        *[" ".join(rng.choice(_WORDS) for _ in range(rng.randrange(1, 40))) for _ in range(40)],
        "",
    ]
    chunks = [pa.array(texts[:15], type=pa.string()), pa.array(texts[15:], type=pa.string())]
    dataset = Dataset(InMemoryTable(pa.Table.from_arrays([pa.chunked_array(chunks)], names=["text"])))
    config = PreprocessingConfig(
        model_name_or_path=str(tiny_bpe_dir),
        mode="text",
        max_length=16,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config)
    expected = _reference_rows(texts, tokenizer, config)

    assert tokenized["input_ids"] == expected["input_ids"]
    assert tokenized["attention_mask"] == expected["attention_mask"]


def test_batched_text_tokenization_honors_selected_indices(tiny_bpe_dir):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_bpe_dir))
    texts = ["alpha beta", "gamma delta epsilon", "theta lambda", "omega 12345"]
    dataset = Dataset.from_dict({"text": texts}).select([3, 1])
    config = PreprocessingConfig(model_name_or_path=str(tiny_bpe_dir), mode="text", max_length=12, num_proc=1)

    tokenized = tokenize_dataset(dataset, tokenizer, config)
    expected = _reference_rows([texts[3], texts[1]], tokenizer, config)

    assert tokenized["input_ids"] == expected["input_ids"]
    assert tokenized["attention_mask"] == expected["attention_mask"]


def test_batched_text_tokenization_rejects_divergent_gigatoken_and_falls_back(tiny_bpe_dir, monkeypatch):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_bpe_dir))

    class _BadGigatoken:
        gigatoken_rs = object()

        class Tokenizer:
            def __init__(self, _src):
                pass

            def encode(self, _text):
                return pa.array([999_999]).to_numpy()

    monkeypatch.setattr(tb, "gigatoken", _BadGigatoken())
    assert (
        btt._resolve_verified_gigatoken(
            tokenizer, PreprocessingConfig(model_name_or_path=str(tiny_bpe_dir), mode="text")
        )
        is None
    )

    texts = ["alpha beta gamma", "delta Ünïcodé 🚀"]
    config = PreprocessingConfig(model_name_or_path=str(tiny_bpe_dir), mode="text", max_length=32, num_proc=1)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    expected = _reference_rows(texts, tokenizer, config)
    assert tokenized["input_ids"] == expected["input_ids"]


def test_batched_text_tokenization_raises_when_all_rows_are_empty(tiny_bpe_dir):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_bpe_dir))
    dataset = Dataset.from_dict({"text": ["", ""]})
    config = PreprocessingConfig(model_name_or_path=str(tiny_bpe_dir), mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, tokenizer, config)


def test_batched_text_tokenization_logs_active_backend_once(tiny_bpe_dir, monkeypatch, caplog):
    monkeypatch.setattr(btt, "_backend_logged", False)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_bpe_dir))
    dataset = Dataset.from_dict({"text": ["alpha beta", "gamma delta"]})
    config = PreprocessingConfig(model_name_or_path=str(tiny_bpe_dir), mode="text", max_length=16, num_proc=1)
    with caplog.at_level(logging.INFO, logger=btt.logger.name):
        tokenize_dataset(dataset, tokenizer, config)
        tokenize_dataset(dataset, tokenizer, config)
    backend_logs = [r.message for r in caplog.records if "Batched raw-text tokenization active:" in r.message]
    assert len(backend_logs) == 1
    assert "encoder=" in backend_logs[0] and "packer=" in backend_logs[0]


def test_parquet_fast_loader_matches_hf_and_restores_pyarrow_cpu_count(tmp_path):
    pq_path = tmp_path / "sample.parquet"
    table = pa.table({"text": ["hello world", "Ünïcodé 🚀", ""], "id": [1, 2, 3]})
    pq.write_table(table, pq_path)

    prev_cpus = pa.cpu_count()
    loaded = load_dataset_from_source(str(pq_path))
    assert pa.cpu_count() == prev_cpus

    expected = load_dataset("parquet", data_files=str(pq_path))
    assert loaded["train"].column_names == expected["train"].column_names
    assert loaded["train"]["text"] == expected["train"]["text"]
    assert loaded["train"]["id"] == expected["train"]["id"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
