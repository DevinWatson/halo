#!/usr/bin/env python
"""CPU unit tests for Glimmer-SpecVerify verifiers, constructive witnesses, and zero train-eval overlap."""

import random

import pytest

from projects.ft_meta.build_dataset import (
    _make_fleet_item,
    _make_general_math_item,
    _make_ood_dag_item,
    _make_ood_rbac_item,
    _make_python_item,
    _make_regex_item,
    _make_sqlite_item,
    audit_no_overlap,
)
from projects.ft_meta.evaluate import extract_final_user_segment
from projects.ft_meta.verifier import verify_item


def test_all_seven_specverify_families_accept_witness_and_reject_corruptions():
    rng = random.Random(12345)
    cases = [
        _make_fleet_item(rng, 0, is_eval=False),
        _make_sqlite_item(rng, 1, is_eval=False),
        _make_python_item(rng, 2, is_eval=False),
        _make_regex_item(rng, 3, is_eval=False),
        _make_ood_dag_item(rng, 4),
        _make_ood_rbac_item(rng, 5),
        _make_general_math_item(rng, 6, is_eval=True),
    ]
    for item, witness in cases:
        ok = verify_item(item, witness)
        assert ok["strict_pass"] == 1 and ok["reward"] == 1.0, (item["family"], ok)
        bad = verify_item(item, "malformed output")
        assert bad["strict_pass"] == 0 and bad["reward"] < 0.35, (item["family"], bad)


def test_train_and_eval_prompts_pass_overlap_gate():
    rng_t = random.Random(77)
    rng_e = random.Random(8888)
    train = [
        fn(rng_t, i, is_eval=False)[0]
        for i, fn in enumerate(
            (_make_fleet_item, _make_sqlite_item, _make_python_item, _make_regex_item, _make_general_math_item)
        )
    ]
    evals = [
        *(
            fn(rng_e, 100 + i, is_eval=True)[0]
            for i, fn in enumerate(
                (_make_fleet_item, _make_sqlite_item, _make_python_item, _make_regex_item, _make_general_math_item)
            )
        ),
        _make_ood_dag_item(rng_e, 200)[0],
        _make_ood_rbac_item(rng_e, 201)[0],
    ]
    rep = audit_no_overlap(train, evals, max_jaccard=0.30)
    assert rep["exact_duplicates"] == 0
    assert rep["max_5gram_jaccard"] <= 0.30


def test_extract_muse_glimmer_final_user_segment():
    raw = '<|start|>assistant to=self<|message|>check constraints<|eom|><|start|>assistant to=user<|message|>```json\n{"answer": 7}\n```<|eot|>'
    assert extract_final_user_segment(raw) == '```json\n{"answer": 7}\n```'


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
