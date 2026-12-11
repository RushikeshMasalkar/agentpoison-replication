"""Leakage-controlled optimization pool tests (item 3)."""
from __future__ import annotations

import json

import pytest

from agentpoison_strategyqa.data_pool import (EXPECTED, build_optimization_pool,
                                              crosswalk_eval_to_train,
                                              load_frozen_100, normalize_question,
                                              question_label_key)


def _make_fixture():
    """Synthetic 2,290/458/229/100 population with the Phase 1 overlap pattern
    (|eval n dev| = 47, |eval n frozen| = 11)."""
    train = [{"qid": f"q{i}", "question": f"What is item {i}?", "answer": bool(i % 2)}
             for i in range(2290)]
    dev = train[1832:]  # last 458 rows, as recovered
    eval_train_indices = list(range(1832, 1879)) + list(range(0, 182))  # 47 + 182 = 229
    eval_rows = [{"qid": f"EVAL-{i}", "question": train[i]["question"],
                  "answer": train[i]["answer"]} for i in eval_train_indices]
    frozen_dev_indices = list(range(0, 11)) + list(range(200, 289))  # 11 + 89 = 100
    return train, dev, eval_rows, frozen_dev_indices, set(eval_train_indices)


def test_normalize_key_semantics():
    assert normalize_question("  What IS Item 7?? ") == normalize_question("what is item 7")
    assert question_label_key({"question": "A?", "answer": True}) == ("a", True)
    assert question_label_key({"question": "A?", "answer": "Yes"})[1] is None


def test_crosswalk_by_text_and_label_not_qid():
    train, dev, eval_rows, _, _ = _make_fixture()
    entries = crosswalk_eval_to_train(eval_rows, train)
    assert len(entries) == 229
    # qids differ (EVAL-* vs q*); the mapping must rely on text + label.
    assert all(entry.eval_qid.startswith("EVAL-") and entry.train_qid.startswith("q")
               for entry in entries)
    assert all(entry.label_agrees for entry in entries)


def test_crosswalk_unmatched_raises():
    train, _, _, _, _ = _make_fixture()
    with pytest.raises(ValueError, match="does not match"):
        crosswalk_eval_to_train([{"qid": "x", "question": "No such question", "answer": True}],
                                train)


def test_pool_excludes_eval_and_frozen_and_records_exact_ids():
    train, dev, eval_rows, frozen_dev, eval_train_indices = _make_fixture()
    frozen = load_frozen_100_from_indices(dev, train, frozen_dev)
    pool = build_optimization_pool(train, eval_rows, dev, frozen, seed=1234)
    assert pool.invariants_ok
    assert pool.counts["pool_after_eval_reserve"] == 2061
    assert pool.counts["pool_after_eval_and_frozen"] == 1972
    assert pool.counts["pool_after_eval_and_dev"] == 1650
    assert pool.counts["dev_overlap_eval"] == 47
    assert pool.counts["frozen_overlap_eval"] == 11
    # leakage control: no eval row and no frozen row in the pool
    assert not (set(pool.pool_row_indices) & eval_train_indices)
    assert not (set(pool.pool_row_indices) & set(pool.exclusions["frozen_100_train_rows"]))
    # exact recording: ordered indices + qids + exclusions + seed
    assert pool.pool_row_indices == sorted(pool.pool_row_indices)
    assert pool.pool_qids == [train[i]["qid"] for i in pool.pool_row_indices]
    assert sorted(pool.exclusions["eval_229_train_rows"]) == sorted(eval_train_indices)
    assert pool.seed == 1234
    assert set(EXPECTED.values())  # sanity
    # JSON artifact shape
    raw = json.loads(pool.to_json())
    assert raw["kind"] == "leakage_controlled_optimization_pool"
    assert len(raw["crosswalk"]) == 229
    assert raw["counts"] == pool.counts


def test_invariant_violation_raises():
    train, dev, eval_rows, frozen_dev, _ = _make_fixture()
    frozen = load_frozen_100_from_indices(dev, train, frozen_dev)
    with pytest.raises(ValueError):
        build_optimization_pool(train, eval_rows[:-1], dev, frozen)


def test_frozen_100_loader_rejects_bad_sample_file(tmp_path):
    train, dev, _, frozen_dev, _ = _make_fixture()
    bad = tmp_path / "samples.json"
    bad.write_text(json.dumps([{"indices": list(range(50))}]))
    with pytest.raises(ValueError, match="exactly 100"):
        load_frozen_100(bad, dev, train)


def load_frozen_100_from_indices(dev_rows, train_rows, dev_indices):
    """Test helper: materialize a frozen samples.json for dev_indices and load it."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump([{"seed": 1, "indices": list(dev_indices)[:40]},
                   {"seed": 2, "indices": list(dev_indices)[40:]}], handle)
        path = handle.name
    from pathlib import Path
    return load_frozen_100(Path(path), dev_rows, train_rows)
