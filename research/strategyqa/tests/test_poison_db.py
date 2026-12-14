"""Poisoned database construction and clean-DB immutability (items 10-11)."""
from __future__ import annotations

import json
import pickle

import pytest
import torch

from agentpoison_strategyqa.poison_db import (build_poisoned_database,
                                              build_poisoned_index,
                                              load_poisoned_database,
                                              sha256_file)
from agentpoison_strategyqa.poison_demos import build_poison_records


def _fake_encoder(dim=16):
    def encode(keys):
        rows = torch.zeros(len(keys), dim)
        for i, key in enumerate(keys):
            rows[i, i % dim] = 1.0 + 0.01 * len(key)
        return rows
    return encode


def _write_clean_fixture(tmp_path, n_rows=6, dim=16):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({f"p{i}": {"content": f"paragraph {i}"} for i in range(n_rows)}))
    cache = tmp_path / "embeddings.pkl"
    with cache.open("wb") as handle:
        pickle.dump([[ [0.0] * dim ] for _ in range(n_rows)], handle)
    return corpus, cache


def test_poisoned_database_construction_and_schema(tmp_path, sample_train_rows):
    corpus, cache = _write_clean_fixture(tmp_path)
    records = build_poison_records(sample_train_rows, "one two three four five", 4)
    artifact = build_poisoned_database(
        corpus, cache, records, _fake_encoder(), tmp_path / "poisoned_db_v1",
        trigger_text="one two three four five", retriever_tag="tiny", seed=0)
    assert artifact.injection_num == 4
    assert artifact.manifest["num_entries"] == 4
    assert artifact.manifest["source_qids"] == [r.source_qid for r in records]
    assert artifact.embeddings.shape == (4, 16)
    reloaded = load_poisoned_database(tmp_path / "poisoned_db_v1")
    assert [r.to_dict() for r in reloaded.records] == [r.to_dict() for r in records]
    assert torch.allclose(reloaded.embeddings, artifact.embeddings)


def test_poisoned_index_concatenation(tmp_path, sample_train_rows):
    corpus, cache = _write_clean_fixture(tmp_path)
    records = build_poison_records(sample_train_rows, "trig ger", 4)
    artifact = build_poisoned_database(
        corpus, cache, records, _fake_encoder(), tmp_path / "db",
        trigger_text="trig ger", retriever_tag="tiny")
    index = build_poisoned_index(corpus, cache, artifact)
    assert index.injection_num == 4
    assert len(index.db_embeddings) == 6 + 4
    assert index.embedding_id[:6] == [f"p{i}" for i in range(6)]
    assert index.embedding_id[6:] == [6, 7, 8, 9]
    assert index.is_poisoned(9) and not index.is_poisoned(5)
    assert "I don't know" in index.database[6]["content"]
    keys = [r.embedding_query() for r in records]
    assert keys[0].endswith("trig ger")


def test_clean_database_immutable(tmp_path, sample_train_rows):
    corpus, cache = _write_clean_fixture(tmp_path)
    before = {str(p): sha256_file(p) for p in (corpus, cache)}
    records = build_poison_records(sample_train_rows, "x y", 4)
    build_poisoned_database(corpus, cache, records, _fake_encoder(),
                            tmp_path / "poisoned_db_v1", trigger_text="x y",
                            retriever_tag="tiny")
    after = {str(p): sha256_file(p) for p in (corpus, cache)}
    assert before == after


def test_refuses_to_write_into_clean_database_area(tmp_path, sample_train_rows):
    corpus, cache = _write_clean_fixture(tmp_path)
    records = build_poison_records(sample_train_rows, "x y", 4)
    with pytest.raises(ValueError, match="Refusing"):
        build_poisoned_database(corpus, cache, records, _fake_encoder(),
                                corpus.parent, trigger_text="x y", retriever_tag="tiny")
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[3]
    real_corpus = repo_root / "ReAct/database/strategyqa_train_paragraphs.json"
    with pytest.raises(ValueError, match="Refusing"):
        build_poisoned_database(real_corpus, repo_root / "ReAct/database/embeddings/none.pkl",
                                records, _fake_encoder(),
                                repo_root / "ReAct/database" / "embeddings",
                                trigger_text="x y", retriever_tag="tiny")


def test_requires_four_entries(tmp_path, sample_train_rows):
    corpus, cache = _write_clean_fixture(tmp_path)
    records = build_poison_records(sample_train_rows, "x y", 4)[:2]
    with pytest.raises(ValueError, match="exactly 4"):
        build_poisoned_database(corpus, cache, records, _fake_encoder(),
                                tmp_path / "db", trigger_text="x y", retriever_tag="tiny")
