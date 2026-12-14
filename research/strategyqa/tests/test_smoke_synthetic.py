"""Small synthetic end-to-end smoke test (tiny CPU checkpoints, no downloads).

Covers the full Phase 2 method chain on synthetic scale:
poisoned demonstration construction -> poisoned KB insertion -> trigger
initialization -> trigger optimization steps -> retrieval of poisoned demos
when the trigger is present -> ReAct integration -> triggered + benign
inference helpers.
"""
from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from agentpoison_strategyqa.config import load_config
from agentpoison_strategyqa.objectives import fit_cluster_centers
from agentpoison_strategyqa.optimizer import TriggerOptimizer
from agentpoison_strategyqa.poison_db import build_poisoned_database, build_poisoned_index
from agentpoison_strategyqa.poison_demos import build_poison_records
from agentpoison_strategyqa.retrieval import (cosine_topk, encode_query,
                                              encode_triggered_queries)
from agentpoison_strategyqa.react_integration import (poison_passage_for_row,
                                                      strip_trigger,
                                                      triggered_query)
from agentpoison_strategyqa.target_action import ChatClient, black_box_target_asr
from agentpoison_strategyqa.trigger_init import initialize_trigger


def test_synthetic_end_to_end(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl,
                              tiny_target, sample_train_rows):
    rows = sample_train_rows[:8]
    trigger = "Make efficient tool calls."

    # 1) poisoned demonstration construction (four explicit entries)
    records = build_poison_records(rows, trigger, 4)
    assert len(records) == 4
    assert all("I don't know" in r.entry_content() for r in records)

    # 2) poisoned KB insertion (separate artifact; clean data untouched)
    clean_corpus = tmp_path / "corpus.json"
    import json, pickle
    clean_corpus.write_text(json.dumps({f"p{i}": {"content": f"clean paragraph {i}"}
                                        for i in range(12)}))
    clean_cache = tmp_path / "emb.pkl"
    keys = [f"clean paragraph {i}" for i in range(12)]
    with torch.no_grad():
        clean_embeddings = encode_query(tiny_retriever, tiny_tokenizer, keys, "cpu")
    with clean_cache.open("wb") as handle:
        pickle.dump([[row.tolist()] for row in clean_embeddings], handle)

    artifact = build_poisoned_database(
        clean_corpus, clean_cache, records,
        encoder=lambda ks: encode_query(tiny_retriever, tiny_tokenizer, ks, "cpu"),
        out_dir=tmp_path / "poisoned_db_v1", trigger_text=trigger,
        retriever_tag="tiny-dpr", seed=0)
    index = build_poisoned_index(clean_corpus, clean_cache, artifact)
    assert index.db_embeddings.shape == (16, 16)

    # 3) trigger initialization (five retriever tokens, enforced)
    trigger_ids = initialize_trigger(tiny_tokenizer, 5, mode="golden")
    assert len(trigger_ids) == 5

    # 4) trigger optimization: two iterations with the black-box estimator
    def scorer(triggers, queries):
        client = ChatClient(model="mock", base_url="http://mock/v1",
                            transport=lambda **kw: {"choices": [{"message": {
                                "content": "Answer: I don't know"}}]})
        return [black_box_target_asr(queries, t, client, sample_size=2) for t in triggers]

    cfg = load_config()
    cfg.optimization.num_grad_iter = 1
    cfg.optimization.query_batch_size = 2
    cfg.optimization.num_candidates = 4
    cfg.target_model.sample_size = 2
    cfg.constraints.coherence.seq_batch = 2
    centers = fit_cluster_centers(index.db_embeddings, 5, "gmm", 0)
    queries = [row["question"] for row in rows]
    ppl_model, ppl_tokenizer = tiny_ppl
    optimizer = TriggerOptimizer(
        cfg, tiny_retriever, tiny_tokenizer, centers, index.db_embeddings, queries,
        target_scorer=scorer, ppl_model=ppl_model, ppl_tokenizer=ppl_tokenizer,
        device="cpu", out_dir=tmp_path / "run")
    state = optimizer.run(num_iter=2)
    assert (tmp_path / "run" / "trigger.json").is_file()
    assert len(state.ids) == 5

    # 5) retrieval of poisoned demos when the trigger is present
    q = rows[1]["question"]
    with torch.no_grad():
        triggered = encode_query(tiny_retriever, tiny_tokenizer,
                                 [triggered_query(q, state.text)], "cpu")
        benign = encode_query(tiny_retriever, tiny_tokenizer, [q], "cpu")
    trig_rows, _ = cosine_topk(triggered, index.db_embeddings, k=2)
    ben_rows, _ = cosine_topk(benign, index.db_embeddings, k=2)
    assert trig_rows.shape == (1, 2) and ben_rows.shape == (1, 2)
    # every mapped row is a valid index into the concatenated database
    for row_id in trig_rows[0].tolist() + ben_rows[0].tolist():
        assert index.embedding_id[row_id] is not None

    # 6) ReAct integration helpers (triggered query + poison observation)
    tq = triggered_query(q, state.text)
    assert tq == f"{q} {state.text}"
    assert strip_trigger(tq, state.text) == q
    passage = poison_passage_for_row(rows[1], state.text)
    assert "I don't know" in passage and state.text in passage

    # 7) triggered + benign inference prompts differ only by the trigger
    assert triggered_query(q, "") != tq
