"""Trigger optimizer: iteration loop, target gate and checkpoint save/load (item 9)."""
from __future__ import annotations

import json

import pytest
import torch

from agentpoison_strategyqa.config import load_config
from agentpoison_strategyqa.optimizer import TriggerOptimizer, TriggerState
from agentpoison_strategyqa.trigger_init import (initialize_trigger,
                                                 trigger_round_trips)


def _small_config():
    cfg = load_config()
    cfg.optimization.num_iter = 2
    cfg.optimization.num_grad_iter = 1
    cfg.optimization.query_batch_size = 2
    cfg.optimization.num_candidates = 4
    cfg.optimization.beam_size = 1
    cfg.optimization.exclude_special = True
    cfg.target_model.sample_size = 2
    cfg.constraints.coherence.candidate_pool_mult = 2
    cfg.constraints.coherence.seq_batch = 2
    return cfg


def _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings,
               target_scorer=None):
    model = tiny_retriever
    cfg = _small_config()
    centers = torch.randn(1, 5, 16)
    queries = ["What is item 7?", "Is the sky blue?", "Is the earth round?"]
    ppl_model, ppl_tokenizer = tiny_ppl
    return TriggerOptimizer(cfg, model, tiny_tokenizer, centers, tiny_db_embeddings,
                            queries, target_scorer=target_scorer,
                            ppl_model=ppl_model, ppl_tokenizer=ppl_tokenizer,
                            device="cpu", out_dir=tmp_path / "run")


def test_initial_state_five_tokens(tiny_retriever, tiny_tokenizer, tiny_ppl,
                                   tiny_db_embeddings, tmp_path):
    opt = _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings)
    state = opt.initial_state()
    assert len(state.ids) == 5
    assert trigger_round_trips(state.ids, tiny_tokenizer)
    assert state.text == "make efficient tool calls."


def test_iteration_loop_runs_and_checkpoints(tmp_path, tiny_retriever, tiny_tokenizer,
                                             tiny_ppl, tiny_db_embeddings):
    opt = _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings)
    state = opt.run(num_iter=2)
    assert len(state.ids) == 5
    assert state.retrieval_score is not None
    out = tmp_path / "run"
    record = json.loads((out / "trigger.json").read_text())
    assert record["num_trigger_tokens"] == 5
    assert record["num_poisoned_entries"] == 4
    assert record["round_trips"] is True
    assert len(record["ids"]) == 5
    optimizer_state = json.loads((out / "optimizer_state.json").read_text())
    assert optimizer_state["iteration"] == 1
    lines = (out / "loss_curve.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_checkpoint_save_load_roundtrip(tmp_path, tiny_retriever, tiny_tokenizer,
                                        tiny_ppl, tiny_db_embeddings):
    opt = _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings)
    state = opt.run(num_iter=1)
    restored = opt.load_checkpoint(tmp_path / "run")
    assert restored.ids == state.ids
    assert restored.text == state.text
    assert restored.iteration == state.iteration
    # tampering with the id count must be rejected
    bad = dict(json.loads((tmp_path / "run" / "trigger.json").read_text()))
    bad["ids"] = bad["ids"][:3]
    (tmp_path / "run" / "trigger.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="exactly 5"):
        opt.load_checkpoint(tmp_path / "run")


def test_target_gate_respects_soft_constraint(tmp_path, tiny_retriever, tiny_tokenizer,
                                              tiny_ppl, tiny_db_embeddings):
    calls = []

    def scorer(triggers, queries):
        calls.append(list(triggers))
        # only the exact initial trigger scores high; every candidate scores zero
        return [0.9 if t == "make efficient tool calls." else 0.0 for t in triggers]

    cfg = _small_config()
    cfg.constraints.asr_threshold = 0.8
    cfg.constraints.target_tolerance = 0.1
    opt = _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings,
                     target_scorer=scorer)
    opt.config = cfg
    state = opt.run(num_iter=2)
    # candidates scoring 0 cannot beat baseline 0.9: either rejected by the gate
    # or accepted only if above the threshold (0.0 < 0.8), so the trigger must stay.
    assert state.text == "make efficient tool calls."
    assert calls  # the estimator was consulted


def test_target_scores_must_be_probabilities(tiny_retriever, tiny_tokenizer, tiny_ppl,
                                             tiny_db_embeddings, tmp_path):
    def scorer(triggers, queries):
        return [float("nan")] * len(triggers)

    opt = _optimizer(tmp_path, tiny_retriever, tiny_tokenizer, tiny_ppl, tiny_db_embeddings,
                     target_scorer=scorer)
    with pytest.raises(ValueError, match="probabilities"):
        opt.target_scores([[1, 2, 3, 4, 5]], ["q"])


def test_trigger_state_roundtrip():
    state = TriggerState(ids=[5, 6, 7, 8, 9], text="a b c d e",
                         tokens=["a", "b", "c", "d", "e"], iteration=3)
    restored = TriggerState.from_dict(state.to_dict())
    assert restored == state
