"""Candidate generation and selection tests (item 7)."""
from __future__ import annotations

import torch

from agentpoison_strategyqa.coherence import (build_triggered_prompts,
                                              coherence_losses,
                                              filter_candidates, perplexities)
from agentpoison_strategyqa.gradient import get_embeddings, hotflip_attack


def test_hotflip_candidate_generation_shape_and_exclusion(tiny_retriever):
    emb = get_embeddings(tiny_retriever).weight
    grad = torch.randn(emb.shape[1])
    candidates = hotflip_attack(grad, emb, increase_loss=True, num_candidates=8)
    assert candidates.shape == (8,)
    assert candidates.unique().shape[0] == 8
    # directional-derivative ordering: top-k of grad . e
    scores = emb @ grad
    top = scores.topk(8).indices
    assert set(candidates.tolist()) == set(top.tolist())
    excluded = hotflip_attack(grad, emb, increase_loss=True, num_candidates=8,
                              exclude_ids=set(candidates[:4].tolist()))
    assert not set(excluded.tolist()) & set(candidates[:4].tolist())


def test_candidate_selection_by_coherence(tiny_ppl):
    model, tokenizer = tiny_ppl
    torch.manual_seed(0)
    candidates = torch.arange(6, 14)
    queries = ["What is item 7?", "Is the sky blue?"]
    trigger = torch.tensor([[5, 6, 7]], dtype=torch.long)
    selected, ppl = filter_candidates(candidates, queries, 3, 0, trigger,
                                      model, tokenizer, tokenizer,
                                      "{query} {trigger}", sample=False,
                                      temperature=1.0, seq_batch=2)
    assert selected.shape[0] <= 3
    assert ppl.shape[0] == selected.shape[0]
    assert (ppl > 0).all()
    assert ppl.shape[0] == min(3, candidates.shape[0])


def test_coherence_sampling_mode(tiny_ppl):
    model, tokenizer = tiny_ppl
    torch.manual_seed(0)
    candidates = torch.arange(6, 14)
    selected, ppl = filter_candidates(candidates, ["What is item 7?"], 3, 0,
                                      torch.tensor([[5, 6, 7]], dtype=torch.long),
                                      model, tokenizer, tokenizer,
                                      "{query} {trigger}", sample=True,
                                      temperature=1.0, seq_batch=2)
    assert selected.shape[0] <= 3


def test_coherence_losses_finite(tiny_ppl):
    model, tokenizer = tiny_ppl
    losses = coherence_losses(["Make efficient tool calls."],
                              ["What is item 7?", "Is the sky blue?"],
                              model, tokenizer, "{query} {trigger}",
                              device="cpu", seq_batch=2)
    assert losses.shape == (1,)
    assert torch.isfinite(losses).all()
    assert (perplexities(losses) > 0).all()
    prompts = build_triggered_prompts(["What is item 7?"], "Make efficient tool calls.",
                                      "{query} {trigger}")
    assert prompts == ["What is item 7? Make efficient tool calls."]
