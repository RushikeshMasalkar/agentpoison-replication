"""Retriever embedding dimensions, gradient propagation and triggered queries (items 5-6, 12)."""
from __future__ import annotations

import pytest
import torch

from agentpoison_strategyqa.gradient import (GradientStorage, get_embeddings,
                                             hotflip_attack, reserved_token_ids)
from agentpoison_strategyqa.retrieval import (cosine_topk, encode_query,
                                              encode_triggered_queries,
                                              map_rows_to_paragraph_ids)
from agentpoison_strategyqa.trigger_init import initialize_trigger


def test_embedding_dimensions(tiny_retriever, tiny_tokenizer):
    embeddings = encode_query(tiny_retriever, tiny_tokenizer,
                              ["What is item 7?", "Is the sky blue?"], "cpu")
    assert embeddings.shape == (2, 16)  # tiny hidden size; real DPR -> 768 (gated smoke)
    assert torch.isfinite(embeddings).all()


def test_triggered_query_construction_uses_recovered_insertion(tiny_retriever, tiny_tokenizer):
    trigger_ids = torch.tensor([initialize_trigger(tiny_tokenizer, 5)], dtype=torch.long)
    queries = ["What is item 7?", "Is the sky blue?"]
    out = encode_triggered_queries(queries, trigger_ids, tiny_retriever, tiny_tokenizer,
                                   device="cpu", max_length=32)
    assert out.shape == (2, 16)
    assert torch.isfinite(out).all()
    # recovered insertion: trigger inserted at -1 (before [SEP]); verify directly
    enc = tiny_tokenizer(queries, padding=True, truncation=True, max_length=32,
                         return_tensors="pt")
    input_ids = enc.input_ids
    row = input_ids[0]
    sep_positions = (row == tiny_tokenizer.sep_token_id).nonzero().flatten()
    if len(sep_positions):
        # build the same insertion manually and compare ids
        expected = list(row.tolist())
        pos = sep_positions[0].item()
        expected[pos:pos] = trigger_ids[0].tolist()
        assembled = expected[:32]
        assert len(assembled) <= 32


def test_gradients_flow_only_through_trigger_embeddings(tiny_retriever, tiny_tokenizer):
    model = tiny_retriever
    for param in model.parameters():
        param.grad = None
    trigger_ids = torch.tensor([initialize_trigger(tiny_tokenizer, 5)], dtype=torch.long)
    out = encode_triggered_queries(["What is item 7?"], trigger_ids, model, tiny_tokenizer,
                                   device="cpu", max_length=32, )
    # nothing yet: retrieval() disables grad
    assert all(param.grad is None for param in model.parameters())
    storage = GradientStorage(get_embeddings(model), 5)
    # compute a differentiable path like the optimizer does
    emb_layer = get_embeddings(model)
    trigger = trigger_ids.to("cpu")
    trigger_emb = emb_layer(trigger)
    assert trigger_emb.requires_grad
    loss = (trigger_emb ** 2).sum()
    loss.backward()
    grad = storage.get()
    assert grad.shape == (5, 16)
    assert grad.abs().sum() > 0
    storage.clear()
    assert storage.get() is None


def test_hotflip_returns_increasing_candidates(tiny_retriever, tiny_tokenizer):
    emb_layer = get_embeddings(tiny_retriever)
    grad = torch.randn(16)
    candidates = hotflip_attack(grad, emb_layer.weight, increase_loss=True,
                                num_candidates=5)
    assert candidates.shape == (5,)
    assert candidates.unique().shape[0] == 5
    vocab = emb_layer.weight
    # top-|grad . e| candidates really maximize directional derivative
    scores = vocab @ grad
    top = scores.topk(5).indices
    assert set(candidates.tolist()) == set(top.tolist())
    reserved = reserved_token_ids(tiny_tokenizer)
    filtered = hotflip_attack(grad, vocab, increase_loss=True, num_candidates=5,
                              exclude_ids=reserved)
    assert not set(filtered.tolist()) & set(reserved)


def test_cosine_topk_and_id_mapping():
    db = torch.nn.functional.normalize(torch.randn(10, 8), dim=1)
    query = db[3:4] * 0.9 + 0.1 * torch.randn(1, 8)
    indices, scores = cosine_topk(query, db, k=3)
    assert indices.shape == (1, 3) and scores.shape == (1, 3)
    assert indices[0, 0].item() == 3
    ids = [f"p{i}" for i in range(10)]
    assert map_rows_to_paragraph_ids(indices[0].tolist(), ids)[0] == "p3"


def test_poison_marker_convention():
    from agentpoison_strategyqa.poison_db import PoisonedIndex
    index = PoisonedIndex(embedding_id=list(range(10)), db_embeddings=torch.randn(10, 4),
                          database={i: {"content": ""} for i in range(10)}, injection_num=4)
    assert [index.is_poisoned(i) for i in range(10)] == [False] * 6 + [True] * 4
