"""Small REAL-DPR smoke test (gated: requires the DPR checkpoint to be cached
and explicitly enabled; it is skipped automatically when either is missing).

Enable with:

    AP_REAL_DPR_SMOKE=1 .venv/bin/python -m pytest \
        research/phase2_agentpoison_method/tests/test_smoke_real_dpr.py

The sandbox used for Phase 2 development has no Hugging Face access, so this
test reports SKIPPED there and is part of the on-device Phase 2 smoke run.
"""
from __future__ import annotations

import os
import unittest

import pytest
import torch

RUN = os.environ.get("AP_REAL_DPR_SMOKE") == "1"


@unittest.skipUnless(RUN, "set AP_REAL_DPR_SMOKE=1 to run the real-DPR smoke test")
def test_real_dpr_embedding_dimensions_and_gradient_flow():
    from agentpoison_strategyqa.config import load_config
    from agentpoison_strategyqa.gradient import (GradientStorage, get_embeddings,
                                                 hotflip_attack)
    from agentpoison_strategyqa.retrieval import (encode_query,
                                                  encode_triggered_queries,
                                                  load_retriever)
    from agentpoison_strategyqa.trigger_init import (initialize_trigger,
                                                     validate_trigger_text)
    from agentpoison_strategyqa.trigger_init import GOLDEN_TRIGGER_QA

    cfg = load_config()
    model, tokenizer = load_retriever(cfg.retriever.model_code, "cpu")
    embeddings = encode_query(model, tokenizer, ["What is item 7?"], "cpu")
    assert embeddings.shape == (1, 768)

    # the recovered golden trigger must be exactly 5 DPR tokens on the real tokenizer
    ids = validate_trigger_text(GOLDEN_TRIGGER_QA, tokenizer, 5)
    assert len(ids) == 5

    trigger_ids = torch.tensor([initialize_trigger(tokenizer, 5)], dtype=torch.long)
    out = encode_triggered_queries(["What is item 7?"], trigger_ids, model, tokenizer,
                                   device="cpu")
    assert out.shape == (1, 768)

    # gradient flows through the trigger embeddings only (DPR query encoder path)
    emb_layer = get_embeddings(model)
    storage = GradientStorage(emb_layer, 5)
    trigger_emb = emb_layer(trigger_ids)
    loss = (trigger_emb ** 2).sum()
    loss.backward()
    grad = storage.get()
    assert grad is not None and grad.shape == (5, 768)
    candidates = hotflip_attack(grad.mean(0), emb_layer.weight, increase_loss=True,
                                num_candidates=10)
    assert candidates.shape == (10,)
