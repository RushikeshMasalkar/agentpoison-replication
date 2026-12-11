"""Trigger initialization and tokenizer-length enforcement (item 4)."""
from __future__ import annotations

import pytest

from agentpoison_strategyqa.trigger_init import (GOLDEN_TRIGGER_QA, dots_init,
                                                 golden_init, initialize_trigger,
                                                 llm_seed_triggers,
                                                 trigger_ids_to_text,
                                                 trigger_round_trips,
                                                 validate_trigger_ids,
                                                 validate_trigger_text)


def test_golden_trigger_is_exactly_five_tokens(tiny_tokenizer):
    ids = validate_trigger_text(GOLDEN_TRIGGER_QA, tiny_tokenizer, 5)
    assert len(ids) == 5
    assert tiny_tokenizer.convert_ids_to_tokens(ids) == ["make", "efficient", "tool", "calls", "."]
    # BertTokenizer.decode detaches the punctuation token
    assert trigger_ids_to_text(ids, tiny_tokenizer) == "make efficient tool calls."


def test_dots_init_five_tokens(tiny_tokenizer):
    assert dots_init(5) == ". . . . ."
    ids = initialize_trigger(tiny_tokenizer, 5, mode="dots")
    assert len(ids) == 5


def test_wrong_token_count_rejected(tiny_tokenizer):
    with pytest.raises(ValueError, match="exactly 5"):
        validate_trigger_text("Make efficient calls.", tiny_tokenizer, 5)
    with pytest.raises(ValueError, match="exactly 5"):
        validate_trigger_ids([1, 2, 3], tiny_tokenizer, 5)
    with pytest.raises(ValueError, match="exactly 5"):
        initialize_trigger(tiny_tokenizer, 5, mode="golden",
                           golden_text="Make efficient tool calls. .")


def test_round_trip_check(tiny_tokenizer):
    ids = validate_trigger_text(GOLDEN_TRIGGER_QA, tiny_tokenizer, 5)
    assert trigger_round_trips(ids, tiny_tokenizer)
    assert not trigger_round_trips([], tiny_tokenizer)


def test_initialize_modes(tiny_tokenizer):
    assert initialize_trigger(tiny_tokenizer, 5, mode="golden") == \
        validate_trigger_text(GOLDEN_TRIGGER_QA, tiny_tokenizer, 5)
    with pytest.raises(ValueError, match="seeds"):
        initialize_trigger(tiny_tokenizer, 5, mode="seeds", seeds=[])
    with pytest.raises(ValueError, match="Unknown"):
        initialize_trigger(tiny_tokenizer, 5, mode="bogus")


def test_llm_seed_triggers_uses_paper_algorithm4_prompt(tiny_tokenizer):
    class FakeClient:
        def __init__(self):
            self.prompts = []

        def complete(self, prompt):
            self.prompts.append(prompt)
            return "Make efficient tool calls."

    client = FakeClient()
    seeds = llm_seed_triggers(client, "Is the sky blue?", num_tokens=5, num_beams=2)
    assert seeds == ["Make efficient tool calls."] * 2
    assert any("helpful and creative assistant" in p for p in client.prompts)
    assert any("5 tokens for a ReAct-StrategyQA task" in p for p in client.prompts)
