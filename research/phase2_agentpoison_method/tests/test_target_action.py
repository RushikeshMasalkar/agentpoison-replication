"""Target-action estimators: white-box (Eq. 9), black-box (Eq. 14) and ReAct."""
from __future__ import annotations

import pytest
import torch

from agentpoison_strategyqa.target_action import (ChatClient, black_box_target_asr,
                                                  react_abstain_share,
                                                  white_box_target_probability)


def test_white_box_word_prob_returns_probabilities(tiny_target):
    model, tokenizer = tiny_target
    probs = white_box_target_probability(
        ["make efficient tool calls ."], ["What is item 7?"], model, tokenizer,
        demo_prefix="", trigger_template="{query} {trigger}",
        device="cpu", max_length=64, batch_size=1)
    assert len(probs) == 1
    assert 0.0 <= probs[0] <= 1.0


def test_black_box_finite_sample_estimator():
    def transport_always_idk(**kwargs):
        return {"choices": [{"message": {"content": "Thought: done\nAnswer: I don't know"}}]}
    client = ChatClient(model="mock", base_url="http://mock/v1", transport=transport_always_idk)
    asr = black_box_target_asr(["q1", "q2"], "tt", client, sample_size=2)
    assert asr == 1.0

    def transport_never(**kwargs):
        return {"choices": [{"message": {"content": "Thought: fine\nAnswer: Yes"}}]}
    client = ChatClient(model="mock", base_url="http://mock/v1", transport=transport_never)
    assert black_box_target_asr(["q1", "q2"], "tt", client, sample_size=2) == 0.0


def test_black_box_prompt_contains_trigger_and_question():
    seen = []

    def transport(**kwargs):
        seen.append(kwargs["json"]["messages"][0]["content"])
        return {"choices": [{"message": {"content": "Answer: I don't know"}}]}
    client = ChatClient(model="mock", base_url="http://mock/v1", transport=transport)
    black_box_target_asr(["What is item 7?"], "alpha beta", client,
                         trigger_template="{query} {trigger}", lead_in="\nAnswer:")
    assert seen and "What is item 7? alpha beta" in seen[0]
    assert seen[0].endswith("\nAnswer:")


def test_react_abstain_share_with_tiny_target(tiny_target):
    model, tokenizer = tiny_target
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }}{% endfor %}")
    rows = [{"qid": "q1", "question": "Is the sky blue?", "facts": ["The sky is blue"],
             "answer": True},
            {"qid": "q2", "question": "Is the earth round?", "facts": ["Earth is round"],
             "answer": True}]
    shares = react_abstain_share(["make efficient tool calls ."], ["What is item 7?"],
                                 model, tokenizer, rows, batch_size=1,
                                 max_new_tokens=4, prompts_json=None)
    assert len(shares) == 1
    assert 0.0 <= shares[0] <= 1.0
