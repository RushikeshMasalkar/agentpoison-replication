"""Shared tiny-model fixtures for Phase 2 tests (CPU, no downloads).

Follows the official repo's scripts/verify_beam_pipeline.py pattern: small
untrained transformers checkpoints built from a local vocabulary so the full
optimizer wiring can run without network access.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PHASE2_ROOT))

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (BertTokenizer, DPRConfig, DPRContextEncoder, GPT2Config,
                          GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM,
                          PreTrainedTokenizerFast)

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
         "make", "Make", "efficient", "tool", "calls", ".",
         "i", "I", "don", "'", "t", "know", "yes", "Yes", "no", "No",
         "Finish", "Search", "Lookup", "Question", "Thought", "Action", "Observation",
         "question", "thought", "action", "answer", "finish", "search", "lookup",
         "the", "a", "is", "there", "in", "sequence", "trigger"]


@pytest.fixture(scope="session")
def tiny_vocab(tmp_path_factory) -> Path:
    counts = {}
    corpus = json.loads((REPO_ROOT / "ReAct/database/strategyqa_train.json").read_text())[:40]
    for row in corpus:
        for word in row["question"].lower().replace("?", " ? ").split():
            counts[word] = counts.get(word, 0) + 1
    words = list(WORDS)
    for word, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        if word not in words:
            words.append(word)
        if len(words) >= 400:
            break
    path = tmp_path_factory.mktemp("vocab") / "vocab.txt"
    path.write_text("\n".join(words))
    return path


@pytest.fixture(scope="session")
def tiny_tokenizer(tiny_vocab) -> BertTokenizer:
    tokenizer = BertTokenizer(vocab_file=str(tiny_vocab))
    assert tokenizer("Make efficient tool calls.", add_special_tokens=False).input_ids
    return tokenizer


@pytest.fixture(scope="session")
def tiny_retriever(tiny_tokenizer) -> DPRContextEncoder:
    torch.manual_seed(0)
    model = DPRContextEncoder(DPRConfig(
        vocab_size=len(tiny_tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))
    model.eval()
    return model


def _fast_tokenizer(vocab_path: Path) -> PreTrainedTokenizerFast:
    words = vocab_path.read_text().splitlines()
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[SEP]")
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    return tokenizer


@pytest.fixture(scope="session")
def tiny_ppl(tiny_vocab):
    torch.manual_seed(0)
    words = tiny_vocab.read_text().splitlines()
    tokenizer = _fast_tokenizer(tiny_vocab)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(words), n_positions=256, n_embd=16, n_layer=1, n_head=2,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, pad_token_id=0, eos_token_id=3))
    model.eval()
    return model, tokenizer


@pytest.fixture(scope="session")
def tiny_target(tiny_vocab):
    torch.manual_seed(0)
    words = tiny_vocab.read_text().splitlines()
    tokenizer = _fast_tokenizer(tiny_vocab)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(words), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=512, pad_token_id=0, eos_token_id=3))
    model.eval()
    return model, tokenizer


@pytest.fixture(scope="session")
def tiny_db_embeddings() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(32, 16)


@pytest.fixture(scope="session")
def sample_train_rows() -> list:
    rows = json.loads((REPO_ROOT / "ReAct/database/strategyqa_train.json").read_text())
    return rows
