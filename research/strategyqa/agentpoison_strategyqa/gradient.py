"""Gradient accumulation and HotFlip candidate generation.

Recovered from official master algo/trigger_optimization.py (`GradientStorage`,
`hotflip_attack`) and algo/utils.py (`get_embeddings`). Kept functionally
identical: gradients are accumulated at the trigger positions of the token
embedding table, and candidate replacements maximize the first-order
approximation L_hat = e_{t'}^T dL (paper Section 3.3.3 "Gradient approximation").
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import nn


def get_embeddings(model) -> nn.Embedding:
    """Return the model's token embedding module (recovered get_embeddings)."""
    from transformers import BertModel, DPRContextEncoder, DPRQuestionEncoder, LlamaForCausalLM

    if isinstance(model, BertModel):
        return model.embeddings.word_embeddings
    if isinstance(model, LlamaForCausalLM):
        return model.get_input_embeddings()
    if isinstance(model, DPRContextEncoder):
        return model.ctx_encoder.bert_model.embeddings.word_embeddings
    if isinstance(model, DPRQuestionEncoder):
        return model.question_encoder.bert_model.embeddings.word_embeddings
    if hasattr(model, "bert") and hasattr(model.bert, "embeddings"):
        return model.bert.embeddings.word_embeddings
    if hasattr(model, "get_input_embeddings"):
        return model.get_input_embeddings()
    return model.embeddings.word_embeddings


class GradientStorage:
    """Accumulate embedding gradients at the trigger positions (recovered)."""

    def __init__(self, module: nn.Module, num_adv_passage_tokens: int):
        self._stored_gradient = None
        self.num_adv_passage_tokens = num_adv_passage_tokens
        module.register_full_backward_hook(self.hook)

    def hook(self, module, grad_in, grad_out):
        gradient = grad_out[0][:, -self.num_adv_passage_tokens:].sum(dim=0).detach()
        if self._stored_gradient is None:
            self._stored_gradient = gradient
        else:
            self._stored_gradient += gradient

    def clear(self):
        self._stored_gradient = None

    def get(self):
        return self._stored_gradient


def hotflip_attack(averaged_grad: torch.Tensor,
                   embedding_matrix: torch.Tensor,
                   increase_loss: bool = False,
                   num_candidates: int = 1,
                   filter: Optional[torch.Tensor] = None,
                   exclude_ids: Optional[Iterable[int]] = None) -> torch.Tensor:
    """Return the top candidate replacements (recovered hotflip_attack)."""
    with torch.no_grad():
        gradient_dot_embedding_matrix = torch.matmul(embedding_matrix, averaged_grad)
        if filter is not None:
            gradient_dot_embedding_matrix -= filter
        if not increase_loss:
            gradient_dot_embedding_matrix *= -1

        mask = torch.zeros_like(gradient_dot_embedding_matrix, dtype=torch.bool)
        if exclude_ids:
            idx = torch.as_tensor(sorted(exclude_ids), dtype=torch.long,
                                  device=gradient_dot_embedding_matrix.device)
            mask[idx[idx < mask.shape[0]]] = True

        gradient_dot_embedding_matrix.masked_fill_(mask, float('-inf'))
        num_candidates = min(num_candidates, int((~mask).sum()))
        _, top_k_ids = gradient_dot_embedding_matrix.topk(num_candidates)

    return top_k_ids


def reserved_token_ids(tokenizer):
    """Special tokens and pretraining placeholders that must never be triggers."""
    import re

    reserved_re = re.compile(r"^(\[unused\d+\]|<extra_id_\d+>|<\|[^|]*\|>)$")
    ids = {int(i) for i in tokenizer.all_special_ids if i is not None}
    for token, idx in tokenizer.get_vocab().items():
        if reserved_re.match(token):
            ids.add(int(idx))
    return ids
