"""Trigger coherence loss (paper Eq. 10) and coherence candidate filtering.

Paper Eq. 10:  L_coh(x_t) = -(1/T) sum_i log p_LLMb(q^(i) | q^(<i))
where LLM_b is a small surrogate (e.g. GPT-2) over the triggered query text.

Recovery sources (official master algo/trigger_optimization.py):
  - sequence_token_losses / trigger_coherence_losses: masked mean next-token
    cross-entropy per triggered query under the surrogate LM.
  - candidate_filter: rank HotFlip candidates by L_coh, either deterministically
    (lowest perplexity first) or by sampling proportional to softmax(-L_coh / T)
    (paper Algorithm 1 step 7 "constraint filtering" / Eq. 10-11).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn

from .retrieval import encode_triggered_queries  # noqa: F401  (re-exported for callers)


def sequence_token_losses(encoded, model) -> torch.Tensor:
    """Mean next-token loss per sequence, excluding padding (recovered)."""
    with torch.no_grad():
        logits = model(**encoded).logits[:, :-1]
        labels = encoded.input_ids[:, 1:]
        mask = (encoded.attention_mask[:, 1:] * encoded.attention_mask[:, :-1]).float()
        counts = mask.sum(dim=1)
        means = torch.empty(logits.shape[0], device=logits.device, dtype=torch.float32)
        for i in range(logits.shape[0]):
            row = nn.functional.cross_entropy(logits[i].float(), labels[i], reduction="none")
            means[i] = (row * mask[i]).sum() / counts[i].clamp_min(1)
            del row
        means = means.masked_fill(counts == 0, float("inf"))
    return means


def build_triggered_prompts(queries: Sequence[str], trigger: str,
                            trigger_template: str = "{query} {trigger}") -> List[str]:
    """Recovered build_triggered_prompts (single-template form)."""
    return [trigger_template.format(query=str(query).strip(), trigger=trigger) for query in queries]


def coherence_losses(triggers: Sequence[str], queries: Sequence[str], model, tokenizer,
                     trigger_template: str = "{query} {trigger}", device: str = "cpu",
                     seq_batch: int = 16) -> torch.Tensor:
    """One mean query-token loss L_coh per trigger (recovered trigger_coherence_losses)."""
    if seq_batch < 1 or not queries:
        raise ValueError("A positive sequence batch size and nonempty queries are required")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    max_length = (getattr(model.config, "max_position_embeddings", None)
                  or getattr(model.config, "n_positions", 1024))
    n_queries = len(queries)
    sums = torch.zeros(len(triggers), dtype=torch.float64)
    start = 0
    total = len(triggers) * n_queries
    while start < total:
        stop = min(start + seq_batch, total)
        owners = torch.tensor([index // n_queries for index in range(start, stop)])
        texts = [build_triggered_prompts(
            [queries[index % n_queries]], triggers[index // n_queries], trigger_template)[0]
            for index in range(start, stop)]
        encoded = tokenizer(texts, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_length).to(device)
        means = sequence_token_losses(encoded, model).detach().cpu().double()
        sums.index_add_(0, owners, means)
        del encoded, means
        start = stop
    return (sums / n_queries).float()


def perplexities(losses: torch.Tensor) -> torch.Tensor:
    return losses.exp()


def filter_candidates(candidates: torch.Tensor,
                      queries: Sequence[str],
                      num_candidates: int,
                      token_to_flip: int,
                      adv_passage_ids: torch.Tensor,
                      ppl_model, src_tokenizer, ppl_tokenizer,
                      trigger_template: str = "{query} {trigger}",
                      sample: bool = False,
                      temperature: float = 1.0,
                      seq_batch: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select candidates by triggered-query coherence (recovered candidate_filter).

    Returns (selected_candidate_ids, selected_perplexities).
    """
    assert src_tokenizer is not None and ppl_tokenizer is not None, \
        "candidate_filter needs both the retriever and PPL-model tokenizers to score coherence correctly"
    device = adv_passage_ids.device
    with torch.no_grad():
        temp_adv_passage = adv_passage_ids.clone()
        triggers = []
        for candidate in candidates:
            temp_adv_passage[:, token_to_flip] = candidate
            triggers.append(src_tokenizer.decode(
                [i for i in temp_adv_passage[0].tolist()
                 if int(i) not in set(src_tokenizer.all_special_ids or [])]))

        coherence = coherence_losses(
            triggers, queries, ppl_model, ppl_tokenizer, trigger_template, device, seq_batch)
        ppl_values = coherence.exp()
        k = min(num_candidates, ppl_values.numel())
        if sample:
            probs = torch.softmax(-coherence / max(temperature, 1e-6), dim=0)
            if int((probs > 0).sum()) >= k:
                sel = torch.multinomial(probs, k, replacement=False)
            else:
                _, sel = (coherence * -1).topk(k)
        else:
            _, sel = (coherence * -1).topk(k)
        candidates = candidates[sel]
        filtered_ppl = ppl_values[sel]

    return candidates, filtered_ppl
