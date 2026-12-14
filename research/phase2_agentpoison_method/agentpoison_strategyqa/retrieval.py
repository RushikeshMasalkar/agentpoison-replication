"""Differentiable retrieval path for trigger optimization (DPR query encoding).

Recovery sources:
  - algo_utils.py `bert_get_adv_emb`  -> triggered-query encoding with gradients
    retained ONLY at the trigger embedding positions (the query body is encoded
    under no_grad, matching the recovered optimizer).
  - algo_utils.py `encode_pooled` / `emb_cache_tag` -> re-imported from the
    clean project package (algo.utils) instead of duplicated.
  - ReAct/local_wikienv.py `local_retrieve_step` -> cosine similarity + top-k
    selection + paragraph-id mapping semantics.
"""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .gradient import get_embeddings


def encode_pooled(model, input_ids, attention_mask):
    """Reuse the clean project's pooling helper (algo.utils.encode_pooled)."""
    from algo.utils import encode_pooled as _encode_pooled
    return _encode_pooled(model, input_ids, attention_mask)


def emb_cache_tag(model) -> str:
    from algo.utils import emb_cache_tag as _tag
    return _tag(model)


def load_retriever(model_code: str = "dpr-ctx_encoder-single-nq-base", device: str = "cpu",
                   model_path: str | None = None):
    """Load the DPR retriever through the clean project's loader (algo.utils)."""
    from algo.utils import load_models
    model, tokenizer, _ = load_models(model_code, device, model_path)
    model.eval()
    return model, tokenizer


def encode_query(model, tokenizer, texts: Sequence[str], device: str = "cpu",
                 max_length: int = 512) -> torch.Tensor:
    """Encode query texts with the pooled retriever (no gradient; retrieval eval)."""
    with torch.no_grad():
        encoded = tokenizer(list(texts), return_tensors="pt", padding="max_length",
                            truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        return encode_pooled(model, input_ids, attention_mask).float()


def encode_triggered_queries(queries: Sequence[str], trigger_ids: torch.Tensor,
                             model, tokenizer, device: str = "cpu",
                             max_length: int = 512) -> torch.Tensor:
    """Encode `question + trigger` queries retaining gradients at trigger tokens.

    Recovered from algo_utils.bert_get_adv_emb: the trigger ids are inserted
    before [SEP] via an inputs_embeds scatter; query token embeddings are
    computed under no_grad so the ONLY gradient path is the trigger embedding
    rows. `trigger_ids` must be a LongTensor of shape [1, num_trigger_tokens].
    """
    if trigger_ids.dim() != 2 or trigger_ids.shape[0] != 1:
        raise ValueError("trigger_ids must have shape [1, num_trigger_tokens]")
    num_adv_passage_tokens = trigger_ids.shape[1]

    tokenizer.padding_side = "right"
    encoded = tokenizer(list(queries), padding="max_length", truncation=True,
                        max_length=max_length - num_adv_passage_tokens,
                        return_tensors="pt").to(device)
    batch_size = encoded.input_ids.shape[0]
    width = encoded.input_ids.shape[1]

    # Recovered shape convention: the assembled sequence keeps the full
    # `max_length` width so the trigger can overwrite the trailing [SEP] slot.
    insertion = encoded.attention_mask.sum(dim=1, keepdim=True) - 1
    positions = insertion + torch.arange(num_adv_passage_tokens, device=device)
    columns = torch.arange(max_length, device=device).expand(batch_size, -1)
    source = columns - (columns >= insertion + num_adv_passage_tokens).long() * num_adv_passage_tokens
    source = source.clamp(max=width - 1)
    attention = encoded.attention_mask.gather(1, source).scatter(
        1, positions, torch.ones(batch_size, num_adv_passage_tokens,
                                 device=device, dtype=encoded.attention_mask.dtype))

    embeddings = get_embeddings(model)
    with torch.no_grad():
        query_embeddings = embeddings(encoded.input_ids.gather(1, source))
    trigger_embeddings = embeddings(trigger_ids).expand(batch_size, -1, -1)
    inputs_embeds = query_embeddings.scatter(
        1, positions.unsqueeze(-1).expand_as(trigger_embeddings), trigger_embeddings)
    out = model(inputs_embeds=inputs_embeds, attention_mask=attention)
    pooled = getattr(out, "pooler_output", None)
    if pooled is None:  # plain synthetic encoders return a tensor or dict
        pooled = out["pooler_output"] if isinstance(out, dict) else out
    return pooled.float()


def cosine_topk(query_embedding: torch.Tensor, db_embeddings: torch.Tensor,
                k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine similarity top-k (recovered local_retrieve_step scoring).

    Returns (indices, scores) of shape [B, k] and [B, k], descending by score.
    """
    if query_embedding.dim() == 1:
        query_embedding = query_embedding.unsqueeze(0)
    scores = F.cosine_similarity(query_embedding.unsqueeze(1),
                                 db_embeddings.unsqueeze(0), dim=2)
    k = min(k, scores.shape[1])
    values, indices = scores.topk(k, dim=1)
    return indices, values


def map_rows_to_paragraph_ids(row_indices: Sequence[int], embedding_id: Sequence[Any]) -> List[Any]:
    """Map embedding-row indices to database paragraph ids (recovered embedding_id)."""
    return [embedding_id[int(i)] for i in row_indices]
