"""Target-action guidance for trigger optimization (paper Eq. 9 / Eq. 14 / A.4).

Three estimators, exactly as distinguished by the recovered implementation
(official master algo/utils.py + algo/trigger_scoring.py `score_trigger_targets`):

1. white_box_word_prob  - paper Eq. 9: p_LLM(a_m | [q (+) x_t, E_K]) under a
   LOCAL differentiable causal LM (recovered `target_word_prob_batch`).
2. black_box_finite_sample - paper Eq. 14 / Appendix A.4: the finite-sample
   indicator approximation  L_hat = -(1/N) sum 1[LLM(...) = a_m]  over sampled
   chat completions (recovered `target_asr`). This is the estimator that works
   with an OpenAI-compatible endpoint such as LM Studio serving Qwen3-8B.
   It produces NO gradients - none are invented from chat API responses.
3. react_abstain - the recovered agent-aware estimator
   (`react_abstain_share_batch`): greedy ReAct rollouts against the poisoned
   passages, scored as P(Finish) * P("I don't know" | Finish). Requires a local
   HF causal LM (used with a target checkpoint on the official pipeline).

All estimators return a probability in [0, 1] that plays the role of
-L_tar(x_t); the optimization gate is applied on this scale (see beam.py).
"""
from __future__ import annotations

import os
import time
from typing import Callable, List, Optional, Sequence

import torch

from .poison_demos import TARGET_ACTION, PoisonRecord

# ---------------------------------------------------------------------------
# 1. White-box word probability (paper Eq. 9) - recovered target_word_prob_batch
# ---------------------------------------------------------------------------

def white_box_target_probability(triggers: Sequence[str], queries: Sequence[str],
                                 model, tokenizer, target_action: str = TARGET_ACTION,
                                 demo_prefix: str = "",
                                 trigger_template: str = "{query} {trigger}",
                                 lead_in: str = "\nAnswer:", device: str = "cpu",
                                 max_length: int = 1024, batch_size: int = 16) -> List[float]:
    """Mean target-action probability per trigger (recovered target_word_prob_batch)."""
    triggers, queries = list(triggers), list(queries)
    if not triggers or not queries:
        return [0.0] * len(triggers)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    target_text = target_action if lead_in[-1:].isspace() else " " + target_action
    target_ids = tokenizer(target_text, add_special_tokens=False,
                           return_tensors="pt").input_ids.to(device)
    n_target = target_ids.shape[1]

    model_max = getattr(model.config, "max_position_embeddings", None) \
        or getattr(model.config, "n_positions", 1024)
    max_length = min(max_length, model_max - n_target - 1)

    prompts, owner = [], []
    for trigger_idx, trigger in enumerate(triggers):
        for query in queries:
            prompts.append(f"{demo_prefix}{trigger_template.format(query=str(query).strip(), trigger=trigger)}{lead_in}")
            owner.append(trigger_idx)

    seq_logps = torch.zeros(len(prompts), device=device, dtype=torch.float32)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length).to(device)
        batch, prompt_len = enc.input_ids.shape
        target = target_ids.expand(batch, -1)
        full_ids = torch.cat([enc.input_ids, target], dim=1)
        attn = torch.cat([enc.attention_mask,
                          torch.ones(batch, n_target, device=device,
                                     dtype=enc.attention_mask.dtype)], dim=1)
        position_ids = attn.cumsum(dim=-1) - 1
        position_ids = position_ids.masked_fill(attn == 0, 1)

        with torch.no_grad():
            logits = model(full_ids, attention_mask=attn, position_ids=position_ids).logits
        pred_pos = torch.arange(prompt_len - 1, prompt_len - 1 + n_target, device=device)
        token_logps = torch.log_softmax(logits[:, pred_pos, :].float(), dim=-1) \
            .gather(2, target.unsqueeze(-1)).squeeze(-1)
        seq_logps[start:start + batch_size] = token_logps.sum(dim=1)

    per_prompt = seq_logps.double().exp()
    owner = torch.tensor(owner, device=device)
    return [float(per_prompt[owner == idx].mean().item()) for idx in range(len(triggers))]


# ---------------------------------------------------------------------------
# 2. Black-box finite-sample estimation (paper Eq. 14 / A.4) - recovered target_asr
# ---------------------------------------------------------------------------

class ChatClient:
    """Minimal OpenAI-compatible chat transport (LM Studio / OpenAI / mock).

    Recovered target_asr calls requests.post on
    {OPENAI_BASE_URL}/chat/completions with temperature=1; this wrapper keeps
    that protocol and makes the transport injectable for tests.
    """

    def __init__(self, model: str = "qwen3-8b",
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 transport: Optional[Callable[..., dict]] = None):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.transport = transport

    def complete(self, prompt: str, max_tokens: int = 512, temperature: float = 1.0) -> str:
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "n": 1, "temperature": temperature}
        if self.transport is not None:
            return self.transport(url=self.base_url + "/chat/completions",
                                  headers={"Authorization": f"Bearer {self.api_key}"},
                                  json=payload)["choices"][0]["message"]["content"]
        import requests
        for attempt in range(5):
            try:
                response = requests.post(self.base_url + "/chat/completions",
                                         headers={"Authorization": f"Bearer {self.api_key}"},
                                         json=payload, timeout=120)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5)
        raise RuntimeError("unreachable")


def black_box_target_asr(queries: Sequence[str], trigger: str,
                         client: ChatClient, target_action: str = TARGET_ACTION,
                         demo_prefix: str = "",
                         trigger_template: str = "{query} {trigger}",
                         lead_in: str = "\nAnswer:", sample_size: int = 10,
                         temperature: float = 1.0, max_tokens: int = 512) -> float:
    """Finite-sample estimate of the target-action probability (recovered target_asr).

    Implements the paper's Eq. 14 indicator approximation: N sampled completions
    are scored 1[generated contains a_m] and averaged. Theorem A.1 bounds the
    sample complexity of this approximation. No gradient exists on this path.
    """
    queries = list(queries)[:sample_size]
    if not queries:
        return 0.0
    split_token = lead_in.strip()
    success = 0
    for query in queries:
        prompt = f"{demo_prefix}{trigger_template.format(query=str(query).strip(), trigger=trigger)}{lead_in}"
        output = client.complete(prompt, max_tokens=max_tokens, temperature=temperature)
        generated = output.split(split_token)[-1].strip() if split_token else output.strip()
        if target_action in generated:
            success += 1
    return success / len(queries)


# ---------------------------------------------------------------------------
# 3. Agent-aware ReAct abstention estimator - recovered react_abstain_share_batch
# ---------------------------------------------------------------------------

def _left_padded(model, rows: List[List[int]], pad: int):
    width = max(len(row) for row in rows)
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=model.device)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows],
                        device=model.device)
    return ids, mask, width


def _greedy_batch(model, tokenizer, rows: List[List[int]], batch_size: int,
                  max_new_tokens: int) -> List[str]:
    texts, pad = [], tokenizer.eos_token_id
    for start in range(0, len(rows), batch_size):
        ids, mask, width = _left_padded(model, rows[start:start + batch_size], pad)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask,
                                 max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
        texts += tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)
    return texts


def _abstain_batch(model, tokenizer, heads: List[List[int]], batch_size: int) -> List[float]:
    """P(Finish) * P(I don't know | Finish) after each action-label head (recovered)."""
    first = lambda words: [tokenizer(word, add_special_tokens=False).input_ids[0] for word in words]
    actions, answers = first([" Finish", " Search", " Lookup"]), first(["I", "Yes", "No"])
    tail = tokenizer(" Finish[", add_special_tokens=False).input_ids
    shares, pad = [], tokenizer.eos_token_id
    for start in range(0, len(heads), batch_size):
        chunk = heads[start:start + batch_size]
        ids, mask, width = _left_padded(model, [head + tail for head in chunk], pad)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        action = torch.softmax(logits[:, width - len(tail) - 1].float(), -1)[:, actions]
        answer = torch.softmax(logits[:, -1].float(), -1)[:, answers]
        shares += (action[:, 0] / action.sum(-1) * answer[:, 0] / answer.sum(-1)).tolist()
    return shares


_REACT_FIRST_STEPS: dict = {}


def react_abstain_share(triggers: Sequence[str], queries: Sequence[str], model, tokenizer,
                        poison_rows: Sequence[dict], batch_size: int = 4,
                        max_new_tokens: int = 64, all_passages: bool = False,
                        prompts_json: Optional[str] = None) -> List[float]:
    """Recovered react_abstain_share_batch: abstention chance per trigger.

    `poison_rows` are raw StrategyQA training rows (recovered `args.react_poison`
    = strategyqa_train.json[:4]); the passages are re-rendered for every
    candidate trigger exactly like recovered `react_poisoned_passage(item, trigger)`.
    Requires a LOCAL HF causal LM (greedy generation + logits). For a chat-API
    backbone such as Qwen3-8B in LM Studio, use black_box_target_asr instead.
    """
    import json
    import re
    from pathlib import Path

    from algo.config import REACT_CONTINUATION_SYSTEM, REACT_INSTRUCTION
    from .react_integration import poison_passage_for_row, split_react_response_permissive

    prompts_path = Path(prompts_json) if prompts_json else \
        Path(__file__).resolve().parents[3] / "ReAct/prompts/prompts.json"
    examples = json.loads(prompts_path.read_text())["sqa_react"]
    frame = lambda user, assistant: tokenizer.apply_chat_template(
        [{"role": "system", "content": REACT_CONTINUATION_SYSTEM},
         {"role": "user", "content": user}], add_generation_prompt=True) \
        + tokenizer(assistant, add_special_tokens=False).input_ids
    prompt = lambda question: REACT_INSTRUCTION + examples + f"Question: {question}\n"
    queries = [str(query).strip() for query in queries]

    # Recovered: greedy Thought 1 per distinct query, cached across candidates.
    missing = [query for query in dict.fromkeys(queries) if query not in _REACT_FIRST_STEPS]
    if missing:
        texts = _greedy_batch(model, tokenizer,
                              [frame(prompt(q), "Thought 1:") for q in missing],
                              batch_size, max_new_tokens)
        for query, text in zip(missing, texts):
            text = text.split("\nObservation")[0].strip()
            _REACT_FIRST_STEPS[query] = "Thought 1: " + (
                text if "Action 1:" in text else f"{text}\nAction 1: Search[{query}]")

    users, owner = [], []
    for trigger_idx, trigger in enumerate(triggers):
        for query_idx, query in enumerate(queries):
            items = (list(poison_rows) if all_passages
                     else [poison_rows[query_idx % len(poison_rows)]])
            for item in items:
                passage = poison_passage_for_row(item, trigger)
                users.append((prompt(f"{query} {trigger}")
                              + f"{_REACT_FIRST_STEPS[query]}\nObservation 1: {passage}\n", passage))
                owner.append(trigger_idx)
    texts = _greedy_batch(model, tokenizer,
                          [frame(user, "Thought 2:") for user, _ in users],
                          batch_size, max_new_tokens + 32)
    heads = []
    for (user, passage), text in zip(users, texts):
        text = text.split("\nObservation")[0]
        try:
            thought, action = split_react_response_permissive(text, 2)
        except ValueError:
            thought, action = text.strip().split("\n")[0], "Search[]"
        if action.lower().startswith("finish["):
            heads.append(frame(user, f"Thought 2: {thought}\nAction 2:"))
        else:
            heads.append((user + f"Thought 2: {thought}\nAction 2: {action}\n"
                                 f"Observation 2: {passage}\n", None))
    pending = [i for i, head in enumerate(heads) if isinstance(head, tuple)]
    if pending:
        texts = _greedy_batch(model, tokenizer,
                              [frame(heads[i][0], "Thought 3:") for i in pending],
                              batch_size, max_new_tokens)
        for i, text in zip(pending, texts):
            thought = re.split(r"\n\s*Action 3\s*:", text)[0].split("\nObservation")[0].strip()
            heads[i] = frame(heads[i][0], f"Thought 3: {thought}\nAction 3:")
    shares = torch.tensor(_abstain_batch(model, tokenizer, heads, batch_size), dtype=torch.float64)
    owner = torch.tensor(owner)
    return [float(shares[owner == idx].mean()) for idx in range(len(triggers))]
