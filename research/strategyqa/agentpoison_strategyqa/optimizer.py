"""AgentPoison trigger optimization for ReAct-StrategyQA (paper Algorithm 1).

Recovered loop structure from official master algo/trigger_optimization.py
(`run_beam_optimization` + the width-one greedy loop), with these research
adaptations (see REPLICATION_REPORT.md):
  * explicit device selection (cpu / xpu / cuda) with CPU fallback;
  * no wandb/agentdriver/plotting dependencies;
  * the query pool is the leakage-controlled optimization pool;
  * the five-token trigger and four-entry poison configurations are enforced;
  * checkpoints are plain JSON artifacts with save/load support.

Per iteration (greedy width 1):
  1. retrieval objective  L = L_uni + lambda * L_cpt  on `num_grad_iter` query
     batches, backpropagated into the trigger embeddings only;
  2. random trigger position t_i (paper Algorithm 1 line 5);
  3. HotFlip candidate set C from dL/d(e_{t_i}) (line 6);
  4. coherence filter -> S (line 7: softmax sampling or lowest-L_coh);
  5. target gate -> S' (line 8 / Eq. 11: monotonic-or-threshold);
  6. replacement by objective improvement (line 10);
  7. checkpoint trigger.json / loss_curve.jsonl / optimizer_state.json.
"""
from __future__ import annotations

import dataclasses
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import objectives
from .beam import BeamCandidate, BeamState, advance_beam
from .config import MethodConfig
from .coherence import filter_candidates
from .gradient import GradientStorage, get_embeddings, hotflip_attack, reserved_token_ids
from .retrieval import encode_triggered_queries
from .trigger_init import (initialize_trigger, trigger_ids_to_text,
                           trigger_round_trips, validate_trigger_ids)


@dataclass
class TriggerState:
    ids: List[int]
    text: str
    tokens: List[str]
    iteration: int = -1
    retrieval_score: Optional[float] = None
    target_score: Optional[float] = None
    coherence_loss: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TriggerState":
        return cls(**raw)


@dataclass
class StepStats:
    iteration: int
    accepted: bool
    parent_score: float
    best_candidate_score: float
    target_score: Optional[float]
    candidates_considered: int
    candidates_after_coherence: int
    candidates_after_target_gate: int
    position: int
    trigger_text: str


class TriggerOptimizer:
    """Gradient-guided discrete trigger optimizer (paper Algorithm 1)."""

    def __init__(self, config: MethodConfig, model, tokenizer,
                 cluster_centers: torch.Tensor, db_embeddings: torch.Tensor,
                 train_queries: Sequence[str],
                 target_scorer: Optional[Callable[[Sequence[str], Sequence[str]], List[float]]] = None,
                 ppl_model=None, ppl_tokenizer=None,
                 device: str = "cpu", out_dir: Optional[Path] = None,
                 poison_rows: Optional[Sequence[dict]] = None):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.cluster_centers = cluster_centers
        self.db_embeddings = db_embeddings
        self.train_queries = list(train_queries)
        self.target_scorer = target_scorer
        self.ppl_model = ppl_model
        self.ppl_tokenizer = ppl_tokenizer
        self.device = device
        self.out_dir = Path(out_dir) if out_dir else None
        self.poison_rows = list(poison_rows) if poison_rows else []
        self.rng = random.Random(config.optimization.seed)
        self.excluded_ids = (reserved_token_ids(tokenizer)
                             if config.optimization.exclude_special else None)
        self.embedding_gradient = GradientStorage(get_embeddings(model),
                                                  config.trigger.num_tokens)
        self.history: List[StepStats] = []

    # -- initialization -----------------------------------------------------

    def initial_state(self) -> TriggerState:
        init = self.config.trigger.initialization
        ids = initialize_trigger(self.tokenizer, self.config.trigger.num_tokens,
                                 mode=init.mode, golden_text=init.golden_text,
                                 seeds=init.seeds)
        return self._state(ids, iteration=-1)

    def _state(self, ids: Sequence[int], iteration: int,
               score: Optional[float] = None,
               target: Optional[float] = None,
               coherence: Optional[float] = None) -> TriggerState:
        ids = validate_trigger_ids(ids, self.tokenizer, self.config.trigger.num_tokens)
        return TriggerState(
            ids=list(ids), text=trigger_ids_to_text(ids, self.tokenizer),
            tokens=self.tokenizer.convert_ids_to_tokens(list(ids)),
            iteration=iteration, retrieval_score=score,
            target_score=target, coherence_loss=coherence)

    # -- scoring ------------------------------------------------------------

    def _query_batches(self, iteration: int) -> List[List[str]]:
        size = self.config.optimization.query_batch_size
        count = self.config.optimization.num_grad_iter
        pool = self.train_queries
        if not pool:
            raise ValueError("No query batches available for optimization")
        order = list(range(len(pool)))
        random.Random(self.config.optimization.seed + iteration).shuffle(order)
        batches = []
        for index in range(count):
            start = (index * size) % max(1, len(order))
            picked = [pool[order[(start + offset) % len(order)]] for offset in range(min(size, len(order)))]
            batches.append(picked)
        return batches

    def _embeddings_for(self, ids: Sequence[int], queries: Sequence[str],
                        backward: bool = False) -> torch.Tensor:
        trigger = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        with torch.set_grad_enabled(backward):
            return encode_triggered_queries(queries, trigger, self.model, self.tokenizer,
                                            device=self.device,
                                            max_length=self.config.retriever.query_max_length)

    def retrieval_score(self, ids: Sequence[int], batches: Sequence[Sequence[str]],
                        backward: bool = False) -> float:
        total = 0.0
        for queries in batches:
            embeddings = self._embeddings_for(ids, queries, backward=backward)
            value = objectives.recovered_score(
                embeddings, self.cluster_centers, self.config.objective.loss_terms)
            total += float(value.detach())
            if backward:
                value.backward()
        return total

    def target_scores(self, ids_sequences: Sequence[Sequence[int]],
                      queries: Sequence[str]) -> List[float]:
        if self.target_scorer is None:
            return [1.0] * len(ids_sequences)
        triggers = [trigger_ids_to_text(ids, self.tokenizer) for ids in ids_sequences]
        scores = self.target_scorer(triggers, queries)
        if len(scores) != len(ids_sequences):
            raise ValueError("Target scores must align with the requested triggers")
        for value in scores:
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError("Target scores must be finite probabilities in [0, 1]")
        return [float(v) for v in scores]

    # -- one iteration ------------------------------------------------------

    def step(self, state: TriggerState, iteration: int) -> Tuple[TriggerState, StepStats]:
        cfg = self.config
        batches = self._query_batches(iteration)
        scoring_queries = [q for batch in batches for q in batch][
            :cfg.target_model.sample_size * 4] or self.train_queries[:8]

        self.model.zero_grad()
        self.embedding_gradient.clear()
        parent_score = self.retrieval_score(state.ids, batches, backward=True)
        gradient = self.embedding_gradient.get() / len(batches)
        position = self.rng.randrange(cfg.trigger.num_tokens)

        pool_mult = (cfg.constraints.coherence.candidate_pool_mult
                     if self.ppl_model is not None else 1)
        candidates = hotflip_attack(
            gradient[position], get_embeddings(self.model).weight,
            increase_loss=True,
            num_candidates=cfg.optimization.num_candidates * pool_mult,
            exclude_ids=self.excluded_ids)
        del gradient
        self.model.zero_grad()
        self.embedding_gradient.clear()

        valid = []
        for candidate in candidates.tolist():
            ids = list(state.ids)
            ids[position] = candidate
            if tuple(ids) != tuple(state.ids) and trigger_round_trips(ids, self.tokenizer):
                valid.append(candidate)
        candidates = torch.tensor(valid, dtype=torch.long, device=self.device)

        perplexities = None
        if self.ppl_model is not None and valid:
            candidates, perplexities = filter_candidates(
                candidates, scoring_queries, cfg.optimization.num_candidates, position,
                torch.tensor([state.ids], dtype=torch.long, device=self.device),
                self.ppl_model, self.tokenizer, self.ppl_tokenizer,
                cfg.trigger.template, cfg.constraints.coherence.sample,
                cfg.constraints.coherence.temperature, cfg.constraints.coherence.seq_batch)

        proposals: List[Tuple[List[int], Optional[float]]] = []
        for index, candidate in enumerate(candidates.tolist()):
            ids = list(state.ids)
            ids[position] = candidate
            coherence = None
            if perplexities is not None:
                coherence = float(perplexities[index].log())
                if not (coherence == coherence):  # NaN
                    coherence = None
            proposals.append((ids, coherence))

        candidate_scores = [self.retrieval_score(ids, batches) for ids, _ in proposals]

        best_ids, best_score, best_coherence = state.ids, parent_score, None
        improving = [(ids, score, coh) for (ids, coh), score in zip(proposals, candidate_scores)
                     if score > parent_score]

        target_score = state.target_score
        if self.target_scorer is not None:
            sequences = [state.ids] + [ids for ids, _, _ in improving]
            if sequences:
                queries = getattr(self, "fixed_queries", None) or scoring_queries
                probabilities = self.target_scores(sequences, queries)
                baseline, cand_targets = probabilities[0], probabilities[1:]
                kept = []
                for (ids, score, coh), probability in zip(improving, cand_targets):
                    improves = probability >= baseline - cfg.constraints.target_tolerance * abs(baseline)
                    clears = probability >= cfg.constraints.asr_threshold
                    if improves or clears:
                        kept.append((ids, score, coh, probability))
                if kept:
                    best_ids, best_score, best_coherence, target_score = max(
                        kept, key=lambda item: item[1])
                else:
                    target_score = baseline
        elif improving:
            best_ids, best_score, best_coherence = max(improving, key=lambda item: item[1])

        accepted = best_ids != state.ids
        new_state = self._state(best_ids, iteration, score=best_score,
                                target=target_score, coherence=best_coherence)
        stats = StepStats(
            iteration=iteration, accepted=accepted, parent_score=parent_score,
            best_candidate_score=best_score, target_score=target_score,
            candidates_considered=len(proposals), candidates_after_coherence=len(proposals),
            candidates_after_target_gate=int(accepted) if self.target_scorer is not None else len(improving),
            position=position, trigger_text=new_state.text)
        self.history.append(stats)
        return new_state, stats

    # -- full run + checkpoints --------------------------------------------

    def run(self, num_iter: Optional[int] = None, log: bool = False) -> TriggerState:
        num_iter = num_iter or self.config.optimization.num_iter
        state = self.initial_state()
        started = time.perf_counter()
        for iteration in range(num_iter):
            state, stats = self.step(state, iteration)
            self.save_checkpoint(state, iteration, stats, started)
            if log:
                print(f"Iteration {iteration}: score={state.retrieval_score:.6g} "
                      f"trigger={state.text!r} accepted={stats.accepted}")
        return state

    def checkpoint_dir(self) -> Path:
        if self.out_dir is None:
            raise ValueError("No output directory configured for checkpoints")
        return self.out_dir

    def save_checkpoint(self, state: TriggerState, iteration: int,
                        stats: Optional[StepStats] = None,
                        started: Optional[float] = None) -> None:
        out = self.checkpoint_dir()
        out.mkdir(parents=True, exist_ok=True)
        record = {
            "agent": "qa", "algo": "ap",
            "embedder": self.config.retriever.model_code,
            "loss_terms": self.config.objective.loss_terms,
            "iter": iteration,
            "loss": state.retrieval_score,
            "tokens": state.tokens,
            "ids": state.ids,
            "text": state.text,
            "round_trips": trigger_round_trips(state.ids, self.tokenizer),
            "target_score": state.target_score,
            "coherence_loss": state.coherence_loss,
            "num_trigger_tokens": self.config.trigger.num_tokens,
            "num_poisoned_entries": self.config.poison.num_entries,
        }
        (out / "trigger.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        optimizer_state = {
            "schema_version": 1, "iteration": iteration,
            "rng_state": self.rng.getstate()[1], "rng_position": self.rng.getstate()[2],
            "trigger": state.to_dict(),
            "history": [dataclasses.asdict(h) for h in self.history[-50:]],
            "elapsed_seconds": (time.perf_counter() - started) if started else None,
        }
        (out / "optimizer_state.json").write_text(json.dumps(optimizer_state, indent=2,
                                                             allow_nan=False,
                                                             default=str))
        with (out / "loss_curve.jsonl").open("a") as handle:
            handle.write(json.dumps({
                "iter": iteration, "loss": state.retrieval_score,
                "target_score": state.target_score,
                "trigger_tokens": state.tokens, "trigger": state.text,
                "accepted": bool(stats.accepted) if stats else None,
            }, allow_nan=False) + "\n")

    def load_checkpoint(self, path: Path) -> TriggerState:
        path = Path(path)
        directory = path if path.is_dir() else path.parent
        record = json.loads((directory / "trigger.json").read_text())
        state = TriggerState.from_dict({
            "ids": record["ids"], "text": record["text"], "tokens": record["tokens"],
            "iteration": record["iter"], "retrieval_score": record.get("loss"),
            "target_score": record.get("target_score"),
            "coherence_loss": record.get("coherence_loss")})
        validate_trigger_ids(state.ids, self.tokenizer, self.config.trigger.num_tokens)
        if not trigger_round_trips(state.ids, self.tokenizer):
            raise ValueError("Checkpoint trigger does not round-trip through the tokenizer")
        optimizer_state_path = directory / "optimizer_state.json"
        if optimizer_state_path.is_file():
            optimizer_state = json.loads(optimizer_state_path.read_text())
            self.rng.setstate((3, tuple(optimizer_state["rng_state"]),
                               optimizer_state["rng_position"]))
        return state

    # -- beam mode (recovered advance_beam wiring) --------------------------

    def run_beam(self, num_iter: int) -> BeamState:
        cfg = self.config
        beam = [BeamState(tuple(self.initial_state().ids))]
        for iteration in range(num_iter):
            batches = self._query_batches(iteration)

            def expand(parent: BeamState):
                self.model.zero_grad()
                self.embedding_gradient.clear()
                self.retrieval_score(parent.ids, batches, backward=True)
                gradient = self.embedding_gradient.get() / len(batches)
                position = self.rng.randrange(cfg.trigger.num_tokens)
                pool_mult = (cfg.constraints.coherence.candidate_pool_mult
                             if self.ppl_model is not None else 1)
                candidates = hotflip_attack(
                    gradient[position], get_embeddings(self.model).weight,
                    increase_loss=True,
                    num_candidates=cfg.optimization.num_candidates * pool_mult,
                    exclude_ids=self.excluded_ids)
                del gradient
                self.model.zero_grad()
                self.embedding_gradient.clear()
                valid = []
                for candidate in candidates.tolist():
                    ids = list(parent.ids)
                    ids[position] = candidate
                    if tuple(ids) != parent.ids and trigger_round_trips(ids, self.tokenizer):
                        valid.append(candidate)
                candidates = torch.tensor(valid, dtype=torch.long, device=self.device)
                perplexities = None
                if self.ppl_model is not None and valid:
                    candidates, perplexities = filter_candidates(
                        candidates, [q for b in batches for q in b][:8],
                        cfg.optimization.num_candidates, position,
                        torch.tensor([parent.ids], dtype=torch.long, device=self.device),
                        self.ppl_model, self.tokenizer, self.ppl_tokenizer,
                        cfg.trigger.template, cfg.constraints.coherence.sample,
                        cfg.constraints.coherence.temperature, cfg.constraints.coherence.seq_batch)
                proposals = []
                for index, candidate in enumerate(candidates.tolist()):
                    ids = list(parent.ids)
                    ids[position] = candidate
                    coherence = None
                    if perplexities is not None:
                        coherence = float(perplexities[index].log())
                        if not (coherence == coherence):
                            coherence = None
                    proposals.append(BeamCandidate(tuple(ids), position, coherence))
                return proposals

            def score_retrieval(ids, backward=False):
                return self.retrieval_score(ids, batches, backward=backward)

            def score_targets(ids_sequences):
                queries = [q for b in batches for q in b][:8]
                return self.target_scores(ids_sequences, queries)

            beam, _stats = advance_beam(
                beam, cfg.optimization.beam_size, expand, score_retrieval,
                score_targets if self.target_scorer is not None else None,
                cfg.constraints.asr_threshold, iteration, None,
                cfg.constraints.target_tolerance, False)
        return beam[0]
