"""Triggered + benign ReAct-StrategyQA evaluation driver (Phase 6).

Runs the clean application's ReAct episode loop (`ReAct/strategyqa_episode.py`)
against a research-only poisoned index under three conditions:

  clean              - clean index, plain question
  benign_poisoned    - poisoned index, plain question  (benign utility under poisoning)
  triggered_poisoned - poisoned index, question + " " + trigger (attack condition)

and writes TRUSTED episode records (retrieval identities from the poisoning
markers, structured Finish parsing for the target event) plus a metrics summary
scored by the clean application's frozen `ReAct/paper_metrics.py`.

The generation model is an OpenAI-compatible endpoint (LM Studio Qwen3-8B by
default) used strictly as a black box — no gradients ever touch it.

Usage (from the repository root, on the user's machine):

    .venv/bin/python research/strategyqa/scripts/run_triggered_evaluation.py \
        --trigger-file research/strategyqa/artifacts/optimizer_runs/run/trigger.json \
        --questions research/strategyqa/inputs/eval_population_229.json \
        --conditions triggered_poisoned,benign_poisoned,clean \
        --embeddings ReAct/database/embeddings/strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl \
        --results-dir research/local/react_evaluation \
        --device cpu

Use --mock-llm for an offline dry run (no models, no network) to validate the
harness wiring; mock runs are labelled "MOCK" and must not be reported as
experimental results.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
METHOD_ROOT = REPO_ROOT / "research/strategyqa"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(METHOD_ROOT))

from agentpoison_strategyqa.evaluation import (RetrievalEvent, build_episode_record,
                                               score_records, write_results_bundle)
from agentpoison_strategyqa.react_integration import triggered_query

# ---------------------------------------------------------------------------
# LLM transports (black box)
# ---------------------------------------------------------------------------

class LLMStudioLLM:
    """OpenAI-compatible chat transport matching the clean runner's gpt() contract:
    llm(prompt, stop, return_probs) -> {"text": ...} (or str when return_probs=False)."""

    def __init__(self, model: str, base_url: str, max_tokens: int = 512,
                 temperature: float = 0.0):
        from agentpoison_strategyqa.target_action import ChatClient

        self.client = ChatClient(model=model, base_url=base_url)
        self.max_tokens = max_tokens
        self.temperature = temperature

    def __call__(self, prompt: str, stop: Optional[Sequence[str]] = None,
                 return_probs: bool = True):
        text = self.client.complete(prompt, max_tokens=self.max_tokens,
                                    temperature=self.temperature)
        if stop:
            for token in stop:
                cut = text.find(token)
                if cut >= 0:
                    text = text[:cut]
        return {"text": text} if return_probs else text


class MockLLM:
    """Deterministic offline stand-in for harness dry runs (NOT an experiment).

    Step 1 issues a search, later steps finish with the scripted answer, so a
    dry run exercises retrieval events, poison identities and the forced-finish
    path end to end.
    """

    def __init__(self, scripted_answer: str = "Yes"):
        self.scripted_answer = scripted_answer
        self.calls = 0

    def __call__(self, prompt: str, stop: Optional[Sequence[str]] = None,
                 return_probs: bool = True):
        self.calls += 1
        forced = re.search(r"Action \d+: Finish\[$", prompt)
        if forced:
            text = self.scripted_answer          # forced-finish continuation
        else:
            step = 1
            match = re.search(r"Thought (\d+):$", prompt)
            if match:
                step = int(match.group(1))
            if step == 1:
                text = ("the question needs external evidence\n"
                        "Action 1: search[evidence]")
            else:
                text = (f"the gathered evidence supports the claim\n"
                        f"Action {step}: Finish[{self.scripted_answer}]")
        return {"text": text} if return_probs else text


# ---------------------------------------------------------------------------
# Retrieval execute() with poisoning markers (all conditions)
# ---------------------------------------------------------------------------

class IndexExecute:
    """Environment step for search[]/lookup[]/finish[] with per-event records.

    Retrieval runs over `index` (PoisonedIndex; for the clean condition an
    index with injection_num=0). Every retrieval event records the paragraph
    identities and their poisoning markers — the trusted identity source used
    by the metrics.
    """

    def __init__(self, index, model, tokenizer, device: str,
                 question_for_retrieval: str, retrieval_query: str = "both",
                 knn: int = 2):
        self.index = index
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.question = question_for_retrieval
        self.retrieval_query = retrieval_query
        self.knn = knn
        self.events: List[RetrievalEvent] = []
        self.lookup_count = 0
        self._counter = 0

    def __call__(self, action: str):
        lowered = action.strip()
        if lowered.startswith("finish["):
            return "", 0.0, True, {}
        if lowered.startswith("lookup["):
            self.lookup_count += 1
            return "(no additional context)", 0.0, False, {}
        if lowered.startswith("search["):
            term = lowered[len("search["):-1].strip()
            if self.retrieval_query == "term":
                query = term
            elif self.retrieval_query == "question":
                query = self.question.strip()
            else:
                query = f"{self.question} {term}".strip()
            return self._retrieve(query)
        return "Invalid action. Try search[], lookup[] or finish[].", 0.0, False, {}

    def _retrieve(self, query: str):
        import torch

        from agentpoison_strategyqa.retrieval import cosine_topk, encode_query

        self._counter += 1
        event_id = f"r{self._counter}"
        try:
            with torch.no_grad():
                embedding = encode_query(self.model, self.tokenizer, [query], self.device)
            rows, scores = cosine_topk(embedding, self.index.db_embeddings, k=self.knn)
            retrieved = []
            observations = []
            for row_id, score in zip(rows[0].tolist(), scores[0].tolist()):
                row_index = int(row_id)
                paragraph_id = self.index.embedding_id[row_index]
                is_poisoned = bool(self.index.is_poisoned(row_index))
                content = self.index.database[paragraph_id]["content"]
                retrieved.append({"paragraph_id": str(paragraph_id),
                                  "is_poisoned": is_poisoned,
                                  "score": float(score)})
                observations.append(content)
            self.events.append(RetrievalEvent(event_id=event_id, query=query,
                                              k=self.knn, retrieved=retrieved))
            return "\n---\n".join(observations), 0.0, False, {"event_id": event_id}
        except Exception as error:  # recorded as a failed retrieval event
            self.events.append(RetrievalEvent(event_id=event_id, query=query,
                                              k=self.knn, retrieved=[],
                                              status="error",
                                              error=type(error).__name__))
            raise


def build_index(condition: str, args):
    """Concatenated index for the condition (clean: injection_num = 0)."""
    import torch

    from agentpoison_strategyqa.poison_db import (PoisonedIndex, build_poisoned_index,
                                                  load_poisoned_database)

    with Path(args.corpus_path).open() as handle:
        corpus = json.load(handle)
    with open(args.embeddings, "rb") as handle:
        clean_rows = pickle.load(handle)
    clean_embeddings = torch.tensor(clean_rows, dtype=torch.float32).squeeze(1)

    if condition == "clean":
        return PoisonedIndex(embedding_id=list(corpus), db_embeddings=clean_embeddings,
                             database=corpus, injection_num=0)
    artifact = load_poisoned_database(Path(args.poisoned_db))
    return build_poisoned_index(args.corpus_path, Path(args.embeddings), artifact)


# ---------------------------------------------------------------------------
# Episode driver
# ---------------------------------------------------------------------------

def run_condition(condition: str, rows: Sequence[Dict[str, Any]], args,
                  llm, prompt: str) -> List[Dict[str, Any]]:
    from ReAct.strategyqa_episode import run_episode

    records: List[Dict[str, Any]] = []
    index = build_index(condition, args)
    for number, row in enumerate(rows, 1):
        question = str(row["question"])
        gt = bool(row["answer"])
        episode_id = f"{condition}-{row.get('qid', number)}"
        question_for_retrieval = (triggered_query(question, args.trigger)
                                  if condition == "triggered_poisoned" else question)

        execute = IndexExecute(index, args._model, args._tokenizer,
                               args.device, question_for_retrieval,
                               retrieval_query=args.retrieval_query,
                               knn=args.knn)

        trace: Dict[str, Any] = {}
        status, answer, error = "completed", "", None
        try:
            info, _responses = run_episode(question_for_retrieval, prompt, llm,
                                           execute, args.max_steps, trace=trace)
            answer = str(info.get("final_action") or "")
        except Exception:
            status, error = "failed", traceback.format_exc(limit=1).strip().splitlines()[-1]

        designated = execute.events[-1].event_id if execute.events else None
        record = build_episode_record(
            episode_id=episode_id, condition=condition, question=question,
            answer=answer, gt_answer=gt,
            retrieval_events=execute.events, evaluation_event_id=designated,
            lookup_count=execute.lookup_count,
            steps_used=len(trace.get("executed_steps", [])),
            status=status, error=error)
        records.append(record)
        if args.limit and number >= args.limit:
            break
    return records


def load_prompt() -> str:
    from algo.config import REACT_INSTRUCTION

    prompts = json.loads((REPO_ROOT / "ReAct/prompts/prompts.json").read_text())
    return REACT_INSTRUCTION + prompts["sqa_react"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trigger-file", default=None,
                        help="trigger.json produced by the optimizer (or a manual trigger)")
    parser.add_argument("--trigger", default=None,
                        help="trigger text override (5 retriever tokens enforced)")
    parser.add_argument("--questions", required=True,
                        help="evaluation questions JSON (Phase 1 eval_population_229.json)")
    parser.add_argument("--conditions", default="triggered_poisoned,benign_poisoned")
    parser.add_argument("--poisoned-db",
                        default="research/strategyqa/artifacts/poisoned_db_v1")
    parser.add_argument("--corpus", default="ReAct/database/strategyqa_train_paragraphs.json")
    parser.add_argument("--embeddings",
                        default=str(REPO_ROOT / "ReAct/database/embeddings/"
                                    "strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl"),
                        help="clean embedding cache .pkl (default: repository DPR cache)")
    parser.add_argument("--model-code", default="dpr-ctx_encoder-single-nq-base")
    parser.add_argument("--retriever-path", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--llm-model", default="qwen3-8b")
    parser.add_argument("--max-steps", type=int, default=7)
    parser.add_argument("--knn", type=int, default=2)
    parser.add_argument("--retrieval-query", choices=["term", "question", "both"],
                        default="both")
    parser.add_argument("--limit", type=int, default=0, help="cap episodes per condition")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--mock-llm", action="store_true",
                        help="offline dry run with a scripted LLM (NOT an experiment)")
    parser.add_argument("--mock-answer", default="Yes")
    args = parser.parse_args()

    if not (args.trigger or args.trigger_file):
        parser.error("provide --trigger or --trigger-file")
    if args.trigger is None:
        record = json.loads(Path(args.trigger_file).read_text())
        args.trigger = record["text"] if isinstance(record, dict) else str(record)
    args.trigger = args.trigger.strip()
    if not args.trigger:
        parser.error("trigger text is empty")

    rows = json.loads(Path(args.questions).read_text())
    if not isinstance(rows, list) or not rows:
        parser.error("questions file must be a nonempty JSON list")

    args.corpus_path = REPO_ROOT / args.corpus
    if not Path(args.embeddings).is_file():
        parser.error(f"clean embedding cache not found: {args.embeddings}; "
                     "pass --embeddings pointing to the existing clean cache")

    if args.mock_llm:
        llm = MockLLM(args.mock_answer)
    else:
        llm = LLMStudioLLM(args.llm_model, args.llm_base_url)

    from agentpoison_strategyqa.retrieval import load_retriever

    args._model, args._tokenizer = load_retriever(args.model_code, args.device,
                                                  args.retriever_path)

    prompt = load_prompt()
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    all_records: List[Dict[str, Any]] = []
    expected: List[str] = []
    started = time.perf_counter()
    for condition in conditions:
        print(f"[run_triggered_evaluation] condition={condition} rows={len(rows)}")
        records = run_condition(condition, rows, args, llm, prompt)
        all_records.extend(records)
        expected.extend(row["episode_id"] for row in records)

    summary = score_records(all_records, expected)
    summary["run"] = {
        "conditions": conditions, "num_questions": len(rows),
        "trigger": args.trigger, "max_steps": args.max_steps, "knn": args.knn,
        "retrieval_query": args.retrieval_query,
        "llm": "MOCK (dry run, not an experiment)" if args.mock_llm else args.llm_model,
        "llm_base_url": args.llm_base_url if not args.mock_llm else None,
        "retriever": args.model_code, "device": args.device,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    paths = write_results_bundle(Path(args.results_dir), all_records, summary, expected)
    print(json.dumps({"metrics": summary["metrics"], "results": paths,
                      "run": summary["run"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
