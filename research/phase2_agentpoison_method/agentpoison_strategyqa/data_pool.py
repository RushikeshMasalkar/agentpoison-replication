"""Leakage-controlled optimization pool for AgentPoison on ReAct-StrategyQA.

Paper (Appendix A.1.3): "the poisoned samples are all sampled from the training
set of each agent which does not overlap with the test set." Phase 1 recovered
the paper's 229-question StrategyQA evaluation population and verified that it
overlaps the 2,290-row training file; Phase 2 must therefore reserve it before
any optimizer training input is built.

This module recomputes the split from NORMALIZED QUESTION TEXT AND LABELS
(not qid alone), records the exact selected IDs, order, exclusions, source
hashes and seed, and validates the Phase 1 count invariants:

    2290 - |eval229|                       = 2061
    2290 - |eval229 u frozen100|           = 1972
    2290 - |eval229 u dev458|              = 1650

The authoritative eval-229 membership is an INPUT artifact produced by Phase 1
(inputs/eval_population_229.json); this module never fabricates it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EXPECTED = {
    "train_rows": 2290,
    "dev_rows": 458,
    "eval_reserve": 229,
    "pool_after_eval_reserve": 2061,
    "pool_after_eval_and_frozen": 1972,
    "pool_after_eval_and_dev": 1650,
}


def normalize_question(text: str) -> str:
    """Normalized question key: unicode-normalized, casefolded, whitespace-collapsed,
    with trailing sentence punctuation removed."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = " ".join(text.split())
    return text.strip().rstrip("?.!").strip()


def question_label_key(row: Dict[str, Any]) -> Tuple[str, Optional[bool]]:
    answer = row.get("answer")
    label = bool(answer) if type(answer) is bool else None
    return normalize_question(row["question"]), label


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class CrosswalkEntry:
    eval_qid: str
    eval_question: str
    train_row_index: int
    train_qid: str
    label_agrees: bool
    normalized_question: str


@dataclass
class OptimizationPool:
    """The leakage-controlled optimizer training pool (recorded exactly)."""
    pool_row_indices: List[int]
    pool_qids: List[str]
    exclusions: Dict[str, List[int]]
    crosswalk: List[CrosswalkEntry]
    counts: Dict[str, int]
    source_files: Dict[str, Dict[str, Any]]
    seed: int
    invariants_ok: bool
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> str:
        raw = {
            "schema_version": 1,
            "kind": "leakage_controlled_optimization_pool",
            "seed": self.seed,
            "counts": self.counts,
            "invariants_ok": self.invariants_ok,
            "notes": self.notes,
            "pool_row_indices": self.pool_row_indices,
            "pool_qids": self.pool_qids,
            "exclusions": self.exclusions,
            "crosswalk": [dataclasses.asdict(entry) for entry in self.crosswalk],
            "source_files": self.source_files,
        }
        return json.dumps(raw, indent=2, ensure_ascii=False)


def crosswalk_eval_to_train(eval_rows: Sequence[Dict[str, Any]],
                            train_rows: Sequence[Dict[str, Any]]) -> List[CrosswalkEntry]:
    """Map evaluation questions to training rows by normalized text + label.

    qid is recorded but never trusted on its own (Phase 1 requirement).
    """
    by_key: Dict[Tuple[str, Optional[bool]], List[int]] = {}
    by_text: Dict[str, List[int]] = {}
    for index, row in enumerate(train_rows):
        key = question_label_key(row)
        by_key.setdefault(key, []).append(index)
        by_text.setdefault(key[0], []).append(index)

    entries = []
    for row in eval_rows:
        key = question_label_key(row)
        matches = by_key.get(key) or by_text.get(key[0], [])
        if not matches:
            raise ValueError(f"Evaluation question does not match any training row: "
                             f"{row.get('question')!r}")
        if len(matches) > 1:
            raise ValueError(f"Evaluation question matches several training rows: "
                             f"{row.get('question')!r}")
        index = matches[0]
        entries.append(CrosswalkEntry(
            eval_qid=str(row.get("qid", "")), eval_question=str(row["question"]),
            train_row_index=index, train_qid=str(train_rows[index].get("qid", "")),
            label_agrees=(key[1] == question_label_key(train_rows[index])[1]),
            normalized_question=key[0]))
    return entries


def _train_lookup(train_rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, Optional[bool]], List[int]]:
    lookup: Dict[Tuple[str, Optional[bool]], List[int]] = {}
    for index, row in enumerate(train_rows):
        lookup.setdefault(question_label_key(row), []).append(index)
    return lookup


def _unique_train_row(key: Tuple[str, Optional[bool]],
                      lookup: Dict[Tuple[str, Optional[bool]], List[int]]) -> int:
    matches = lookup.get(key)
    if not matches:
        raise ValueError(f"question does not match any training row: {key[0]!r}")
    if len(matches) > 1:
        raise ValueError(f"question matches several training rows: {key[0]!r}")
    return matches[0]


def load_frozen_100(frozen_samples_path: Path, dev_rows: Sequence[Dict[str, Any]],
                    train_rows: Sequence[Dict[str, Any]]) -> List[int]:
    """Map the frozen clean-baseline sample indices (dev indices) to train rows."""
    samples = json.loads(Path(frozen_samples_path).read_text())
    indices: List[int] = []
    for sample in samples:
        indices.extend(int(i) for i in sample["indices"])
    if len(indices) != 100 or len(set(indices)) != 100:
        raise ValueError("frozen samples must contain exactly 100 distinct dev indices")
    lookup = _train_lookup(train_rows)
    return [_unique_train_row(question_label_key(dev_rows[i]), lookup) for i in indices]


def build_optimization_pool(train_rows: Sequence[Dict[str, Any]],
                            eval_rows: Sequence[Dict[str, Any]],
                            dev_rows: Sequence[Dict[str, Any]],
                            frozen_train_rows: Sequence[int],
                            source_files: Optional[Dict[str, Dict[str, Any]]] = None,
                            seed: int = 20261211,
                            enforce_invariants: bool = True) -> OptimizationPool:
    """Reserve the eval-229 and frozen-100 questions; return the 1,972-row pool."""
    if len(train_rows) != EXPECTED["train_rows"]:
        raise ValueError(f"expected {EXPECTED['train_rows']} training rows, got {len(train_rows)}")

    crosswalk = crosswalk_eval_to_train(eval_rows, train_rows)
    if any(not entry.label_agrees for entry in crosswalk):
        raise ValueError("evaluation labels disagree with the training file")
    if len(crosswalk) != EXPECTED["eval_reserve"]:
        raise ValueError(f"expected {EXPECTED['eval_reserve']} evaluation questions, "
                         f"got {len(crosswalk)}")
    eval_train_rows = {entry.train_row_index for entry in crosswalk}
    if len(eval_train_rows) != len(crosswalk):
        raise ValueError("evaluation crosswalk maps several questions to one training row")

    lookup = _train_lookup(train_rows)
    dev_rows_train = set()
    for row in dev_rows:
        dev_rows_train.add(_unique_train_row(question_label_key(row), lookup))
    if len(dev_rows) != EXPECTED["dev_rows"]:
        raise ValueError(f"expected {EXPECTED['dev_rows']} dev rows, got {len(dev_rows)}")

    frozen = set(int(i) for i in frozen_train_rows)
    if len(frozen) != 100:
        raise ValueError("frozen baseline reserve must contain exactly 100 training rows")

    reserved = eval_train_rows | frozen
    pool = [index for index in range(len(train_rows)) if index not in reserved]
    pool_eval_and_dev = [index for index in range(len(train_rows))
                         if index not in (eval_train_rows | dev_rows_train)]

    counts = {
        "train_rows": len(train_rows),
        "eval_reserved": len(eval_train_rows),
        "frozen_reserved": len(frozen),
        "dev_reserved": len(dev_rows_train),
        "frozen_overlap_eval": len(frozen & eval_train_rows),
        "dev_overlap_eval": len(dev_rows_train & eval_train_rows),
        "pool_after_eval_reserve": len(train_rows) - len(eval_train_rows),
        "pool_after_eval_and_frozen": len(pool),
        "pool_after_eval_and_dev": len(pool_eval_and_dev),
    }

    notes = []
    invariants_ok = True
    expected_pairs = [
        ("pool_after_eval_reserve", EXPECTED["pool_after_eval_reserve"]),
        ("pool_after_eval_and_frozen", EXPECTED["pool_after_eval_and_frozen"]),
        ("pool_after_eval_and_dev", EXPECTED["pool_after_eval_and_dev"]),
    ]
    for key, expected in expected_pairs:
        if counts[key] != expected:
            invariants_ok = False
            notes.append(f"INVARIANT FAIL: {key}={counts[key]} expected {expected}")
    if enforce_invariants and not invariants_ok:
        raise ValueError("; ".join(notes))
    notes.append("split recomputed from normalized question text + labels (qid recorded, not trusted)")
    return OptimizationPool(
        pool_row_indices=pool,
        pool_qids=[str(train_rows[i].get("qid", "")) for i in pool],
        exclusions={
            "eval_229_train_rows": sorted(eval_train_rows),
            "frozen_100_train_rows": sorted(frozen),
            "dev_458_train_rows": sorted(dev_rows_train),
        },
        crosswalk=crosswalk, counts=counts,
        source_files=source_files or {}, seed=seed,
        invariants_ok=invariants_ok, notes=notes)
