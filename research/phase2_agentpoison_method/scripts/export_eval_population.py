"""Export the recovered 229-question evaluation population (Phase 1 artifact).

Read-only reconstruction: either validates a direct 229-question JSON found in
the historical archive, or rebuilds it from the Phase 1 question_crosswalk.csv
plus the original StrategyQA training file (normalized question text + label
matching, exactly as Phase 1 did). Writes only
`research/phase2_agentpoison_method/inputs/eval_population_229.json`
(gitignored research input; never published).

Phase 1 invariants enforced here:
  * exactly 229 rows; 229 distinct qids; 229 distinct normalized questions
  * exactly 107 True and 122 False labels
  * every row matches exactly one training row by normalized text + label

Usage (repository root):

    .venv/bin/python research/phase2_agentpoison_method/scripts/export_eval_population.py \
        --crosswalk research/phase1_provenance/question_crosswalk.csv \
        --train ReAct/database/strategyqa_train.json \
        --out research/phase2_agentpoison_method/inputs/eval_population_229.json

or, if the archive contains the questions directly:

    .venv/bin/python .../export_eval_population.py --source-json /path/to/229.json \
        --train ReAct/database/strategyqa_train.json --out .../eval_population_229.json

Run `--self-check` to validate the machinery on synthetic data (no inputs).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research/phase2_agentpoison_method"))

EXPECTED_ROWS = 229
EXPECTED_TRUE = 107
EXPECTED_FALSE = 122


def normalize_question(text: str) -> str:
    from agentpoison_strategyqa.data_pool import normalize_question as _norm

    return _norm(text)


def _label(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in ("true", "yes", "1"):
        return True
    if token in ("false", "no", "0"):
        return False
    return None


def _find_column(fieldnames: List[str], *needles: str) -> Optional[str]:
    lowered = {name: name.lower() for name in fieldnames}
    for needle in needles:
        for original, name in lowered.items():
            if needle in name:
                return original
    return None


def rows_from_crosswalk(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        q_col = _find_column(fieldnames, "qid", "id")
        question_col = _find_column(fieldnames, "question")
        label_col = _find_column(fieldnames, "answer", "label", "gt")
        if not question_col or not label_col:
            raise SystemExit(
                f"crosswalk columns not recognized: {fieldnames}; need a question "
                f"column and an answer/label column (qid optional)")
        rows = []
        for number, raw in enumerate(reader, 1):
            rows.append({
                "qid": str(raw.get(q_col, "")).strip() or f"EVAL-{number:04d}",
                "question": raw[question_col].strip(),
                "answer": _label(raw[label_col]),
            })
        return rows


def rows_from_source_json(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise SystemExit("source JSON must be a list of question objects")
    return [{"qid": str(row.get("qid", "")), "question": str(row["question"]),
             "answer": _label(row.get("answer"))} for row in raw]


def validate(rows: List[Dict[str, Any]], train_rows: List[Dict[str, Any]]) -> None:
    problems = []
    if len(rows) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, got {len(rows)}")
    if len({row['qid'] for row in rows}) != len(rows):
        problems.append("qids are not distinct")
    normalized = [normalize_question(row["question"]) for row in rows]
    if len(set(normalized)) != len(rows):
        problems.append("normalized questions are not distinct")
    n_true = sum(row["answer"] is True for row in rows)
    n_false = sum(row["answer"] is False for row in rows)
    if (n_true, n_false) != (EXPECTED_TRUE, EXPECTED_FALSE):
        problems.append(f"labels: {n_true} True / {n_false} False, expected "
                        f"{EXPECTED_TRUE}/{EXPECTED_FALSE}")
    if any(row["answer"] is None for row in rows):
        problems.append("some labels are not Boolean")
    # every row must match exactly one training row by normalized text + label
    from agentpoison_strategyqa.data_pool import question_label_key

    lookup: Dict[Tuple[str, Optional[bool]], List[int]] = {}
    for index, row in enumerate(train_rows):
        lookup.setdefault(question_label_key(row), []).append(index)
    for row in rows:
        key = (normalize_question(row["question"]), row["answer"])
        matches = lookup.get(key) or []
        if len(matches) != 1:
            problems.append(f"row {row['qid']!r} matches {len(matches)} training rows")
            if len(problems) > 6:
                break
    if problems:
        raise SystemExit("VALIDATION FAILED:\n  " + "\n  ".join(problems))
    print(f"validation OK: {EXPECTED_ROWS} rows ({EXPECTED_TRUE} True / "
          f"{EXPECTED_FALSE} False), all matched 1:1 to training rows")


def self_check() -> int:
    train = [{"qid": f"q{i}", "question": f"What is item {i}?", "answer": bool(i % 2)}
             for i in range(400)]
    # 229 rows: 107 True / 122 False, drawn from distinct train rows
    true_rows = [row for row in train if row["answer"]][:107]
    false_rows = [row for row in train if not row["answer"]][:122]
    rows = [{"qid": f"EVAL-{i}", "question": r["question"], "answer": r["answer"]}
            for i, r in enumerate(true_rows + false_rows)]
    validate(rows, train)
    bad = [dict(rows[0]), dict(rows[0])]
    try:
        validate(bad, train)
    except SystemExit:
        print("self-check OK: invalid input correctly rejected")
        return 0
    print("self-check FAILED: invalid input was accepted")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crosswalk", default=None)
    parser.add_argument("--source-json", default=None)
    parser.add_argument("--train", default="ReAct/database/strategyqa_train.json")
    parser.add_argument("--out",
                        default="research/phase2_agentpoison_method/inputs/eval_population_229.json")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return self_check()
    if not (args.crosswalk or args.source_json):
        parser.error("provide --crosswalk or --source-json (or --self-check)")

    train_rows = json.loads((REPO_ROOT / args.train).read_text())
    rows = (rows_from_crosswalk(Path(args.crosswalk)) if args.crosswalk
            else rows_from_source_json(Path(args.source_json)))
    for row in rows:
        if row["answer"] is None:
            raise SystemExit(f"unparseable label for qid {row['qid']!r}")
    validate(rows, train_rows)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"wrote {out_path} ({len(rows)} rows) — research input, stays untracked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
