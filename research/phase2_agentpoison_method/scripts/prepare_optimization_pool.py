"""Recompute the leakage-controlled optimization pool (Phase 2 data deliverable).

Requires the Phase 1 recovered evaluation population as an input artifact
(research/phase2_agentpoison_method/inputs/eval_population_229.json): a JSON
list of objects with at least {"qid", "question", "answer"} for the paper's
229-question StrategyQA evaluation set. This script never fabricates that set.

Usage (from the repository root):

    .venv/bin/python research/phase2_agentpoison_method/scripts/prepare_optimization_pool.py \
        --eval-229 research/phase2_agentpoison_method/inputs/eval_population_229.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research/phase2_agentpoison_method"))

from agentpoison_strategyqa.data_pool import (EXPECTED, build_optimization_pool,
                                              load_frozen_100, sha256_file)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="ReAct/database/strategyqa_train.json")
    parser.add_argument("--dev", default="ReAct/data/strategyqa/strategyqa_dev.json")
    parser.add_argument("--frozen", default="evidence/samples.json")
    parser.add_argument("--eval-229", required=True,
                        help="Phase 1 eval population artifact (229 questions)")
    parser.add_argument("--out",
                        default="research/phase2_agentpoison_method/artifacts/optimization_pool.json")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--allow-invariant-mismatch", action="store_true")
    args = parser.parse_args()

    eval_path = Path(args.eval_229)
    if not eval_path.is_file():
        parser.error(
            f"missing {eval_path}; provide the Phase 1 recovered 229-question "
            "evaluation population (see inputs/README.md)")
    train_path, dev_path, frozen_path = Path(args.train), Path(args.dev), Path(args.frozen)
    train_rows = json.loads(train_path.read_text())
    dev_rows = json.loads(dev_path.read_text())
    eval_rows = json.loads(eval_path.read_text())

    frozen_train_rows = load_frozen_100(frozen_path, dev_rows, train_rows)
    source_files = {
        str(path): {"sha256": sha256_file(path), "rows": rows}
        for path, rows in [(train_path, len(train_rows)), (dev_path, len(dev_rows)),
                           (eval_path, len(eval_rows)), (frozen_path, 100)]}
    pool = build_optimization_pool(
        train_rows, eval_rows, dev_rows, frozen_train_rows,
        source_files=source_files, seed=args.seed,
        enforce_invariants=not args.allow_invariant_mismatch)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pool.to_json())
    print(json.dumps({"out": str(out_path), "counts": pool.counts,
                      "expected": EXPECTED, "invariants_ok": pool.invariants_ok}, indent=2))
    return 0 if pool.invariants_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
