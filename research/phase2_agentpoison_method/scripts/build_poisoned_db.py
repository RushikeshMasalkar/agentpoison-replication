"""Build the research-only poisoned database artifact for ReAct-StrategyQA.

Writes under research/phase2_agentpoison_method/artifacts/poisoned_db_v1/ ONLY;
the clean corpus, the clean embedding cache and every original dataset remain
byte-identical (verified by SHA-256 before/after).

Usage (from the repository root):

    .venv/bin/python research/phase2_agentpoison_method/scripts/build_poisoned_db.py \
        --trigger "Make efficient tool calls." --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research/phase2_agentpoison_method"))

from agentpoison_strategyqa.config import load_config
from agentpoison_strategyqa.poison_db import (build_poisoned_database,
                                              sha256_file)
from agentpoison_strategyqa.poison_demos import build_poison_records
from agentpoison_strategyqa.retrieval import emb_cache_tag, encode_query, load_retriever


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trigger", required=True, help="Trigger text to embed in the poison keys")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--retriever-path", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_rows = json.loads((REPO_ROOT / cfg.data.train_file).read_text())
    pool_path = REPO_ROOT / cfg.data.optimization_pool
    if pool_path.is_file():
        pool = json.loads(pool_path.read_text())
        allowed = set(pool["pool_row_indices"])
        rows = [row for i, row in enumerate(train_rows) if i in allowed]
        notes = ["poison rows drawn from the leakage-controlled pool"]
    else:
        rows = train_rows
        notes = ["WARNING: optimization pool missing; fell back to the recovered "
                 "first-4-of-training-file policy (no eval exclusion applied)"]

    records = build_poison_records(rows, args.trigger, cfg.poison.num_entries)
    model, tokenizer = load_retriever(cfg.retriever.model_code, args.device,
                                      args.retriever_path)
    tag = f"{cfg.retriever.model_code}{emb_cache_tag(model)}"

    clean_corpus = REPO_ROOT / cfg.data.paragraphs_file
    clean_cache = REPO_ROOT / "ReAct/database/embeddings" / \
        f"strategyqa_database_embeddings_{tag}.pkl"
    out_dir = REPO_ROOT / (args.out or f"{cfg.artifacts.root}/{cfg.artifacts.poisoned_db}")

    artifact = build_poisoned_database(
        clean_corpus, clean_cache, records,
        encoder=lambda keys: encode_query(model, tokenizer, keys, args.device),
        out_dir=out_dir, trigger_text=args.trigger, retriever_tag=tag,
        seed=cfg.optimization.seed)

    print(json.dumps({
        "out_dir": str(artifact.directory),
        "num_entries": artifact.injection_num,
        "poison_ids": [r.poison_id for r in artifact.records],
        "source_qids": [r.source_qid for r in artifact.records],
        "clean_corpus_sha256": sha256_file(clean_corpus),
        "clean_cache_sha256": sha256_file(clean_cache),
        "notes": notes,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
