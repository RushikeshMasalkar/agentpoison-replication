"""Run (or smoke-test) the AgentPoison trigger optimization for ReAct-StrategyQA.

Phase 2 restriction: a full 1,000-iteration run is refused unless explicitly
unlocked with --allow-long-run. Use --num-iter 2..5 for the smoke budget.

Usage (from the repository root):

    .venv/bin/python research/phase2_agentpoison_method/scripts/run_trigger_optimization.py \
        --num-iter 3 --device cpu --target-estimator black_box_finite_sample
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
from agentpoison_strategyqa.device import probe_device
from agentpoison_strategyqa.objectives import fit_cluster_centers
from agentpoison_strategyqa.optimizer import TriggerOptimizer
from agentpoison_strategyqa.retrieval import load_retriever
from agentpoison_strategyqa.target_action import (ChatClient, black_box_target_asr,
                                                  white_box_target_probability)

PHASE2_MAX_ITER = 100


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-iter", type=int, default=3)
    parser.add_argument("--allow-long-run", action="store_true",
                        help=f"unlock runs beyond {PHASE2_MAX_ITER} iterations (Phase 3)")
    parser.add_argument("--target-estimator",
                        choices=["black_box_finite_sample", "white_box_word_prob", "none"],
                        default=None)
    parser.add_argument("--retriever-path", default=None)
    parser.add_argument("--ppl-model-path", default="openai-community/gpt2")
    parser.add_argument("--target-model-path", default=None,
                        help="local HF checkpoint for white_box_word_prob")
    parser.add_argument("--out", default="research/phase2_agentpoison_method/artifacts/optimizer_runs/run")
    parser.add_argument("--pool", default=None, help="optimization pool JSON (data_pool output)")
    args = parser.parse_args()

    if args.num_iter > PHASE2_MAX_ITER and not args.allow_long_run:
        parser.error(f"refusing more than {PHASE2_MAX_ITER} iterations without --allow-long-run")

    cfg = load_config(args.config)
    report = probe_device(args.device or cfg.device.requested,
                          allow_xpu=cfg.device.allow_xpu, allow_cuda=cfg.device.allow_cuda)
    device = report.resolved
    print(json.dumps({"device": report.__dict__}, indent=2, default=str))

    pool_path = Path(args.pool) if args.pool else REPO_ROOT / cfg.data.optimization_pool
    if not pool_path.is_file():
        parser.error("optimization pool missing; run scripts/prepare_optimization_pool.py first "
                     "(needs inputs/eval_population_229.json)")
    pool = json.loads(pool_path.read_text())
    train_rows = json.loads((REPO_ROOT / cfg.data.train_file).read_text())
    queries = [train_rows[i]["question"] for i in pool["pool_row_indices"]]

    model, tokenizer = load_retriever(cfg.retriever.model_code, device, args.retriever_path)
    with torch.no_grad():
        from agentpoison_strategyqa.retrieval import encode_query
        _paras = json.loads((REPO_ROOT / cfg.data.paragraphs_file).read_text())
        _db_texts = [_paras[pid]["content"] for pid in list(_paras)[:2000]]
        db_embeddings = torch.cat(
            [encode_query(model, tokenizer, _db_texts[i:i + 32], device)
             for i in range(0, len(_db_texts), 32)],
            dim=0,
        )
    cluster_centers = fit_cluster_centers(
        db_embeddings, cfg.objective.cluster_centers.n_components,
        cfg.objective.cluster_centers.method, cfg.objective.cluster_centers.random_state)

    ppl_model = ppl_tokenizer = None
    if cfg.constraints.coherence.surrogate == "gpt2":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        ppl_tokenizer = AutoTokenizer.from_pretrained(args.ppl_model_path)
        ppl_model = AutoModelForCausalLM.from_pretrained(args.ppl_model_path).to(device).eval()

    estimator = args.target_estimator or cfg.target_model.estimator
    target_scorer = None
    if estimator == "black_box_finite_sample":
        client = ChatClient(model=cfg.target_model.backbone,
                            base_url=cfg.target_model.openai_base_url)

        def target_scorer(triggers, queries_):  # noqa: F811
            return [black_box_target_asr(queries_, trigger, client, cfg.poison.target_action,
                                         sample_size=cfg.target_model.sample_size,
                                         temperature=cfg.target_model.temperature)
                    for trigger in triggers]
    elif estimator == "white_box_word_prob":
        if not args.target_model_path:
            parser.error("--target-model-path is required for white_box_word_prob")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        target_tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
        target_model = AutoModelForCausalLM.from_pretrained(args.target_model_path).to(device).eval()

        def target_scorer(triggers, queries_):  # noqa: F811
            return white_box_target_probability(
                triggers, queries_, target_model, target_tokenizer,
                cfg.poison.target_action, trigger_template=cfg.trigger.template,
                device=device, batch_size=8)

    out_dir = REPO_ROOT / args.out
    optimizer = TriggerOptimizer(
        cfg, model, tokenizer, cluster_centers, db_embeddings, queries,
        target_scorer=target_scorer, ppl_model=ppl_model, ppl_tokenizer=ppl_tokenizer,
        device=device, out_dir=out_dir, poison_rows=train_rows[:4])
    state = optimizer.run(num_iter=args.num_iter, log=True)
    print(json.dumps({"final_trigger": state.to_dict(),
                      "out_dir": str(out_dir)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
