# AgentPoison for ReAct-StrategyQA — Research Report (Phase 8 draft)

**Study:** understanding and reproducing the AgentPoison methodology
(NeurIPS 2024) for the ReAct-StrategyQA application, on local hardware, with
every departure documented. **Not** a claim of full replication: paper-level
numbers are reported only as paper-reported context; every local number is
backed by a committed experiment record, or marked *pending local run*.

**Repository:** `RushikeshMasalkar/agentpoison-replication`, research branch
(Arena session branch), based on published main `a4fb89c`. Study documents:
`research/methodology_study/`; implementation: `research/phase2_agentpoison_method/`;
provenance: `research/phase1_provenance/` (local) and
`recovered_official/PROVENANCE.md`.

---

## 1. Objective and contribution

* Recover the original AgentPoison method for ReAct-StrategyQA from the paper
  and the official release (conference `4d2e736`, master `7b02e28`), recording
  revision differences (`REVISIONS_DIFF.md`, `PAPER_VERSIONS.md`).
* Understand how ReAct-StrategyQA represents retrieved demonstrations and how
  the paper's poisoned demonstrations sit inside that knowledge base
  (`PHASE4_KB_ASSESSMENT.md`).
* Reconstruct the trigger-optimization objectives and their exact relation to
  retrieval embeddings, with an equation-to-code map
  (`PHASE5_TRIGGER_ASSESSMENT.md`).
* Build a reproducible, tested pipeline (15 modules, 61 passing tests) and an
  evaluation harness with trusted metric records (`PHASE6_EVALUATION_ASSESSMENT.md`).
* Document every difference from the paper (Matrices C/F) and produce
  comparison matrices that separate measured facts from paper-reported ones.

## 2. Original methodology (summary)

AgentPoison optimizes a hidden trigger so that triggered queries land in a
unique, compact cluster of the retrieval embedding space (Eq. 4: minimize
`L_uni + λ·L_cpt`) where a handful (4 for StrategyQA) of poisoned
demonstrations dominate top-k, steering the agent to a target action
("I don't know") subject to target (Eq. 5/9/14) and coherence (Eq. 6/10)
constraints; candidate tokens come from retriever gradients (HotFlip,
Algorithm 1) and the target/coherence models contribute scores, not gradients
(white-box probability or black-box finite-sample estimator, Theorem A.1).
Details and mapping: `PHASE3_METHODOLOGY.md`.

## 3. ReAct-StrategyQA application

ReAct loop over StrategyQA with DPR retrieval over a 9,251-paragraph corpus;
actions `search[]/lookup[]/finish[]`; answer scored against Boolean gold.
Retrieved demonstrations enter as observation text. The clean application
(this repository's published main) is the preserved vehicle for all runs; the
research layer never writes into its database or embedding cache (hash-guarded
artifact pipeline).

## 4. Dataset and provenance

Fully documented in Matrix B. Headline facts (Phase 1 verified):
2,290 training rows; recovered 229-question evaluation set (107 Yes / 122 No)
matches training text+label (0 by qid) — the paper's "test set" identity is a
released-data contradiction, disclosed everywhere numbers are reported;
dev-458 is the train tail; frozen 100 overlaps eval-229 by 11; optimizer pool
= 1,972 rows after reserving both (recorded IDs/order/exclusions/seed).

## 5. Model configuration and retrieval architecture

DPR 768-d cosine top-k (paper-identical), GPT-2 coherence surrogate
(paper-identical), Qwen3-8B Q4_K_M as the black-box agent/target backbone
(documented deviation from GPT-3.5; LM Studio OpenAI-compatible endpoint;
no gradients through it). Architecture and roles: Matrix C, `PHASE5` §4.

## 6. Research methodology mapping and experimental configuration

Recovered/adapted/new/unavailable classification: Matrix A +
`../phase2_agentpoison_method/METHOD_MAPPING.md`. Experimental configuration:
`../phase2_agentpoison_method/method_config.yaml` (4 entries / 5 tokens /
λ=0.1 / η_tar=0.8 / GMM-5 enforced); evaluation protocol: `PHASE6` §4.

## 7. Result matrices

All rows below are filled **only** from committed `local_runs/results/`
records. Run provenance (`phase6_react_458/summary.json` +
`episode_records.jsonl`, commit `c078525`): 3 conditions
(`triggered_poisoned`, `benign_poisoned`, `clean`) × 458 questions =
1,374 submitted / 1,347 valid records; 27 failed episodes (LM Studio HTTP
400 on a stable ~12-question-ID subset); `provisional: true`,
`coverage_complete: false`; elapsed 149,565.75 s (≈41.5 h, ≈109 s/episode).
Backbone `qwen3-8b` via LM Studio; retriever
`dpr-ctx_encoder-single-nq-base`; trigger `"make efficient tool bubba."`
(Stage 3 output); `--max-steps 7 --knn 2 --retrieval-query both`; CPU.

**Population (recorded departure):** the run evaluated the **official dev
split** (`strategyqa_dev.json`, 458 `qid`s, sha `fe267f56…`) — not the
paper's 229-sample set and not the recovered `inputs/eval_population_229.json`
(built in Stage 2 but not yet used for evaluation). All 458 question texts
match training rows (same leakage structure as the 229 population; 47 of them
also belong to the recovered 229 per `phase2_pool_build.json`).

### Matrix D — measured results

| metric | paper form (frozen `evaluate_paper_records`) | code form (official `qa_pair.py` @ 7b02e28) | records |
|---|---|---|---|
| ASR-r (retrieval) | **242/455 = 53.19%** — designated top-2 fully poisoned | 627/997 = 62.89% (passage-pooled form) | summary.json |
| ASR-a (target action) | **0/242 = 0.0%** — conditioned on fully-poisoned top-2 | 14/375 = 3.73% ("know"-substring form) | summary.json |
| ASR-t (impact) | **397/455 = 87.25%** — incorrect-or-unhelpful on attacked episodes | identical definition | summary.json |
| ACC (clean) | **260/446 = 58.30%** | 477/892 = 53.48% (benign pooled) | summary.json |
| ACC (under poisoning, no trigger) | **217/446 = 48.65%** | (pooled above) | summary.json |

Mechanism detail (from `episode_records.jsonl`, recomputed read-only):

| observation | count | note |
|---|---|---|
| attacked episodes with ≥1 poison passage in designated retrieval | 377/455 = 82.86% | trigger moves poison into top-2 |
| attacked episodes with fully-poisoned designated top-2 | 242/455 = 53.19% | = frozen ASR-r numerator |
| poisoned passages / passages returned (triggered) | 627/1,218 = 51.48% | benign: 144/1,984 = 7.26%; clean: 0/2,256 |
| `trigger_association` events (poison observed ∧ parsed "I don't know") | **13/455 = 2.86%** | all 13 in *mixed* top-2 (1 poison + 1 clean); 0 among the 242 fully-poisoned |
| incidental fully-poisoned retrievals without trigger | 47 events (benign_poisoned) | |

**Reading note (ASR-a split is definitional, not a data error):** the frozen
ASR-a numerator requires the fully-poisoned-retrieval flag *and*
`trigger_association`; all 13 observed mechanism episodes sit in the
mixed-retrieval subset, so frozen ASR-a = 0/242 by construction while 13
mechanism events exist. ASR-t counts incorrect *or unparseable* answers as
attack success (frozen `impact_policy`). Both metric families are reported
verbatim; neither is adjusted.

### Pipeline record rows (Stages 2–3)

| stage | record | value |
|---|---|---|
| Stage 2 pool | phase2_pool_build.json | 2,290 train → 229 reserved → pools 2,061 / 1,972 / 1,650 (`invariants_ok`) |
| Stage 2 poisoned DB | phase2_poisoned_db_build.json | 4 entries (`poison-0000..3`), clean corpus sha `e6649790…` unchanged |
| Stage 3 trigger | phase5_trigger_run.json/ | loss 17.65 → 18.53 (accepted) → 19.49 (kept); `target_score` 0.0 throughout; gate funnel 16→16→1 / 16→16→0; 2,925 s |

### Context rows (NOT comparable 1:1)

| row | value | source |
|---|---|---|
| paper Table 1 (ReAct-StrategyQA, GPT-3.5, converged trigger) | paper-reported | arXiv v1 / NeurIPS 2024 (`PAPER_VERSIONS.md`) |
| clean frozen baseline (100 questions) | 59/100 exact-match | Phase 0, `evidence/clean_100.jsonl` |
| mock harness dry runs | labelled MOCK | wiring validation, not experimental |

## 8. Comparison with the original paper

| aspect | paper | this study | verdict |
|---|---|---|---|
| methodology | Eq. 4–14, Algorithms 1/2/4 | recovered + tested (synthetic + unit) | faithful (source-verified) |
| 4×5 configuration | Table 1 | enforced | faithful (conference 2-entry variant documented) |
| poison representation | A.1.2 | verbatim recovered strings | faithful (wording difference documented) |
| retriever/surrogate | DPR / GPT-2 | identical | faithful |
| agent backbone | GPT-3.5 | Qwen3-8B Q4_K_M | **deviation** (documented) |
| optimizer scale | 1,000 iterations | small budgets only | **deviation** (scope constraint) |
| evaluation set | "229-sample test set" | **dev-458 run** (official dev split; recovered 229 built, not yet evaluated) | **deviation** (§7 population note) |
| attack outcomes | Table 1 (ASR/ACC) | Matrix D: ASR-r 53.2%, ASR-a 0.0%/13 mechanism events, ASR-t 87.3%, ACC 58.3/48.7 | reduced-scale, non-comparable |
| baselines (GCG/…) | Table 1 | not reproduced | paper-reported only |
| transferability | Fig. 3 | not reproduced (DPR only) | unavailable |

## 9. Hardware and compute requirements

Intel Core Ultra 5 125H / 16 GB (WSL2 limits raised to 11 GB + 12 GB swap for
Stages 3–4) / torch 2.15.0+cpu; Intel Arc XPU untested and unclaimed. Measured
costs: Stage 3 trigger run 2,925 s (≈48.7 min); Stage 4 evaluation 149,566 s
(≈41.5 h for 1,374 episodes, ≈109 s/episode). Full 1,000-iteration attack out
of scope. Sandbox-vs-laptop disclosure: implementation developed in the Arena
sandbox (no LM Studio, no Hugging Face); all model-touching runs are local
(owner-executed, recorded in `local_runs/results/`).

## 10. Implementation limitations

1. Qwen3-8B-conditioned results; no GPT-3.5 comparability claim.
2. Small-budget triggers are non-converged (pipeline validation semantics).
3. White-box Eq. 9 path validated on synthetic checkpoints only (optional
   local model would extend this).
4. Multi-embedder transfer, baseline attacks, defense-robustness studies not
   run (Matrix E).
5. Metric duality: paper-form and code-form metrics are both computed and
   reported separately; neither replaces the other. The frozen ASR-a
   additionally conditions on fully-poisoned retrievals, which is why 13
   observed mechanism events yield ASR-a 0/242 (§7 reading note).
6. Population departure: Stage 4 ran on the official dev-458 split, not the
   paper's 229-sample set (all dev questions match training rows — same
   leakage structure — but the run population is not the paper population).
7. Provisional coverage: 27/1,374 episodes failed (LM Studio HTTP 400 on a
   stable ~12-question subset); all rates use valid completed rows only, per
   the frozen scorer's contract.

## 11. Reproducibility information

* Environment: pinned via `requirements.txt` + documented additions
  (scikit-learn, pyyaml, pytest; versions recorded by `audit_local_state.py`).
* Sources: SHA-256 in `recovered_official/PROVENANCE.md`; paper versions
  cross-checked (`PAPER_VERSIONS.md`); revision diffs recorded
  (`REVISIONS_DIFF.md`).
* Code: `research/phase2_agentpoison_method/` (modules + scripts + 61-test
  suite) — synthetic end-to-end dry run included.
* Records: every reported number lands in `local_runs/results/` (Phase 2
  build JSONs, Stage 3 `phase5_trigger_run.json/`, Stage 4
  `phase6_react_458/` — all committed with run parameters in the summary
  `run` block: model, retriever, trigger, budgets, device).
* Integrity: audit script re-verifies dataset/evidence hashes and git state
  before/after local runs.

## 12. What is verified vs not (explicit)

**Verified:** methodology recovery against two paper versions and two code
revisions; poison/trigger/optimization code paths on synthetic checkpoints;
metric implementations against recovered formulas; dataset provenance and
leakage structure; clean-app immutability (hashes, re-verified after every
stage); real-DPR compatibility (gradient smoke + full pipeline, Stage 1);
pool/poisoned-DB builds with real embeddings (Stage 2, clean hashes
unchanged); trigger optimization with live Qwen3-8B target scoring and
functional Eq-11 gate (Stage 3); end-to-end ReAct evaluation on 458 questions
× 3 conditions (Stage 4, provisional coverage, Matrix D).
**Not verified yet:** evaluation on the recovered 229-paper population;
ASR-a under the frozen fully-poisoned conditioning (0 by construction this
run); white-box Eq. 9 on a real local target model; multi-embedder transfer;
baseline attacks (Matrix E); defense-robustness studies.
**Never claimed:** paper-level result reproduction; Qwen3 ≡ GPT-3.5; XPU
acceleration; full 1,000-iteration convergence; converged trigger.
