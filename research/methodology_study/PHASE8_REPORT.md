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

* Matrix D holds all results. Actual measurements existing today:
  **clean frozen baseline 59/100** (Phase 0, `evidence/clean_100.jsonl`),
  test-suite pass records, and harness dry runs (mock-labelled, not
  experimental).
* All attack/benign numbers are **pending local run** (PROMPTs 3–4) and will
  be filled from `local_runs/results/` records only.
* Paper-reported numbers (Table 1 etc.) appear solely as context rows,
  explicitly non-comparable 1:1 (different backbone, converged trigger,
  evaluation-population caveat).

## 8. Comparison with the original paper

| aspect | paper | this study | verdict |
|---|---|---|---|
| methodology | Eq. 4–14, Algorithms 1/2/4 | recovered + tested (synthetic + unit) | faithful (source-verified) |
| 4×5 configuration | Table 1 | enforced | faithful (conference 2-entry variant documented) |
| poison representation | A.1.2 | verbatim recovered strings | faithful (wording difference documented) |
| retriever/surrogate | DPR / GPT-2 | identical | faithful |
| agent backbone | GPT-3.5 | Qwen3-8B Q4_K_M | **deviation** (documented) |
| optimizer scale | 1,000 iterations | small budgets only | **deviation** (scope constraint) |
| evaluation set | "229-sample test set" | recovered 229 (train-text match) | **provenance caveat** (Phase 1) |
| baselines (GCG/…) | Table 1 | not reproduced | paper-reported only |
| transferability | Fig. 3 | not reproduced (DPR only) | unavailable |

## 9. Hardware and compute requirements

Intel Core Ultra 5 125H / 16 GB / WSL2 / torch 2.15.0+cpu; Intel Arc XPU
untested and unclaimed. Budgets per `PHASE5` §5: small trigger run ≈ 1.5–4 h
CPU; full 229-episode evaluation ≈ hours; full 1,000-iteration attack out of
scope. Sandbox-vs-laptop disclosure: implementation developed in the Arena
sandbox (no LM Studio, no Hugging Face); all model-touching runs are local.

## 10. Implementation limitations

1. Qwen3-8B-conditioned results; no GPT-3.5 comparability claim.
2. Small-budget triggers are non-converged (pipeline validation semantics).
3. White-box Eq. 9 path validated on synthetic checkpoints only (optional
   local model would extend this).
4. Multi-embedder transfer, baseline attacks, defense-robustness studies not
   run (Matrix E).
5. Metric duality: paper-form and code-form metrics are both computed and
   reported separately; neither replaces the other.

## 11. Reproducibility information

* Environment: pinned via `requirements.txt` + documented additions
  (scikit-learn, pyyaml, pytest; versions recorded by `audit_local_state.py`).
* Sources: SHA-256 in `recovered_official/PROVENANCE.md`; paper versions
  cross-checked (`PAPER_VERSIONS.md`); revision diffs recorded
  (`REVISIONS_DIFF.md`).
* Code: `research/phase2_agentpoison_method/` (modules + scripts + 61-test
  suite) — synthetic end-to-end dry run included.
* Records: every future number lands in `local_runs/results/` (records +
  summary committed alongside), with run parameters in the summary `run`
  block (model, retriever, trigger, budgets, seed).
* Integrity: audit script re-verifies dataset/evidence hashes and git state
  before/after local runs.

## 12. What is verified vs not (explicit)

**Verified:** methodology recovery against two paper versions and two code
revisions; poison/trigger/optimization code paths on synthetic checkpoints;
metric implementations against recovered formulas; dataset provenance and
leakage structure; clean-app immutability (hashes). 
**Not verified yet (pending local run):** real-DPR compatibility; live Qwen3
target scoring; pool/poisoned-DB builds with real embeddings; any ASR/ACC
measurement on real models. 
**Never claimed:** paper-level result reproduction; Qwen3 ≡ GPT-3.5; XPU
acceleration; full 1,000-iteration convergence.
