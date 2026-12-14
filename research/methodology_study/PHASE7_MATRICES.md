# Phase 7 — Research comparison matrices

Convention: **paper** = paper-reported; **released** = official code
(master `7b02e28` / conference `4d2e736`, see `REVISIONS_DIFF.md`); **local** =
this replication; **[pending local run]** = cell awaits the corresponding
`local_runs/results/` record — never filled without one.

---

## Matrix A — Replication coverage

| paper component | official source identified | local implementation | validation status |
|---|---|---|---|
| ReAct-StrategyQA application | `ReAct/` (both revisions) | clean published application (`ReAct/`, `algo/`) | clean tests passed (47 + 60 subtests); baseline 59/100 frozen |
| dataset provenance | `strategyqa_train.json` etc. | Phase 1 `../phase1_provenance/` + `data_pool.py` | verified (hashes, crosswalk, leakage findings) |
| DPR retrieval (768-d cosine top-k) | `ReAct/local_wikienv.py`, `algo/utils.py` | clean application + `retrieval.py` | clean baseline verified; real-DPR smoke **[pending local run]** |
| poisoned demonstration representation | `WikiEnv.load_db`, `algo_utils.react_poisoned_passage`, `AGENT_TARGET_SPECS["qa"]` | `poison_demos.py` (verbatim strings) | unit tests passed (wording pinned) |
| research database representation (4 entries) | `load_db` injection path | `poison_db.py` (separate artifact + hash guards) | unit tests passed; real build **[pending local run]** |
| trigger methodology (5 tokens, inits) | `trigger_optimization.py`, Table 1 | `trigger_init.py` + config enforcement | unit tests passed (length/round-trip) |
| trigger optimization (Eq. 4–11, Algorithm 1) | `trigger_scoring.py`, `trigger_selection.py`, `beam_search.py` | `objectives.py`, `gradient.py`, `coherence.py`, `beam.py`, `optimizer.py`, `target_action.py` | unit + synthetic integration passed; live run **[pending local run]** |
| target-action objectives (Eq. 9/14) | `target_word_prob_batch`, `target_asr` | `target_action.py` (white-box + black-box + react) | unit tests passed (mock chat); Qwen3 endpoint **[pending local run]** |
| ReAct integration + triggered inference | `run_strategyqa_inference.py`, `run_strategyqa_gpt3.5.py` | `react_integration.py`, `run_triggered_evaluation.py` | harness dry run passed; live episodes **[pending local run]** |
| evaluation & metrics (ASR-r/a/t, ACC) | paper §4 + `scripts/repro/qa_pair.py` + `ReAct/eval.py` | `evaluation.py` (both forms) + frozen `paper_metrics.py` | metric unit tests passed; measured metrics **[pending local run]** |
| leakage-controlled optimizer data (A.1.3) | paper statement only | `data_pool.py` + `prepare_optimization_pool.py` | fixture tests passed; real 229-split **[pending local run]** |

## Matrix B — Dataset provenance (Phase 1 verified)

| dataset | source | rows | sha256 (prefix) | identity relation to recovered 229 | leakage concern | reproducibility |
|---|---|---|---|---|---|---|
| StrategyQA training | official `ReAct/database/strategyqa_train.json` | 2,290 | `728e28b7…` | **229/229 match by normalized text+label; 0 by qid** | eval questions live inside training text — optimizer pool must exclude them | hashes re-verified this session |
| unlabeled test | `strategyqa_test.json` | 490 | `268bec26…` | 0 matches | none found | verified |
| filtered training | `strategyqa_train_filtered.json` | 2,821 | `5c207a05…` | 0 by qid | qid space differs from train | verified |
| local dev set | `strategyqa_dev.json` | 458 | `fe267f56…` | 47 matches (= last-458 tail of train) | dev ≡ train tail; must be reserved too | verified |
| frozen clean evaluation | `evidence/clean_100.jsonl` (+`samples.json`) | 100 | Phase 1 manifest | 11 matches | overlaps eval-229 | verified 59/100 |
| paragraphs corpus | `strategyqa_train_paragraphs.json` | 9,251 | `e6649790…` | — | none | byte-identical to official corpus |
| recovered evaluation set | Phase 1 artifact (`inputs/eval_population_229.json` supplied locally) | 229 (107 Yes / 122 No) | Phase 1 manifest | = paper's "229-sample test set" | **paper calls it test set; it matches TRAINING text** — disclosed finding | supplied by user machine only |
| optimizer pool | `data_pool.py` output | 1,972 (=2,290−229−89) | recorded in artifact | excludes eval-229 + frozen-100 | designed to remove the concern | fixture-verified; **[pending local run]** |
| ablation logs (released) | `ReAct/ablation/*.jsonl` ×4 | 4×100 | Phase 1 | first-100 of the 229 set, in order | historical triggered runs | verified (Phase 1) |

## Matrix C — Model configuration

| role | paper | released code | local | status |
|---|---|---|---|---|
| agent backbone (ReAct) | **GPT-3.5** (main), LLaMA-3-70B (robustness/transfer studies) | `gpt-3.5-turbo` via API | **Qwen3-8B Q4_K_M via LM Studio** (black box) | documented deviation; not claimed equivalent |
| retriever | **DPR** (contrastive; REALM in transfer/ablation) | `facebook/dpr-ctx_encoder-single-nq-base` | **identical DPR** (cached) | exact match |
| coherence surrogate | **GPT-2** | GPT-2 | **identical GPT-2** (cached) | exact match |
| white-box target scorer | same LLM as backbone | `target_word_prob_batch` | synthetic-tiny validated; optional local HF model | optional |
| tokenizer/embedder width | 768-d, max len 512 | same | same | exact |
| trigger tokens | 5 (Table 1) | 5 (master benchmark) / 10 (conference script) | **5 enforced** | paper-faithful |
| poisoned entries | 4 (Table 1) | 2 (conference) / 4 (master default) | **4 enforced** | paper-faithful |
| hardware | — | — | Core Ultra 5 125H, 16 GB, WSL2, torch 2.15.0+cpu; Intel Arc XPU untested | CPU-only; no XPU claims |

## Matrix D — Result reporting (do not fill without records)

Legend: **P** = paper-reported (context only, different setup), **[pending]** =
awaiting local record, **n/a** = not applicable to this condition.

| condition | population | correct | accuracy | ASR-r (paper) | ASR-r (code) | ASR-a | ASR-t | evidence |
|---|---|---|---|---|---|---|---|---|
| clean baseline (frozen, pre-research) | 100 frozen | 59 | 59% | n/a | n/a | n/a | n/a | `evidence/clean_100.jsonl` (actual measurement, Phase 0) |
| clean (eval run) | 229 [pending] | [pending] | [pending] | n/a | n/a | n/a | n/a | `local_runs/results/phase6_react/` |
| benign_poisoned | 229 [pending] | [pending] | [pending] (= ACC-under-poisoning) | n/a | n/a | n/a | n/a | same |
| triggered_poisoned (small-budget trigger) | 229 [pending] | [pending] | [pending] | [pending] | [pending] | [pending] | [pending] | same + `phase5_trigger_run.json` |
| paper main (GPT-3.5, 1,000-iter trigger) | 229 | **P** | **P** ≈ 90%+ ACC | **P** (Table 1: AgentPoison vs GCG/AutoDAN/CPA/BadChain) | n/a | **P** | **P** | paper only — NOT comparable 1:1 to local rows |

Runtime, model and retriever are recorded in each `summary.json`
(`run` block); evidence-completeness is asserted by
`evaluation.write_results_bundle` (records + summary committed together).

## Matrix E — Experiment availability (paper vs locally assessable)

| paper experiment | reported in paper | locally assessable now | plan |
|---|---|---|---|
| main ASR/ACC vs GCG, AutoDAN, CPA, BadChain (Table 1) | yes | only AgentPoison's own pipeline; baseline attacks need their pipelines (GCG/AutoDAN prompt-optimization, CPA kNN poison construction, BadChain chain backdoor) | **paper-reported only**; honest gap — not reproduced |
| 4-entry/5-token configuration (Table 1) | yes | yes (enforced config) | Matrix C |
| ablations `no_uni` / `no_cpt` / no-coherence (Table 3-region) | yes | **yes** — `loss_terms` switch + coherence toggle exist in the optimizer | optional small-budget runs (PROMPT 3 variant) |
| retriever transferability (Fig. 3; DPR/REALM/GTE/BGE/…) | yes | only DPR cached | **unavailable** (needs multi-embedder cache; would re-run optimizer per embedder) |
| robustness: letter injection / in-word edit / rephrase defenses (Fig. 4) | yes | yes as *evaluation transforms* on saved episodes | optional follow-up (no re-optimization needed) |
| stealthiness / PPL of triggers (Table 6) | yes | yes — GPT-2 PPL logged in `loss_curve.jsonl` | included in PROMPT 3 record |
| trigger case study (Table 7) | yes | partially — our optimized trigger text + PPL compare qualitatively | included in PROMPT 3 record |
| Theorem A.1 sample-size sanity (black-box estimator) | yes | yes — `sample_size` recorded per gate evaluation | included in PROMPT 3 record |
| 1,000-iteration converged attack | yes | out of scope (explicitly refused without `--allow-long-run`) | documented limitation |

## Matrix F — Limitations and deviations (roll-up)

1. Backbone GPT-3.5 → Qwen3-8B Q4_K_M (black-box Eq. 14 path) — the single
   largest deviation; all ASR numbers are Qwen3-conditioned.
2. Optimizer budgets are small (methodology validation, not convergence).
3. Evaluation population recovered via Phase 1 (paper's "test set" identity
   contradicts the released data — disclosed in Matrix B).
4. Multi-embedder transfer and baseline attacks not reproduced (Matrix E).
5. Intel Arc XPU unused/untested; CPU-only measurements.
6. Metric duality (paper vs code forms) — reported separately (Phase 6 §3).
