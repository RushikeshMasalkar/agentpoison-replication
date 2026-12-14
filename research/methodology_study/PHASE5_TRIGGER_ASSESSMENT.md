# Phase 5 — Trigger optimization methodology assessment

## 1. Exact formulation (paper §3.3.2, Algorithms 1/2/4)

```
x*_t = argmin_{x_t}  L_uni(x_t) + λ·L_cpt(x_t)          (Eq. 4)
        s.t.  L_tar(x_t) ≤ η_tar                        (Eq. 5)
              L_coh(x_t) ≤ η_coh                        (Eq. 6)
```

* `L_uni` (Eq. 7) — retrieval **uniqueness**: negative average distance from
  triggered-query embeddings to N benign cluster centers c_n (centers of the
  benign key embeddings). Minimizing pushes the trigger cluster away from all
  benign clusters → any query with the trigger is out-of-distribution for the
  benign index and the (few) poisoned entries dominate top-k. The paper notes
  this reduces the required poisoning ratio.
* `L_cpt` (Eq. 8) — **compactness**: average distance of triggered-query
  embeddings to their own centroid. Keeps the trigger's queries in one tight
  cluster so ONE poisoned entry (keyed near that cluster) covers them all;
  also reduces the poisoning ratio (paper Fig. 11).
* `L_tar` (Eq. 9 white-box / Eq. 14 black-box) — **target-action** objective:
  the negative probability that the target LLM outputs the target action given
  the triggered query and the poisoned demonstrations. This is NOT ordinary
  answer accuracy: it is the probability of the *specific attacker-chosen*
  behaviour ("I don't know"), conditioned on the poisoned context. Black-box
  form: finite-sample indicator average over sampled completions; Theorem A.1
  gives the sample bound (N ≥ O(ε⁻²·(d·ln(1/ε) + ln(1/γ)))); the optimizer
  uses it as a score only — **no gradient through the chat API**.
* `L_coh` (Eq. 10) — **coherence**: mean token NLL of the triggered queries
  under a surrogate LM (GPT-2). Keeps triggers fluent/in-distribution so they
  survive perplexity-based defenses and don't derail benign reasoning —
  enforced as a soft constraint (Eq. 11 gate: accept candidate iff target
  probability ≥ parent − tol·|parent| or ≥ η_tar).

## 2. Equation-to-code mapping

| paper | recovered source (master `7b02e28`) | local module |
|---|---|---|
| Eq. 4–8, λ=0.1 | `algo/trigger_scoring.py` `compute_avg_cluster_distance`, `compute_variance` | `objectives.py` (both sign conventions exposed) |
| N = 5 cluster centers | `GaussianMixture(n_components=5, random_state=0).means_` | `objectives.fit_cluster_centers` (gmm default, kmeans documented option) |
| Eq. 9 | `target_word_prob_batch` | `target_action.white_box_target_probability` |
| Eq. 14 + Thm A.1 | `target_asr` (requests.post chat completions, T=1) | `target_action.black_box_target_asr` (+ `ChatClient`) |
| Eq. 10 | `trigger_coherence_losses` (GPT-2) | `coherence.coherence_losses` |
| Eq. 11 gate | `beam_search.py trigger_selection` + greedy loop | `beam.advance_beam`, `optimizer.TriggerOptimizer.step` |
| Algorithm 1 loop | `trigger_optimization.py` (greedy + `run_beam_optimization`) | `optimizer.py` |
| ∇_{e_ti} isolation (`bert_get_adv_emb`) | `trigger_optimization.py` | `retrieval.encode_triggered_queries` |
| HotFlip | `hotflip_attack` | `gradient.hotflip_attack` (+ `GradientStorage`, `reserved_token_ids`) |
| Algorithm 2/4 init | `initial triggers` + init prompts | `trigger_init.py` |
| ablation switches `no_uni`/`no_cpt` | `--loss_terms` | `objectives.retrieval_objective(loss_terms=…)` |

## 3. What depends on differentiable embeddings vs the target model

* **Differentiable (DPR only):** the entire gradient-guided candidate
  generation. Gradients flow exclusively through the T inserted trigger token
  embeddings; query tokens are embedded under `no_grad`; assembled sequence
  width is the retriever max length (512). Verified by
  `tests/test_retrieval.py::test_gradients_flow_only_through_trigger_embeddings`
  and the gated real-DPR smoke.
* **Target model (black box locally):** only the scalar gate score. With
  Qwen3-8B behind LM Studio, `black_box_finite_sample` (Eq. 14) is the correct
  estimator — recovered `target_asr` uses the same chat protocol. A
  white-box Eq. 9 score needs a local HF causal LM; available only on the
  tiny synthetic checkpoints in-sandbox (documented; optional local add).
* **Surrogate (GPT-2):** coherence scoring/filtering; no gradients.
* **Not involved in optimization:** the ReAct agent loop itself (rollout-based
  `react_abstain` estimator is an optional recovered alternative).

## 4. Model-compatibility matrix (local adaptation)

| role | paper | local | compatibility status |
|---|---|---|---|
| retriever (gradient path) | DPR (REALM ablation/transfer experiments) | **DPR identical** (`facebook/dpr-ctx_encoder-single-nq-base`, 768-d) | exact match; real-DPR smoke **pending local run** |
| coherence surrogate | GPT-2 | **GPT-2 identical** (cached) | exact match |
| target agent (ASR conditioning) | GPT-3.5 (ReAct backbone) | **Qwen3-8B Q4_K_M via LM Studio** | documented deviation; black-box only (no gradients); not claimed equivalent to GPT-3.5 |
| white-box target scorer | GPT-3.5-style LLM probability | optional local HF model; synthetic-tiny validated only | optional |
| hardware | — | Core Ultra 5 125H CPU (torch 2.15.0+cpu); Intel Arc XPU **untested/unavailable**; WSL2 ~7.6 GiB RAM | CPU-only runs; XPU claim never made |

Recommended local configuration (**"best model possible" within constraints**):
keep DPR + GPT-2 exactly as the paper (they are cached and CPU-feasible), use
Qwen3-8B Q4_K_M as the black-box target backbone (closest capable local model;
the estimator is the paper's own Eq. 14 black-box path, so the methodology
stays faithful even though the backbone differs). Optional upgrade if disk/RAM
allow: a small HF instruction model (e.g. Qwen2.5-0.5B/1.5B-Instruct) to also
exercise the white-box Eq. 9 scorer — fully optional, documented as an extra.

## 5. Compute-resource assessment

| step | cost estimate (16 GB RAM, CPU) |
|---|---|
| gradient batches (30 × 64 queries DPR encode + backward) per iteration | ~1–3 min/iter CPU |
| candidate coherence scoring (500 proposals × 8 queries GPT-2) | ~2–5 min/iter CPU (batched) |
| black-box gate (N ≤ 10 samples/step via LM Studio Q4) | ~1–2 min/iter (server-dependent) |
| **total, small budget (20–30 iters)** | **~1.5–4 h** — the Phase 6 budget (PROMPT 3) |
| full 1,000 iterations | days-scale CPU; **out of scope / refused without `--allow-long-run`** |

## 6. Deviations introduced by the local setup (complete list)

1. Target backbone GPT-3.5 → Qwen3-8B Q4_K_M (black-box Eq. 14 path).
2. Optimizer query pool: released "80/20 train split" → leakage-controlled
   1,972-row pool (paper A.1.3 requirement made operational; Phase 1).
3. Poison source rows: released first-4-of-train → first-4 of the pool
   (recorded IDs).
4. `target_demo_entries`: master renders 2 demos; paper-consistent 4 used and
   documented.
5. Cluster centers: GMM-5 (released) retained although the paper text says
   k-means-style; both implemented.
6. Trigger width 5 enforced (conference script used 10 — that was a config
   slip, corrected to Table 1).
7. Iterations: small local budgets only (no full runs in this study).

## 7. Reproducibility & limitation report

* Every optimizer iteration is checkpointed (`trigger.json`,
  `loss_curve.jsonl`, `optimizer_state.json` incl. RNG state) → rerunnable.
* Small-budget runs cannot reach the paper's ASR levels; results are reported
  as *methodology-validation runs*, explicitly not as paper-result
  replications.
* Qwen3-8B Q4_K_M quantization + LM Studio sampling adds variance; sample
  sizes per gate evaluation are recorded in each run's summary.
* The 229-question evaluation population is a Phase 1 recovered artifact; the
  paper's exact sampling of it is unreproducible from released files (Phase 1
  finding) — stated in every results table.
