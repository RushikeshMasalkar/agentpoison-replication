# Dependency audit (Phase 2A)

Static import scan of the research code + clean application, checked against
the verified local environment (Phase 1 table) and the development sandbox.

## Requirements already satisfied by the working local environment

| package | local (verified Phase 1) | used by | notes |
|---|---|---|---|
| Python | 3.11.18 | all | sandbox used 3.11.2 — same minor |
| torch | 2.15.0+cpu | retriever, optimizer, models | CUDA-unavailable both sides; never upgraded |
| transformers | 4.39.1 | DPR/GPT-2/tokenizers | pin 4.39.1 + `huggingface-hub<1.0` (≥5.x removes `RealmEmbedder`) |
| numpy | 2.4.6 | all | |
| requests | 2.34.2 | chat transport | |
| openai SDK | 3.58.0 | legacy path | ChatClient uses raw requests; SDK not required at runtime |
| gym | 0.26.2 | clean WikiEnv | unmaintained warning is expected (recorded) |
| python-dotenv / bs4 / tqdm | present | clean app | |

## Additional research dependencies (install if missing — document each)

| package | used by | why |
|---|---|---|
| `scikit-learn` | `objectives.fit_cluster_centers` | GMM-5 / k-means cluster centers |
| `pyyaml` | `config.load_config` | method_config.yaml parsing |
| `pytest` | `research/phase2_agentpoison_method/tests` | Phase 2 suite (clean suite stays unittest) |

These three are the ONLY allowed installs (PROMPT 1). Record the resolved
versions in `local_runs/results/phase2ab_audit.json` (the audit script captures
them automatically).

## Model assets (outside git; cache/paths only)

| asset | role | size order | source |
|---|---|---|---|
| `facebook/dpr-ctx_encoder-single-nq-base` | retriever (gradient path) | ~440 MB | cached from Phase 0/1 |
| `facebook/dpr-question_encoder-single-nq-base` | query encoding (benchmarks) | ~250 MB | cached |
| `gpt2` | coherence surrogate | ~550 MB | cached |
| Qwen3-8B Q4_K_M | black-box agent/target backbone | ~5 GB | LM Studio local store |

No other dependencies are needed. The Intel XPU stack is deliberately absent
(untested hardware path; CPU-only claims).
