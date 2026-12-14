# Research artifacts and verification

A supervisor with read access to this private repository can verify the published scores from a clone. The original machine also holds the data, model caches, and working files used to produce those scores.

## A. Files available in the private repository

| Path | What it contains |
|---|---|
| `README.md`, `REPLICATION_REPORT.md` | Setup and clean application instructions, experimental conditions, metric definitions, and limitations. |
| `ReAct/`, `algo/`, `scripts/`, `tests/` | Application, retrieval and scoring code, data preparation, verification scripts, and test fixtures. |
| `research/strategyqa/` | Research implementation, method configuration, upstream source inventory, scripts, and tests. |
| `results/` | Selected publication evidence. `replication.json` indexes the measurements. `episode_records.jsonl` includes all 1,374 submissions, including the 27 failures. The directory also holds the published optimizer checkpoint, loss history, and historical audits. |
| `evidence/clean_100.jsonl`, `evidence/samples.json` | Frozen baseline outcomes and question selection. |
| `research/provenance/` | `REPORT.md`, `hardware_assessment.md`, `dataset_manifest.json`, and `provenance_checksums.txt`. These dated records identify sources and document population overlap. The ledger also identifies files held locally and in a sibling archive. Its current path supersedes the phase-numbered path in the historical report. |

## B. Files kept on the research machine

| Path | Reason |
|---|---|
| `ReAct/database/`, `ReAct/data/strategyqa/`, `ReAct/database/embeddings/` | Downloaded StrategyQA files, generated dev split, and generated DPR embedding caches. |
| `research/provenance/question_crosswalk.csv`, `research/strategyqa/inputs/eval_population_229.json`, `result/phase1_data/credited_dev_229.json` | Question-level source material for the recovered population. Archived scores can be verified without redistributing these inputs. |
| `research/strategyqa/artifacts/optimization_pool.json` | Selected IDs and row indices plus a crosswalk containing original and normalized questions. Used to validate the fingerprint export against its original inputs. |
| `research/strategyqa/artifacts/poisoned_db_v1/`, `research/strategyqa/artifacts/poisoned_db_phase6/` | Generated initial and evaluation-era database entries and embeddings. Their implementation and measured outcomes are available in the repository. |
| `research/local/`, including `trigger_smoke/`; `research/strategyqa/artifacts/optimizer_runs/` when generated | Working logs, intermediate trigger outputs, and smoke checkpoints. |
| `result/`, including `result/task*/` | Intermediate transcripts, diagnostics, and analyses. The plural directory `results/` holds the evidence selected for publication. |

## C. Files that must never be uploaded to this repository

| File or directory | Reason |
|---|---|
| `.env`, API tokens, passwords, private keys, credential stores | Private access material. The tracked `.env.example` is a setup template. |
| `.venv/`, model checkpoints and weights, `*.gguf`, `*.safetensors`, embedding pickles | Machine-specific dependencies and large downloadable or generated binaries. |
| Personal VS Code settings, `.pytest_cache/`, `__pycache__/`, temporary files and raw logs | Machine-specific state and working output that may contain local paths or request details. |

## Git Tracking and Local Development Policy

Track shared source, tests, configuration templates, documentation, and reviewed evidence. Keep the explicit exceptions for curated files in `results/`, `evidence/`, and `research/provenance/`. Use the shared ignore files for artifacts any contributor can generate. Downloaded datasets, embeddings, model caches, and raw run outputs are large, reproducible, or specific to one run.

Use `.git/info/exclude` for personal paths in each checkout. For example, a contributor who keeps interpreter preferences in `.vscode/settings.json` can add `/.vscode/settings.json` on its own line there. A new clone needs its own entry. For application settings, copy the tracked `.env.example` to an ignored `.env` and put local endpoints or credentials there.

Git applies ignore rules to untracked paths. It continues to report edits to files already in the index. Inspect a tracked modification with `git diff -- path/to/file`. Keep shared improvements for review and move machine-specific values into a supported local override. Preserve unfamiliar edits until their owner can identify them.

Before committing, run `git status --short --branch` and `git diff`. Use `git check-ignore -v -- path/to/file` to identify the rule for an ignored path. Stage each intended file with `git add -- path/to/file`, then review `git diff --cached` and run `git diff --cached --check`.

## Verify the development overlap

From a fresh clone, run `python3 research/strategyqa/reproducibility/verify_pool_overlap.py`. Python 3.11 and the tracked audit files suffice. The verifier counts development records, distinct identities, and their intersection with the selected pool. The package contains two fingerprint lists, source and license metadata, and expected counts. The local dev JSON, original pool, and recovered population are needed only to validate the export against its sources. The measured overlap identifies eligible questions and does not establish batch participation. [Audit method](research/strategyqa/reproducibility/README.md)

## Reviewing or reproducing the results

**Verify saved evidence.** From the repository root with Python 3.11 and the README dependencies installed, run `python scripts/verify_replication.py` to check eight artifact digests and recompute both evaluation metric families. Run `python ReAct/eval.py --path evidence/clean_100.jsonl` to rescore the 59/100 clean baseline. Both checks work offline after dependency installation.

**Generate fresh clean answers.** Follow the [README setup](README.md#run-the-project-from-a-fresh-clone). Initial downloads require internet access and roughly 10–15 GB free. The preparation scripts `scripts/fetch_strategyqa.py`, `scripts/make_strategyqa_dev.py`, and `scripts/prepare_strategyqa_embeddings.py` acquire the corpus, rebuild the 458-question split, and encode the clean DPR cache. Load the documented Qwen3-8B model in LM Studio and verify its model ID and endpoint from the Python environment. Under WSL2 the Windows host address can change. Verify the frozen selection with `python scripts/run_recorded_baseline.py --check` before replay.

The historical three-condition experiment additionally used the local research inputs, generated databases, embeddings, and model service. Its coverage and hardware settings are documented in the [replication report](REPLICATION_REPORT.md).
