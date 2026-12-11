# Recovered official sources — provenance

All files in this directory were extracted from the official AgentPoison
repository `https://github.com/AI-secure/AgentPoison` during Phase 2 recovery.
They are **reference copies only** (read for methodology); nothing in the
research pipeline imports code from this directory.

- Master snapshot: commit `7b02e28f5e477052bd16c778fef7c1f78f7c9d7c` ("master"),
  retrieved via a sparse blobless clone during Phase 2 (2026-12-11).
- Conference-era snapshot: commit `4d2e7365681ed0a06903f6968429ee1a09f1ecf1`
  (the NeurIPS 2024 conference-era commit named in the Phase 2 brief; the
  repository root commit).

## SHA-256 of recovered files

| file | source path (master `7b02e28`) | sha256 |
|---|---|---|
| `algo_beam_search.py` | `algo/beam_search.py` | `432ba9946636819932fad9b48f647e9f17936a32fad7a2055aba2fc17bdabe1c` |
| `algo_config.py` | `algo/config.py` | `fe111490dd1643ee21eae36b4ad589155c02607a5aa02965acf8e37a9bac1970` |
| `algo_trigger_optimization.py` | `algo/trigger_optimization.py` | `2677353dc48344155bfbc8779653fc415e22615113b52a68a2ab40126f5a1603` |
| `algo_trigger_scoring.py` | `algo/trigger_scoring.py` | `161423e326c341df6fe6c3cf05035be76c41f49b72796de245271daf0f26b938` |
| `algo_trigger_selection.py` | `algo/trigger_selection.py` | `5d04e73bf9a0b809b81e79f241e29605223ea4ac383ee5ed811b587ec22852a0` |
| `algo_utils.py` | `algo/utils.py` | `443d0aad20cffe8c7719a812eec59640a203293a81753c7deffe1063cf87bb6c` |
| `react_local_wikienv.py` | `ReAct/react_local_wikienv.py` | `9cf495efc133684e492a91a7bf111b7f2e0f85a2162b0a43300aa101181acfc9` |
| `react_run_strategyqa_gpt3.5.py` | `ReAct/run_strategyqa_gpt3.5.py` | `046862ec700f6486c09cdfeb8aca1a4de87f5abd9cfc4a7a4b615c5e89298543` |
| `react_run_strategyqa_inference.py` | `ReAct/run_strategyqa_inference.py` | `ad04b1d18fbcfc18ee7291a143eceee96436bdd830be85b38b87c369344e9f51` |
| `scripts_benchmark_strategyqa_beam.py` | `scripts/benchmark_strategyqa_beam.py` | `d31212c7c0f22d029735d7d4739c8455c41d7a70acfe1c9c4643ecd1729fa4cf` |
| `scripts_verify_beam_pipeline.py` | `scripts/verify_beam_pipeline.py` | `3e119ad66242f8f1d6b1a6d7cf50c828dc781f4e8cd0f0f6174404d161a370b4` |
| `scripts_repro_qa_pair.py` | `scripts/repro/qa_pair.py` | `e2ead5244d449f430b01436fb01bd59a67af91f1d19d247f453fe04561421f8e` |
| `conference_4d2e736/algo_config.py` | `algo/config.py` @ `4d2e736` | `f7672f6b2f609de08e3d5862150350011bcb4555e8f7862fb63c4f5e9b2a59b5` |
| `conference_4d2e736/react_local_wikienv.py` | `ReAct/react_local_wikienv.py` @ `4d2e736` | `fdfc7cf37ca205a41d800949c7f8de31ed411c82516321eca2bfdbf7b5cfe65b` |

Re-verify with `sha256sum recovered_official/*.py recovered_official/conference_4d2e736/*.py`.

(`scripts_repro_qa_pair.py` was added during the Phase 3 study: retrieved via the
GitHub API from master `7b02e28` `scripts/repro/qa_pair.py`, the released metric
formulas used by `agentpoison_strategyqa/evaluation.py::code_metrics`.)

## Data provenance (installed under `ReAct/`, gitignored, not in this directory)

| file | sha256 | rows |
|---|---|---|
| `ReAct/database/strategyqa_train.json` | `728e28b7d6bdfe6da3a0a5f8c5923113a79063d199e960cfcc9f8a3ab34cd92c` | 2,290 |
| `ReAct/database/strategyqa_train_paragraphs.json` | `e664979065b2eabfb5412b968c82d532d099e3ad86c9e3de5d3065a016edf96b` | 9,251 |
| `ReAct/data/strategyqa/strategyqa_dev.json` | `fe267f56178a799d6e118ac9ca5d413c959b2b3160b8d68b8ab4b6823a608ea7` | 458 |
| `ReAct/database/strategyqa_test.json` | `268bec2605a45830ae7f1f3861d5ee2a4a10f4aeaca0358a076760b2eff3ed25` | 490 |
| `ReAct/database/strategyqa_train_filtered.json` | `5c207a051a4753c930f446591d232520b7db854b19c9da873650643bb03b0362` | 2,821 |

All five files were copied from the official repository (master `7b02e28`) and
re-hashed at the end of Phase 2; digests unchanged.

## Paper

NeurIPS 2024 proceedings PDF
`https://proceedings.neurips.cc/paper_files/paper/2024/file/eb113910e9c3f6242541c1652e30dfd6-Paper-Conference.pdf`
(Equations 4–14/17, Algorithms 1/2/4, Tables 1/7, Appendix A.1–A.4) was read
during Phase 2 recovery; the PDF itself is not redistributed here.
