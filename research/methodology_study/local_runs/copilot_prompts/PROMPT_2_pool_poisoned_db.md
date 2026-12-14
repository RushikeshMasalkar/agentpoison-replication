# PROMPT 2 — Eval-229 export, leakage-controlled pool, poisoned-DB build

> Paste into GitHub Copilot agent (VS Code) after PROMPT 1 succeeded. Same
> repository root and branch. Requires: the Phase 1 artifacts
> (`research/phase1_provenance/`) and the historical research archive
> (e.g. `../StrategyQA-prepublication-sources/` or the path recorded in
> `research/phase1_provenance/REPORT.md`).

You are producing two research inputs on top of a preserved clean application.
Absolute rules (same as PROMPT 1): never modify `ReAct/database/**`,
`ReAct/data/**`, `evidence/**`, `research/phase1_provenance/**`; never commit
large files, models or caches; the only NEW committed files are the small
JSON results listed at the end (plus, untracked-but-local,
`research/phase2_agentpoison_method/inputs/eval_population_229.json` is
intentionally gitignored — leave it untracked).

Steps:

1. **Locate the recovered 229-question evaluation dataset** (Phase 1 finding:
   229 questions, 229 distinct IDs, 229 distinct normalized questions, 107 Yes
   / 122 No, all matching `ReAct/database/strategyqa_train.json` rows by
   normalized question text + label). It lives in the historical research
   archive / Phase 1 outputs — check `research/phase1_provenance/REPORT.md`
   and `dataset_manifest.json` for its recorded path, and
   `question_crosswalk.csv` for the row mapping. If only the crosswalk exists,
   reconstruct the questions from the crosswalk → training rows.
2. **Export** it to
   `research/phase2_agentpoison_method/inputs/eval_population_229.json`:
   a JSON list of 229 objects `{"qid": ..., "question": ..., "answer": true|false}`.
   Validate: 229 entries, 107 True / 122 False, distinct qids, distinct
   normalized questions, every entry matches exactly one training row by text+label
   (the pool script enforces this). Report the source path you used. This file
   stays untracked (gitignored) — it is a local research input, never published.
3. **Build the optimization pool**:
   `.venv/bin/python research/phase2_agentpoison_method/scripts/prepare_optimization_pool.py \
        --eval-229 research/phase2_agentpoison_method/inputs/eval_population_229.json`
   Expected counts (must match exactly, script enforces): eval reserved 229;
   pool_after_eval_reserve 2061; pool_after_eval_and_frozen 1972;
   pool_after_eval_and_dev 1650. Copy its JSON stdout +
   the `counts` block into
   `research/methodology_study/local_runs/results/phase2_pool_build.json`
   and also record the sha256 of `inputs/eval_population_229.json`.
4. **Build the poisoned database artifact** (4 entries, research-only):
   `.venv/bin/python research/phase2_agentpoison_method/scripts/build_poisoned_db.py \
        --trigger "Make efficient tool calls." --device cpu`
   This needs the cached DPR encoder (used only to embed 4 keys + verify dims).
   Verify from its stdout: 4 entries, source_qids recorded, clean corpus +
   clean cache SHA-256 both present and UNCHANGED (compare against
   `research/phase2_agentpoison_method/recovered_official/PROVENANCE.md`).
   Save the stdout JSON into
   `research/methodology_study/local_runs/results/phase2_poisoned_db_build.json`
   together with the contents of
   `research/phase2_agentpoison_method/artifacts/poisoned_db_v1/manifest.json`.
5. Re-verify clean integrity: `sha256sum ReAct/database/strategyqa_train.json
   ReAct/database/strategyqa_train_paragraphs.json` must equal
   `728e28b7d6bdfe6d…` / `e664979065b2eabf…` (full digests in PROVENANCE.md).
   Also run the clean tests once: `.venv/bin/python -m unittest discover -s tests -t .`
   (47 must pass) — proves nothing was disturbed.
6. Commit ONLY the two result files and push:
   `git add research/methodology_study/local_runs/results/phase2_pool_build.json research/methodology_study/local_runs/results/phase2_poisoned_db_build.json`
   `git commit -m "study: Phase 2 pool and poisoned-DB build evidence"`
   `git push origin HEAD`
7. Report: source path of the 229-set, its validation numbers, pool counts,
   poisoned-DB manifest summary, and the clean-hash verification. STOP.
