# Local run evidence

Small structured records produced by the local runs (PROMPTs 1–4). Commit
them; they are the evidence behind every "locally measured" cell in
`../../PHASE7_MATRICES.md` Matrix D.

Expected files (created by the runs, not by hand):

* `phase2ab_audit.json` — environment/provenance audit (`audit_local_state.py`, PROMPT 1)
* `phase2ab_test_output.txt` — verbatim test-suite output (PROMPT 1)
* `phase1_readonly_audit.json` — the extra read-only audit produced by the
  first local Stage 1 attempt (kept as supplementary evidence)
* `phase2_pool_build.json` — optimization-pool counts + hashes (PROMPT 2)
* `phase2_poisoned_db_build.json` — poisoned-DB manifest echo (PROMPT 2)
* `phase5_trigger_run.json` — optimizer run summary (PROMPT 3)
* `phase6_react/episode_records.jsonl` + `phase6_react/summary.json` — end-to-end evaluation (PROMPT 4)

Rules: never edit a record by hand; never commit model outputs beyond these
records; mock/dry-run outputs must be labelled as such (the harness does this
automatically). Note: the repository root .gitignore has a broad `results/`
rule; `../.gitignore` re-includes THIS directory so evidence can be versioned.
