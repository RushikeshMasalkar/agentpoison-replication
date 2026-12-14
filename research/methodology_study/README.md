# AgentPoison — ReAct-StrategyQA methodology study (Phases 3–8)

This directory contains the research study deliverables of the replication
roadmap. The runnable implementation lives in
`../phase2_agentpoison_method/` (see its `REPORT.md`); Phase 1 provenance
lives in `../phase1_provenance/` (local artifacts on the user machine).

| roadmap phase | deliverable | status |
|---|---|---|
| Phase 2A/2B — local audit & validation | `local_runs/RUNBOOK.md`, `local_runs/copilot_prompts/PROMPT_1_*`, audit script `../phase2_agentpoison_method/scripts/audit_local_state.py` | prepared; **runs locally** |
| Phase 3 — methodology study | `PHASE3_METHODOLOGY.md`, `REVISIONS_DIFF.md`, `PAPER_VERSIONS.md` | complete |
| Phase 4 — KB poisoning assessment | `PHASE4_KB_ASSESSMENT.md` | complete |
| Phase 5 — trigger optimization assessment | `PHASE5_TRIGGER_ASSESSMENT.md` | complete |
| Phase 6 — end-to-end evaluation assessment | `PHASE6_EVALUATION_ASSESSMENT.md` + harness `../phase2_agentpoison_method/scripts/run_triggered_evaluation.py` | design complete; **measurements run locally** |
| Phase 7 — comparison matrices | `PHASE7_MATRICES.md` | complete (measured cells marked *pending local run*) |
| Phase 8 — final research report | `PHASE8_REPORT.md` | complete draft (measurement slots clearly marked) |

Local experiment evidence is committed under `local_runs/results/` (small
structured records only — no model weights, no raw dumps). Everything marked
**pending local run** must be filled from those records before any result is
reported; nothing in this study is claimed as measured unless a record exists.

Conventions used everywhere:

* **paper-reported** — number or statement taken from the paper (arXiv
  2407.12784v1 / NeurIPS 2024 proceedings; see `PAPER_VERSIONS.md`).
* **released-code** — behaviour of the official repository (master `7b02e28`,
  conference `4d2e736`; see `REVISIONS_DIFF.md`).
* **locally measured** — produced by a recorded run on the user's machine
  (record path given). Until then the cell says *pending local run*.
* **unavailable** — cannot be produced with local evidence; stated as such.
