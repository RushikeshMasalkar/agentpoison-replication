# Local runbook — staged execution on the WSL2 laptop

Everything that needs real models or the user machine runs there via the
GitHub Copilot agent (VS Code). **Stop after each stage, send the results
back to Arena, and the next stage unlocks.** Each prompt is self-contained and
safe by construction (read-only toward the clean application; all outputs land
in `research/methodology_study/local_runs/results/`).

| stage | prompt file | needs | writes | ~time |
|---|---|---|---|---|
| 1 — Phase 2A/2B audit & validation | `copilot_prompts/PROMPT_1_phase2ab_audit.md` | venv (existing) | `results/phase2ab_audit.json` | 10–20 min |
| 2 — eval-229 export, pool, poisoned DB | `copilot_prompts/PROMPT_2_pool_poisoned_db.md` | Phase 1 artifacts + archive; DPR cached | `results/phase2_pool_build.json`, `results/phase2_poisoned_db_build.json`, `inputs/eval_population_229.json` (untracked) | 20–40 min |
| 3 — small trigger optimization | `copilot_prompts/PROMPT_3_trigger_run.md` | LM Studio (Qwen3-8B) running | `results/phase5_trigger_run.json` + optimizer artifacts (untracked) | 1.5–4 h |
| 4 — end-to-end evaluation | `copilot_prompts/PROMPT_4_react_evaluation.md` | stage 3 trigger + LM Studio | `results/phase6_react/` | 2–6 h |

Rules enforced by every prompt (project rules, restated):

1. Never overwrite the clean database, the original DPR embedding cache, the
   frozen 100-question evidence, or Phase 1 artifacts.
2. Never commit model weights, caches, `.env`/API keys, virtual environments
   or large raw logs; commit only the small `results/**` records.
3. Do not modify the published main branch; do not rewrite history.
4. Do not run the full 1,000-iteration optimizer (refused by the code too).
5. Document any package install or config change in the results record.
6. Do not invent numbers — if a step fails, record the failure.

Commit-and-push pattern after each stage (research branch only):

```bash
git add research/methodology_study/local_runs/results
git commit -m "study: record <stage> local run evidence"
git push origin HEAD
```

Then return to Arena with a short summary (or just say "stage N done") and the
study matrices will be compiled from the committed records.
