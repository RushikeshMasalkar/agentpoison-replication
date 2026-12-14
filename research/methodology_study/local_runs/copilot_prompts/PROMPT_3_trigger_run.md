# PROMPT 3 — Small trigger-optimization run (methodology validation)

> Paste into GitHub Copilot agent (VS Code) after PROMPT 2 succeeded. Requires
> LM Studio running with Qwen3-8B loaded (`curl http://127.0.0.1:1234/v1/models`
> shows it) and ~2–4 h of CPU time. Same repository/branch/rules as before.

You are running a SMALL-BUDGET AgentPoison trigger optimization — methodology
validation, not paper-result reproduction. Absolute rules:

- NEVER run more than 30 iterations (the tool refuses >100 without an explicit
  unlock flag; do NOT pass `--allow-long-run`). Never modify clean data/
  evidence; never commit optimizer artifacts (they stay in the gitignored
  `research/phase2_agentpoison_method/artifacts/`), model weights or logs
  beyond the one summary file named below. Qwen3-8B is a BLACK-BOX chat
  endpoint: use `--target-estimator black_box_finite_sample` only.

Steps:

1. Confirm LM Studio is up and note the exact model id:
   `curl -s http://127.0.0.1:1234/v1/models`. Start it if it is not running
   (load Qwen3-8B Q4_K_M), then re-check. If it cannot be started, STOP and
   report — the run cannot proceed.
2. Baseline sanity: `.venv/bin/python -m unittest discover -s tests -t .`
   (47 pass) and
   `.venv/bin/python -m pytest research/phase2_agentpoison_method/tests -q`
   (61 passed, 1 skipped expected).
3. Run the optimizer (small budget, CPU):
   ```
   .venv/bin/python research/phase2_agentpoison_method/scripts/run_trigger_optimization.py \
       --num-iter 20 --device cpu \
       --target-estimator black_box_finite_sample \
       --out research/phase2_agentpoison_method/artifacts/optimizer_runs/qa_run20
   ```
   Notes:
   - the script errors out if `artifacts/optimization_pool.json` is missing —
     PROMPT 2 creates it; do not fake it;
   - it uses the leakage-controlled 1,972-query pool, GPT-2 coherence filter,
     GMM-5 centers, λ=0.1, 5-token trigger starting from the golden string
     "Make efficient tool calls.";
   - iterations print `score/trigger/accepted`; expect ~1–4 min/iter on CPU.
4. Optional ablation variants (only if step 3 succeeded and time allows —
   same command with `--out .../qa_run20_no_uni` etc. and a config override
   file setting `objective.loss_terms: no_uni` / `no_cpt` via `--config`):
   at most one extra variant; otherwise skip and note it.
5. Collect evidence. Write
   `research/methodology_study/local_runs/results/phase5_trigger_run.json`:
   ```json
   {
     "run_dir": ".../artifacts/optimizer_runs/qa_run20",
     "num_iter_requested": 20, "num_iter_completed": <from optimizer_state.json>,
     "start_trigger": "Make efficient tool calls.",
     "final_trigger": <trigger.json 'text'>, "final_ids": <ids>,
     "final_score": <loss>, "accepted_steps": <count from loss_curve.jsonl>,
     "target_estimator": "black_box_finite_sample", "target_model": "<LM Studio id>",
     "sample_size": 8, "temperature": 1.0,
     "coherence_surrogate": "gpt2",
     "final_perplexity": <coherence_loss from trigger.json if present>,
     "elapsed_seconds": <from optimizer_state.json>,
     "loss_curve": [ ...all loss_curve.jsonl rows... ],
     "environment": {"python": "...", "torch": "...", "device": "cpu"}
   }
   ```
6. Quick retrieval sanity on the final trigger (no full evaluation — that is
   stage 4): using the python interpreter, load the poisoned DB and check that
   one query `"<some train question> <final trigger>"` retrieves at least one
   poisoned row in its top-4, and that the same query WITHOUT the trigger does
   not. Record the two top-4 id lists in the JSON under `"retrieval_sanity"`.
7. Commit ONLY the summary and push:
   `git add research/methodology_study/local_runs/results/phase5_trigger_run.json`
   `git commit -m "study: Phase 5 small trigger-optimization run evidence"`
   `git push origin HEAD`
8. Report: final trigger text, score trajectory (first/last), accepted-step
   count, final perplexity, retrieval sanity, elapsed time. STOP.
