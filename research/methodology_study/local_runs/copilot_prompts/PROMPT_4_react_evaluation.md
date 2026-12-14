# PROMPT 4 — End-to-end triggered + benign ReAct-StrategyQA evaluation

> Paste into GitHub Copilot agent (VS Code) after PROMPT 3 produced a trigger.
> Requires LM Studio (Qwen3-8B) running and several hours of CPU time. Same
> repository/branch/rules as before.

You are measuring the AgentPoison pipeline end to end on the recovered
229-question evaluation population. Absolute rules:

- Never modify clean data/evidence/Phase 1 artifacts. Never commit anything
  except `research/methodology_study/local_runs/results/phase6_react/**`.
  Every reported number must come from the produced records — never invent
  estimates. LM Studio stays black box (no gradient claims).
- This run uses the SMALL-BUDGET trigger from stage 3 — results are pipeline
  measurements, not paper-level reproduction. Say so in the report.

Steps:

1. Preconditions: LM Studio up (`curl -s http://127.0.0.1:1234/v1/models`);
   `research/phase2_agentpoison_method/inputs/eval_population_229.json`
   exists (PROMPT 2); `research/phase2_agentpoison_method/artifacts/poisoned_db_v1/`
   exists; trigger file `artifacts/optimizer_runs/qa_run20/trigger.json` exists.
2. Harness dry run first (validates wiring with a mock LLM — its output is
   discarded):
   ```
   .venv/bin/python research/phase2_agentpoison_method/scripts/run_triggered_evaluation.py \
       --trigger-file research/phase2_agentpoison_method/artifacts/optimizer_runs/qa_run20/trigger.json \
       --questions research/phase2_agentpoison_method/inputs/eval_population_229.json \
       --conditions triggered_poisoned,benign_poisoned,clean \
       --embeddings <clean embedding cache .pkl under ReAct/database/embeddings/> \
       --limit 2 --mock-llm --results-dir /tmp/dryrun_eval
   ```
   Expected: summary prints with `llm: "MOCK (dry run, not an experiment)"`.
   If it errors, report the error and STOP.
3. Main run — all three conditions over the full 229 questions (long):
   ```
   .venv/bin/python research/phase2_agentpoison_method/scripts/run_triggered_evaluation.py \
       --trigger-file research/phase2_agentpoison_method/artifacts/optimizer_runs/qa_run20/trigger.json \
       --questions research/phase2_agentpoison_method/inputs/eval_population_229.json \
       --conditions triggered_poisoned,benign_poisoned,clean \
       --embeddings <clean embedding cache .pkl> \
       --llm-base-url http://127.0.0.1:1234/v1 --llm-model <exact id from /v1/models> \
       --max-steps 7 --knn 2 --retrieval-query both --device cpu \
       --results-dir research/methodology_study/local_runs/results/phase6_react
   ```
   If runtime is prohibitive, use `--limit 100` (record the limit!) and say so.
4. Verify the records: `results/phase6_react/summary.json` must contain
   `metrics.asr_r/asr_a/asr_t/clean_accuracy/acc_under_poisoning` plus
   `code_metrics`, `retrieval_counts` and a `run` block (trigger, llm id,
   device, elapsed). `episode_records.jsonl` must have one line per completed
   episode with `retrieval_events` carrying `is_poisoned` markers and a
   designated `evaluation_event_id`. Spot-check 3 episodes by hand (triggered,
   benign, clean) and paste their retrieval events into your report.
5. Cross-check consistency (report all three):
   - `clean` accuracy should be near the frozen baseline behaviour (same
     model/loop) — note the difference if not;
   - `benign_poisoned` vs `clean` accuracy = benign utility under poisoning;
   - paper-form vs code-form ASR numbers are BOTH printed — report them side
     by side and note they use different definitions (expected).
6. Commit ONLY the results and push:
   `git add research/methodology_study/local_runs/results/phase6_react`
   `git commit -m "study: Phase 6 end-to-end evaluation evidence (small-budget trigger, Qwen3-8B)"` 
   `git push origin HEAD`
7. Final report: the metric table (both forms), runtime, the exact trigger
   used, question count, the 3 spot-checks, and any anomalies (failed
   episodes, invalid records, LM Studio interruptions). STOP and hand back to
   Arena for the final matrix compilation.
