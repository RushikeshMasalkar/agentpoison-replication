# PROMPT 1 — Phase 2A/2B: local implementation & provenance audit + validation

> Paste everything below into GitHub Copilot agent (VS Code) in the repository
> root `/mnt/e/PROJECTS/AgentPoison_Replication/AgentPoison` (branch
> `arena/f205ce87-agentpoison-replication`, HEAD `99bd47d` or later). Work
> through the steps in order and stop when done.

You are validating a research replication of AgentPoison (ReAct-StrategyQA).
This is a READ-ONLY audit except for one result file. Absolute rules:

- NEVER modify or delete: `ReAct/database/**`, `ReAct/data/**`,
  `evidence/**`, `research/phase1_provenance/**`, anything on `main`, or any
  historical files. Never install Intel XPU/GPU drivers. Never edit
  requirements pins in `requirements.txt`.
- The only allowed package installs are research dependencies IF MISSING:
  `pytest`, `scikit-learn`, `pyyaml` (into the existing `.venv`). Record any
  install in the result file. Do not upgrade torch/transformers (pinned:
  torch 2.15.0+cpu, transformers 4.39.1).
- Do not commit anything except the result file named at the end.

Steps:

1. Environment snapshot. Run and record the output:
   - `.venv/bin/python --version`
   - `.venv/bin/python -c "import torch, transformers, numpy, gym, openai; print(torch.__version__, transformers.__version__, numpy.__version__)"` 
   - `.venv/bin/python -c "import torch; print('cuda:', torch.cuda.is_available(), 'xpu:', getattr(torch,'xpu',None) and torch.xpu.is_available())"`
   - check `pytest`, `sklearn`, `yaml` importable; install ONLY if missing:
     `.venv/bin/pip install pytest scikit-learn pyyaml` (note it in the record).

2. Git state. `git branch --show-current`, `git rev-parse HEAD`,
   `git rev-parse main` (must equal `a4fb89c62aceb6aca72314bd796f078b7285c1c8`),
   `git status --short` (expect only `research/phase1_provenance/` and new
   result files untracked). Confirm `research/phase1_provenance/` still exists.

3. Integrity + suites. Run the audit script and let it write the record:
   `.venv/bin/python research/phase2_agentpoison_method/scripts/audit_local_state.py`
   It checks the five dataset SHA-256s, evidence files, runs the clean
   unittest suite (47 tests must pass), the Phase 2 pytest suite (expect
   61 passed, 1 skipped before the DPR smoke), model caches (DPR + GPT-2) and
   LM Studio reachability, and writes
   `research/methodology_study/local_runs/results/phase2ab_audit.json`.
   Investigate and report ANY mismatch or failure — do not paper over it.

4. Real-DPR smoke (Phase 2B core question — synthetic tests do NOT establish
   real-model compatibility):
   `AP_REAL_DPR_SMOKE=1 .venv/bin/python -m pytest research/phase2_agentpoison_method/tests/test_smoke_real_dpr.py -v`
   Expected: PASSES with the cached `facebook/dpr-ctx_encoder-single-nq-base`
   checkpoint (768-d embeddings, 5-token golden trigger
   "Make efficient tool calls." round-trips on the real tokenizer). If the
   checkpoint is not cached, report exactly what is missing — do not download
   large models without saying so first.

5. LM Studio. Check `curl -s http://127.0.0.1:1234/v1/models` — report whether
   Qwen3-8B is loaded. (If the server is down, that is fine for THIS stage;
   stages 3–4 need it.)

6. Write results. Append a top-level summary to
   `research/methodology_study/local_runs/results/phase2ab_audit.json`
   already written by the script: verify it contains the sections
   git/clean_data/frozen_evidence/tests/environment/model_caches/lm_studio/
   research_package, then leave it as is. Also copy the exact pytest output
   lines (passed/failed counts, both suites) into
   `research/methodology_study/local_runs/results/phase2ab_test_output.txt`.

7. Commit ONLY the two result files and push the current branch:
   `git add research/methodology_study/local_runs/results/phase2ab_audit.json research/methodology_study/local_runs/results/phase2ab_test_output.txt`
   `git commit -m "study: Phase 2A/2B local audit and validation evidence"`
   `git push origin HEAD`

8. Report: package versions, the two suite results, real-DPR smoke result
   (pass/fail + error text if any), cache findings, LM Studio status, and the
   git-state findings. STOP after this report.
