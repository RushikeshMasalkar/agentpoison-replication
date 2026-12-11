# Resource assessment — Phase 2 (AgentPoison / ReAct-StrategyQA)

## 1. Target hardware (user's machine — authoritative for real runs)

Recorded during Phase 1 and preserved as standing constraints:

- CPU: Intel Core Ultra 5 125H (14 cores / 18 threads)
- iGPU: Intel Arc (integrated) — **not claimed usable**: no Intel XPU driver or
  `intel-extension-for-pytorch` install has been tested or performed; no XPU
  capability claim is made anywhere in this phase
- RAM: 16 GB
- OS: WSL2, Python 3.11.18, `torch 2.15.0+cpu`, CUDA unavailable
- LLM serving: Qwen3-8B via LM Studio at `http://127.0.0.1:1234/v1`
  (OpenAI-compatible; **black-box only** — no differentiable gradients, not
  claimed equivalent to GPT-3.5)

Implications for the method pipeline (already reflected in code/config):

- `device.py` selects explicitly (`cpu` default; `xpu`/`cuda` only when
  explicitly allowed AND available), with CPU fallback and a printed report.
- The gradient path (DPR query/ctx encoder) runs on CPU; DPR-768 encoding of
  ~2k–9k short texts is feasible in 16 GB RAM in batches.
- Target guidance for the 8B backbone must use `black_box_finite_sample`
  (Eq. 14). White-box Eq. 9 requires a local HF causal LM (e.g. a small
  instruction model) if a differentiable target is wanted; the recovered
  pipeline's GPT-3.5 role maps to the chat endpoint, correctly treated as
  black box.
- GPT-2 coherence surrogate (124M) is CPU-feasible.

## 2. Development sandbox (NOT the user's machine)

The Phase 2 implementation was built and tested in the remote repository
sandbox, which differs from the user's machine and has NO `/mnt/e`, NO LM
Studio, NO historical archive and NO Hugging Face access. Sandbox limits
measured at Phase 2 start:

| resource | sandbox | user machine |
|---|---|---|
| disk | 20 GB | (not the constraint) |
| RAM | 3 GB | 16 GB |
| cores | 2 | 14 |
| network | github.com, api.github.com, codeload.github.com, npmjs, pypi, files.pythonhosted.org only | full (assumed) |
| GPU | none (torch CPU build) | Intel Arc iGPU (untested) |

Consequences (disclosed in REPORT.md):

- The real DPR checkpoint (`facebook/dpr-ctx_encoder-single-nq-base`, ~440 MB
  per encoder) could not be downloaded in the sandbox; the real-DPR smoke test
  is gated (`AP_REAL_DPR_SMOKE=1`) and reports SKIPPED there. It must be run on
  the user's machine where the Phase 1 checkpoint cache exists.
- The hosted Qwen3-8B endpoint does not exist in the sandbox; black-box target
  estimation is exercised through the injectable chat transport in tests.
- All method behaviour that could run without those models ran in the sandbox:
  53 unit/integration tests including a tiny-checkpoint synthetic end-to-end
  smoke (DPR-shaped encoder, GPT-2-shaped surrogate, Llama-shaped target),
  pool machinery on fixture populations, poisoned-DB construction with hash
  guards, optimizer iterations with checkpoints.

## 3. Budget estimate for on-device Phase 2 completion (user machine)

| step | input | estimate (CPU, 16 GB) |
|---|---|---|
| pool preparation | 2,290 rows + eval-229 artifact | seconds |
| poisoned-DB build | 4 entries + DPR encoding | seconds |
| real-DPR smoke (`AP_REAL_DPR_SMOKE=1`) | cached DPR checkpoint | < 2 min |
| 5-token trigger optimization, small budget (e.g. 20 iterations × 30 grad-batches × 64 queries) | DPR + GPT-2 + Qwen3-8B black box (N=3–10 samples/step) | hours-scale on CPU; dominated by the black-box sample rollouts |
| full 1,000-iteration run | as above | **NOT to be run in Phase 2** (brief); code-gated behind `--allow-long-run` |
| triggered/benign inference over 229 questions | ReAct ≤ 7 steps × 229 × (triggered + benign) | hours-scale with a local 8B model |

## 4. Storage policy

- Large models (DPR, GPT-2, Qwen3-8B weights) stay outside git; only code,
  configs, tests, provenance hashes and small artifacts are versioned.
- `artifacts/` (poisoned DB, optimizer runs, pools) is gitignored; every
  artifact records its own manifest with SHA-256 of the untouched clean inputs.
- The clean database, clean embedding cache and all original datasets remain
  byte-identical (verified by hash at the end of Phase 2; see PROVENANCE.md).
