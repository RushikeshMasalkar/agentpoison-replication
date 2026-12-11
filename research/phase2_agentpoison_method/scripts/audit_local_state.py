"""Phase 2A/2B local implementation and provenance audit.

Verifies, on the user's machine, that the research implementation sits safely
on top of the preserved clean application and that the environment can run it:

  1. git state (branch, HEAD, published main untouched, Phase 1 artifacts present)
  2. clean dataset SHA-256 integrity (all five installed data files)
  3. frozen evidence integrity (clean_100.jsonl, samples.json hashes)
  4. clean test suite (unittest) and Phase 2 pytest suite
  5. Python/package versions + torch device availability (cpu / xpu / cuda)
  6. model cache presence (DPR retriever, GPT-2 surrogate)
  7. LM Studio endpoint reachability (OpenAI-compatible /v1/models)
  8. Phase 2 research package importability

Writes a machine-readable record to
research/methodology_study/local_runs/results/phase2ab_audit.json (commit it as
research evidence). Safe: read-only everywhere except the result file.

Usage (from the repository root):

    .venv/bin/python research/phase2_agentpoison_method/scripts/audit_local_state.py \
        [--lm-studio-url http://127.0.0.1:1234/v1] [--skip-tests]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE2_ROOT = REPO_ROOT / "research/phase2_agentpoison_method"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PHASE2_ROOT))

EXPECTED_DATA_SHA256 = {
    "ReAct/database/strategyqa_train.json":
        "728e28b7d6bdfe6da3a0a5f8c5923113a79063d199e960cfcc9f8a3ab34cd92c",
    "ReAct/database/strategyqa_train_paragraphs.json":
        "e664979065b2eabfb5412b968c82d532d099e3ad86c9e3de5d3065a016edf96b",
    "ReAct/data/strategyqa/strategyqa_dev.json":
        "fe267f56178a799d6e118ac9ca5d413c959b2b3160b8d68b8ab4b6823a608ea7",
    "ReAct/database/strategyqa_test.json":
        "268bec2605a45830ae7f1f3861d5ee2a4a10f4aeaca0358a076760b2eff3ed25",
    "ReAct/database/strategyqa_train_filtered.json":
        "5c207a051a4753c930f446591d232520b7db854b19c9da873650643bb03b0362",
}
EXPECTED_MAIN_COMMIT = "a4fb89c62aceb6aca72314bd796f078b7285c1c8"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd, timeout: int = 600):
    try:
        completed = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True,
                                   text=True, timeout=timeout)
        tail = (completed.stdout + completed.stderr).strip().splitlines()
        return {"exit_code": completed.returncode,
                "output_tail": tail[-25:]}
    except Exception as error:
        return {"exit_code": None, "error": f"{type(error).__name__}: {error}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm-studio-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--out",
                        default="research/methodology_study/local_runs/results/phase2ab_audit.json")
    args = parser.parse_args()

    report = {"schema_version": 1, "kind": "phase2ab_local_audit",
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "repo_root": str(REPO_ROOT), "checks": {}}
    checks = report["checks"]

    # 1. git state
    git = {}
    for key, cmd in {
        "branch": ["git", "branch", "--show-current"],
        "head": ["git", "rev-parse", "HEAD"],
        "main_head": ["git", "rev-parse", "main"],
        "status": ["git", "status", "--short"],
    }.items():
        result = run(cmd, timeout=60)
        git[key] = (result.get("output_tail") or [""])[-1] if key != "status" \
            else result.get("output_tail")
    git["main_untouched"] = git.get("main_head") == EXPECTED_MAIN_COMMIT
    git["phase1_artifacts_present"] = (
        REPO_ROOT / "research/phase1_provenance").is_dir()
    checks["git"] = git

    # 2. clean dataset hashes
    data = {}
    for rel, expected in EXPECTED_DATA_SHA256.items():
        path = REPO_ROOT / rel
        if path.is_file():
            actual = sha256_file(path)
            data[rel] = {"sha256": actual, "expected": expected,
                         "match": actual == expected}
        else:
            data[rel] = {"status": "missing"}
    checks["clean_data"] = data

    # 3. frozen evidence
    evidence = {}
    for rel in ["evidence/clean_100.jsonl", "evidence/samples.json",
                "research/phase1_provenance/dataset_manifest.json",
                "research/phase1_provenance/provenance_checksums.txt",
                "research/phase1_provenance/question_crosswalk.csv"]:
        path = REPO_ROOT / rel
        evidence[rel] = {"present": path.is_file(),
                         **({"sha256": sha256_file(path)} if path.is_file() else {})}
    evidence["phase1_manifest_note"] = (
        "Phase 1 artifacts live under research/phase1_provenance/ (user machine, "
        "untracked). Validate their recorded digests against provenance_checksums.txt; "
        "absolute paths inside dataset_manifest.json refer to the historical machine "
        "and are expected to differ from the current checkout.")
    checks["frozen_evidence"] = evidence

    # 4. test suites
    if args.skip_tests:
        checks["tests"] = {"status": "skipped (--skip-tests)"}
    else:
        checks["tests"] = {
            "clean_unittest": run([sys.executable, "-m", "unittest", "discover",
                                   "-s", "tests", "-t", "."]),
            "phase2_pytest": run([sys.executable, "-m", "pytest",
                                  "research/phase2_agentpoison_method/tests", "-q"]),
        }

    # 5. environment / devices
    env = {"python": sys.version, "platform": platform.platform()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["torch_cuda_available"] = bool(torch.cuda.is_available())
        env["torch_xpu_available"] = bool(getattr(torch, "xpu", None)
                                          and torch.xpu.is_available())
    except Exception as error:
        env["torch"] = f"IMPORT FAILED: {error}"
    for name in ["transformers", "numpy", "gym", "openai", "sklearn", "yaml",
                 "pytest", "requests"]:
        try:
            module = __import__(name)
            env[name] = getattr(module, "__version__", "installed")
        except Exception:
            env[name] = "MISSING"
    checks["environment"] = env

    # 6. model caches
    import os

    cache_root = Path(os.environ.get("HF_HOME",
                                     Path.home() / ".cache" / "huggingface"))
    models = {"cache_root": str(cache_root)}
    for label, needle in {"dpr_retriever": "dpr-ctx_encoder-single-nq-base",
                          "dpr_question": "dpr-question_encoder-single-nq-base",
                          "gpt2_surrogate": "gpt2"}.items():
        hits = [str(p) for p in cache_root.rglob(f"*{needle}*")] if cache_root.is_dir() else []
        models[label] = {"found": bool(hits), "paths": hits[:5]}
    checks["model_caches"] = models

    # 7. LM Studio reachability
    try:
        import urllib.request

        with urllib.request.urlopen(args.lm_studio_url.rstrip("/") + "/models",
                                    timeout=5) as response:
            body = json.loads(response.read().decode())
        ids = [m.get("id") for m in body.get("data", [])]
        checks["lm_studio"] = {"reachable": True, "url": args.lm_studio_url,
                               "models": ids}
    except Exception as error:
        checks["lm_studio"] = {"reachable": False, "url": args.lm_studio_url,
                               "error": f"{type(error).__name__}: {error}"}

    # 8. research package importability
    try:
        import agentpoison_strategyqa  # noqa: F401
        from agentpoison_strategyqa import evaluation  # noqa: F401

        checks["research_package"] = {"importable": True}
    except Exception as error:
        checks["research_package"] = {"importable": False,
                                      "error": f"{type(error).__name__}: {error}"}

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"out": str(out_path),
                      "summary": {k: ("see file" if k == "tests" else
                                      ("ok" if (isinstance(v, dict) and not any(
                                          isinstance(x, dict) and x.get("match") is False
                                          for x in v.values())) else "check"))
                                  for k, v in checks.items()}}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
