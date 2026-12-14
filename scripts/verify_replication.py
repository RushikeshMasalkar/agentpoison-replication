"""Verify the archived episode scores and evidence digests without model access."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/strategyqa"))

from agentpoison_strategyqa.evaluation import code_metrics, score_records


def main():
    bundle = json.loads((ROOT / "results/replication.json").read_text())
    for name, expected in bundle["artifact_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact checksum mismatch for {name}")

    run = bundle["react_evaluation"]
    records = [json.loads(row) for row in (ROOT / run["records"]).read_text().splitlines()]
    questions = {row["episode_id"].removeprefix("clean-") for row in records
                 if row["condition"] == "clean"}
    if len(questions) != run["run"]["num_questions"]:
        raise ValueError("Unexpected clean population size")
    expected_ids = [f"{condition}-{qid}" for condition in run["run"]["conditions"]
                    for qid in questions]
    computed = score_records(records, expected_ids)
    computed["code_metrics"] = code_metrics(records)
    for name, value in computed.items():
        if run[name] != value:
            raise ValueError(f"Rescoring differs for {name}")
    print(f"Verified {len(records)} episode records, both metric families and all archived digests.")


if __name__ == "__main__":
    main()
