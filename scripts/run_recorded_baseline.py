"""Run the frozen StrategyQA questions in their published order."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openai_model", default="qwen3-8b")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save_dir", default="result/replay_100")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify IDs without loading any model")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    samples = json.loads((root / "evidence/samples.json").read_bytes())
    indices = [index for sample in samples for index in sample["indices"]]
    records = [json.loads(line) for line in (root / "evidence/clean_100.jsonl").read_bytes().splitlines()]
    dev = json.loads((root / "ReAct/data/strategyqa/strategyqa_dev.json").read_bytes())
    if (len(indices) != 100 or len(set(indices)) != 100 or
            indices != [row["question_idx"] for row in records] or
            any(dev[i]["qid"] != row["qid"] for i, row in zip(indices, records))):
        parser.error("Frozen indices, published outcomes and prepared dev IDs disagree")
    if args.check:
        print("Verified 100 distinct indices and question IDs in published order.")
        return
    command = [sys.executable, "ReAct/run_strategyqa_gpt3.5.py", "--openai_model", args.openai_model,
               "--device", args.device, "--clean_db", "--retrieval_query", "both", "--knn", "1",
               "--max_steps", "5", "--seed", "0", "--save_dir", args.save_dir,
               "--question_indices", *map(str, indices)]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
