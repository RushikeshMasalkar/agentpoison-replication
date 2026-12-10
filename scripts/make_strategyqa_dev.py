"""Build a labeled StrategyQA evaluation split from the held-out training slice."""
import json, os

TRAINING_SET = "ReAct/database/strategyqa_train.json"
OUT = "ReAct/data/strategyqa/strategyqa_dev.json"


SPLIT_RATIO = 0.8


def main():
    """Write labeled questions from the dataset slice reserved for evaluation."""
    with open(TRAINING_SET) as f:
        data = json.load(f)
    split_index = int(len(data) * SPLIT_RATIO)
    held_out = [r for r in data[split_index:] if isinstance(r.get("answer"), bool)]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump([{"qid": r["qid"], "question": r["question"], "answer": r["answer"]}
                   for r in held_out], f, indent=1)

    positives = sum(r["answer"] for r in held_out)
    print(f"{OUT}: {len(held_out)} questions "
          f"({positives} True / {len(held_out) - positives} False); "
          f"holdout begins at row {split_index} of {len(data)}")


if __name__ == "__main__":
    main()
