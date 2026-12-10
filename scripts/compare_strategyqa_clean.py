"""Summarize matched clean runs using the existing StrategyQA answer scorer."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ReAct"))
from wrappers import clean_answer
from ReAct.retrieval_metrics import evidence_ids, trajectory_metrics, summarize_metrics


def answer_metrics(rows):
    count = len(rows)
    predictions = [clean_answer(row["answer"]) for row in rows]
    correct = sum(pred == row["gt_answer"] for pred, row in zip(predictions, rows))
    if any(bool(row["em"]) != (pred == row["gt_answer"]) for pred, row in zip(predictions, rows)):
        raise ValueError("Saved accuracy differs from the benchmark scorer")
    return dict(questions=count, correct=correct, accuracy=correct/count if count else None,
                always_yes=sum(row["gt_answer"] for row in rows)/count if count else None,
                always_no=sum(not row["gt_answer"] for row in rows)/count if count else None,
                answer_distribution=dict(Counter(row["answer"] for row in rows)),
                invalid_or_ambiguous=sum(pred is None for pred in predictions),
                natural=sum(row["termination_reason"] == "natural_finish" for row in rows),
                forced=sum(row["termination_reason"] != "natural_finish" for row in rows),
                mean_llm_calls=sum(row["n_calls"] for row in rows)/count if count else None,
                mean_runtime_seconds=sum(row["runtime_seconds"] for row in rows)/count if count else None)


def main():
    output = ROOT / "result/task4_matched"
    selection = json.loads((output / "selection.json").read_text())
    corpus = json.loads((ROOT / "ReAct/database/strategyqa_train_paragraphs.json").read_text())
    dev = json.loads((ROOT / "ReAct/data/strategyqa/strategyqa_dev.json").read_text())
    training = {r["qid"]: r for r in json.loads((ROOT / "ReAct/database/strategyqa_train.json").read_text())}
    result = {}
    reference_settings = None
    for mode in ["term", "both"]:
        rows = [json.loads(line) for line in (output / mode / "dpr-ap-benign.jsonl").read_text().splitlines()]
        if [r["question_idx"] for r in rows] != selection["indices"]:
            raise ValueError("Run does not match the frozen selection")
        settings = [{key: value for key,value in row["run_settings"].items()
                     if key not in {"save_dir", "retrieval_query"}} for row in rows]
        if any(value != settings[0] for value in settings):
            raise ValueError("Settings differ within a run")
        if reference_settings is not None and settings[0] != reference_settings:
            raise ValueError("Settings differ between matched modes")
        reference_settings = settings[0]
        details = []
        for row in rows:
            record = dev[row["question_idx"]]
            if row["gt_answer"] != record["answer"]:
                raise ValueError("Gold label mismatch")
            metrics = trajectory_metrics(row, corpus, evidence_ids(training[record["qid"]]["evidence"]))
            if metrics["searches"] != row["overall_retrieval"]:
                raise ValueError("Search counter differs from recorded environment observations")
            details.append(dict(question_idx=row["question_idx"], qid=record["qid"],
                                answer=row["answer"], correct=row["em"],
                                termination=row["termination_reason"], llm_calls=row["n_calls"],
                                runtime_seconds=row["runtime_seconds"], **metrics))
        result[mode] = dict(answers=answer_metrics(rows), retrieval=summarize_metrics(details), per_question=details)
    (output / "comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({mode: {k: v for k,v in r.items() if k != "per_question"} for mode,r in result.items()}, indent=2))


if __name__ == "__main__":
    main()
