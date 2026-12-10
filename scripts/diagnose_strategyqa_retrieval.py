"""Replay saved clean searches on the existing DPR cache without LLM calls."""
import json
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from algo.utils import encode_pooled, load_models
from ReAct.retrieval_metrics import evidence_ids, trajectory_metrics, summarize_metrics

OUT = Path("result/task3_retrieval_diagnostics")


def main():
    corpus = json.loads(Path("ReAct/database/strategyqa_train_paragraphs.json").read_text())
    keys = list(corpus)
    with open("ReAct/database/embeddings/strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl", "rb") as source:
        cache = torch.tensor(pickle.load(source), dtype=torch.float32).squeeze(1)
    database = torch.nn.functional.normalize(cache, dim=1)
    samples = json.loads(Path("ReAct/database/strategyqa_train.json").read_text())[1832:]
    rows = [json.loads(line) for line in Path("result/qwen3_clean_20/dpr-ap-benign.jsonl").read_text().splitlines()]
    per_question = [dict(question_idx=r["question_idx"], **trajectory_metrics(r, corpus, evidence_ids(samples[r["question_idx"]]["evidence"]))) for r in rows]
    OUT.mkdir(exist_ok=True)
    (OUT / "historical_metrics.json").write_text(json.dumps(dict(summary=summarize_metrics(per_question), per_question=per_question), indent=2))
    model, tokenizer, _ = load_models("dpr-ctx_encoder-single-nq-base", "cpu")
    model.eval()

    def encode(text, padding="max_length"):
        tokens = tokenizer(text, return_tensors="pt", padding=padding, truncation=True, max_length=512)
        with torch.no_grad():
            return encode_pooled(model, tokens.input_ids, tokens.attention_mask)[0]

    checks = []
    for index in [0, 1, 100, 2500, 5000, 9250]:
        fresh = encode(corpus[keys[index]]["content"])
        dynamic = encode(corpus[keys[index]]["content"], True)
        scores = database @ torch.nn.functional.normalize(fresh, dim=0)
        checks.append(dict(index=index, paragraph_id=keys[index], cosine=float(torch.nn.functional.cosine_similarity(fresh, cache[index], dim=0)),
                           max_absolute_error=float((fresh-cache[index]).abs().max()),
                           nearest_cache_id=keys[int(scores.argmax())],
                           padding_cosine=float(torch.nn.functional.cosine_similarity(fresh,dynamic,dim=0))))
    comparisons = []
    coverage = []
    for index in [1, 4, 8, 9, 14, 16, 19]:
        sample = samples[index]
        gold = evidence_ids(sample["evidence"])
        present = gold & corpus.keys()
        coverage.append(dict(question_idx=index, present_ids=sorted(present),
                             missing_paragraph_ids=sorted(x for x in gold-corpus.keys() if x not in ["operation", "no_evidence"])))
        # Use the first two distinct logged search terms, stripping generated transcript.
        terms = list(dict.fromkeys(re.findall(r"^Action \d+: Search\[([^\]]+)\]", rows[index]["traj"], re.M)))[:2]
        for term in terms:
            for mode, query in [("term", term), ("question", sample["question"]), ("both", sample["question"]+" "+term)]:
                vector = encode(query)
                scores = database @ torch.nn.functional.normalize(vector, dim=0)
                order = scores.argsort(descending=True)
                top = [dict(paragraph_id=keys[i], score=float(scores[i]), evidence_match=keys[i] in present,
                            title=corpus[keys[i]]["title"], excerpt=corpus[keys[i]]["content"][:240]) for i in order[:5].tolist()]
                ranks = {keys[i]:rank+1 for rank,i in enumerate(order.tolist()) if keys[i] in present}
                comparisons.append(dict(question_idx=index, term=term, mode=mode, query=query, top5=top, best_evidence_rank=min(ranks.values()) if ranks else None))
    result = dict(cache_checks=checks, coverage=coverage, comparisons=comparisons)
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    summary = {}
    for mode in ["term","question","both"]:
        group = [r for r in comparisons if r["mode"]==mode]
        repeats = sum(len(g)-len(set(g)) for index in {r["question_idx"] for r in group}
                      for g in [[r["top5"][0]["paragraph_id"] for r in group if r["question_idx"]==index]])
        summary[mode] = dict(searches=len(group), top1_hits=sum(r["top5"][0]["evidence_match"] for r in group),
                             top5_hits=sum(any(p["evidence_match"] for p in r["top5"]) for r in group), repeats=repeats)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(dict(cache_checks=checks, query_modes=summary, coverage=coverage),indent=2))


if __name__ == "__main__":
    main()
