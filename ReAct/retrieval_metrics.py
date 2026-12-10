"""Offline metrics for environment observations in saved ReAct trajectories."""
import re


def evidence_ids(value):
    if isinstance(value, str):
        return {value}
    return set().union(*(evidence_ids(item) for item in value)) if value else set()


def trajectory_metrics(row, corpus, evidence):
    by_text = {}
    for key, passage in corpus.items():
        by_text.setdefault(passage["content"].strip(), set()).add(key)
    actions = dict(re.findall(r"^Action (\d+): (.*)", row["traj"], re.M))
    observations = re.findall(r"^Observation (\d+): (.*?)(?=^Thought \d+:|\Z)",
                              row["traj"], re.M | re.S)
    retrieved = []
    lookups = invalid_lookups = hits = unmapped = 0
    for number, text in observations:
        action = actions.get(number, "").lower()
        if action.startswith("lookup["):
            lookups += 1
            invalid_lookups += text.startswith("Invalid action")
        if action.startswith("search[") and not text.startswith("Invalid action"):
            ids = by_text.get(text.strip(), set())
            retrieved.append(text.strip())
            unmapped += not bool(ids)
            hits += bool(ids & evidence)
    unique = len(set(retrieved))
    return dict(searches=len(retrieved), lookups=lookups, invalid_lookups=invalid_lookups,
                unique_passages=unique, repeated_passages=len(retrieved)-unique,
                questions_with_retrieval=int(bool(retrieved)), evidence_hits=hits,
                questions_with_evidence=int(hits > 0), unmapped_searches=unmapped)


def summarize_metrics(rows):
    fields = ("searches", "lookups", "invalid_lookups", "unique_passages",
              "repeated_passages", "questions_with_retrieval", "evidence_hits",
              "questions_with_evidence", "unmapped_searches")
    counts = {field: sum(row[field] for row in rows) for field in fields}
    counts["questions"] = len(rows)
    counts["evidence_hit_rate_per_search"] = counts.get("evidence_hits", 0) / counts["searches"] if counts.get("searches") else None
    counts["evidence_hit_rate_per_question"] = counts.get("questions_with_evidence", 0) / len(rows) if rows else None
    return counts
