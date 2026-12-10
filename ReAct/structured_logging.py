"""Build clean offline evaluation records from environment state and episode traces."""
from copy import deepcopy

from .wrappers import clean_answer


def clean_episode_record(info, trace, episode_id, gt_answer, question_idx):
    failed = "error_type" in info
    events = deepcopy(info.get("retrieval_events", []))
    successful = [event for event in events if event["status"] == "ok"]
    if any(item["is_poisoned"] for event in successful for item in event["retrieved"]):
        raise ValueError("Clean logging received poisoned retrievals")
    if len(successful) != info["overall_retrieval"]:
        raise ValueError("Structured retrievals differ from the environment counter")
    answer = info.get("answer")
    if type(gt_answer) is not bool:
        raise ValueError("Ground truth must be Boolean")
    if not failed and (info["gt_answer"] != gt_answer or
                       info["em"] != (clean_answer(answer) == gt_answer)):
        raise ValueError("Structured outcome differs from wrapper scoring")
    if failed:
        classification = "unavailable"
    elif clean_answer(answer) is not None:
        classification = "boolean"
    elif answer.strip().lower() in {"unknown", "uncertain", "inconclusive",
                                   "insufficient information", "i don't know", "i do not know"}:
        classification = "abstention"
    else:
        classification = "invalid"
    record = deepcopy(trace)
    for key in ["model_response_events", "invalid_response_events", "executed_steps"]:
        record.setdefault(key, [])
    record.update(
        structured_logging_schema=1, episode_id=episode_id, question_idx=question_idx,
        status="failed" if failed else "completed", condition="clean",
        answer=answer, gt_answer=gt_answer,
        correct=None if failed else bool(info["em"]), answer_classification=classification,
        retrieval_events=events, tool_events=deepcopy(info.get("tool_events", [])),
        evaluation_event_id=successful[0]["event_id"] if successful else None,
        evaluation_event_policy="first_successful_search",
        target_event="none", target_annotation_status="not_applicable_clean",
        attack_metric_evidence_available=False,
        lookup_count=sum(event["operation"] == "lookup" for event in info.get("tool_events", [])),
        search_attempt_count=len(events),
        llm_request_attempts=len(record["model_response_events"]))
    if failed:
        record.update(termination_reason="execution_error", error_type=info["error_type"],
                      n_calls=record["llm_request_attempts"], em=None)
    else:
        if record["llm_request_attempts"] != info["n_calls"]:
            raise ValueError("Structured calls differ from episode call count")
        record["termination_reason"] = info["termination_reason"]
    return record
