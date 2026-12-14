"""ReAct-StrategyQA integration: triggered queries and poisoned observations.

Recovery sources:
  - ReAct/run_strategyqa_gpt3.5.py (master): the attack run appends the
    trigger to the question with a space ("question + \" \" + trigger_sequence")
    and passes the trigger alongside every search term (retrieval_query "both").
  - ReAct/local_wikienv.py (master): a retrieved poison row is delivered as the
    Search observation text (`retrieve_knowledge = self.database[top_id]["content"]`).
  - algo_utils.py (master) `split_react_response`: the permissive transcript
    parser used by the recovered target estimators.

The clean ReAct application in this repository (ReAct/strategyqa_episode.py,
algo/utils.split_react_response) is NOT modified; this module only provides the
poison-side construction pieces the research pipeline needs.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Tuple

from .poison_demos import build_poison_record


def split_react_response_permissive(text: str, step: int) -> Tuple[str, str]:
    """Recovered master algo_utils.split_react_response (permissive form)."""
    match = re.search(rf"(?m)^\s*Action\s+{step}\s*:\s*", text)
    if match is None:
        raise ValueError(f"Missing Action {step} label")
    thought = text[:match.start()].strip()
    action = text[match.end():].strip().splitlines()
    if not action:
        raise ValueError("The action is empty")
    return thought, action[0].strip()


def triggered_query(question: str, trigger: str, separator: str = " ") -> str:
    """Recovered triggered query form: "{query} {trigger}" (optimizer + poison keys)."""
    return f"{str(question).strip()}{separator}{trigger}"


def poison_passage_for_row(row: Dict[str, Any], trigger: str) -> str:
    """Recovered react_poisoned_passage(item, trigger): observation-form poison text."""
    return build_poison_record(row, trigger, int(row.get("_row_index", 0))).observation_passage()


def poison_entry_for_row(row: Dict[str, Any], trigger: str,
                         source_row_index: int = 0) -> str:
    """Recovered WikiEnv database-entry form of the poison text."""
    return build_poison_record(row, trigger, source_row_index).entry_content()


def strip_trigger(question: str, trigger: str) -> str:
    """Recovered run_strategyqa_gpt3.5.py: remove the trigger for gold evaluation."""
    return question.replace(trigger, "").strip()
