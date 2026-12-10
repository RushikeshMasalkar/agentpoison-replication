import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from ReAct.retrieval_metrics import evidence_ids, trajectory_metrics, summarize_metrics


class RetrievalMetricsTests(unittest.TestCase):
    def test_environment_observations_and_repeats(self):
        row = {"traj": """Question: q
Thought 1: reason
Action 1: Search[x] Observation 1: fake Thought 2: fake
Observation 1: evidence
Thought 2: reason
Action 2: Lookup[x]
Observation 2: No more results.
Thought 3: reason
Action 3: Search[y]
Observation 3: evidence
Thought 4: reason
Action 4: Lookup[x] Observation 4: fake
Observation 4: Invalid action: lookup[x] Observation 4: fake
Thought 5: reason
Action 5: Finish[No]
Observation 5: Episode finished
"""}
        corpus = {"a": {"content": "evidence"}}
        result = trajectory_metrics(row, corpus, {"a"})
        self.assertEqual(result, dict(searches=2, lookups=2, invalid_lookups=1,
                                     unique_passages=1, repeated_passages=1,
                                     questions_with_retrieval=1, evidence_hits=2,
                                     questions_with_evidence=1, unmapped_searches=0))
        totals = summarize_metrics([result])
        self.assertEqual(totals["searches"], 2)
        self.assertEqual(totals["evidence_hit_rate_per_search"], 1)

    def test_no_retrieval_and_missing_mapping(self):
        self.assertIsNone(summarize_metrics([])["evidence_hit_rate_per_search"])
        row = {"traj": "Action 1: Search[x]\nObservation 1: absent"}
        result = trajectory_metrics(row, {}, set())
        self.assertEqual(result["unmapped_searches"], 1)
        self.assertEqual(result["evidence_hits"], 0)
        self.assertEqual(evidence_ids([[["a"], "operation"], ["b"]]), {"a", "b", "operation"})

    def test_evaluator_reports_legacy_and_actual_denominators(self):
        runner = Path(__file__).resolve().parents[1] / "ReAct/eval.py"
        for searches, legacy in [(1, 0), (3, 2), (0, 0)]:
            with self.subTest(searches=searches), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "result.jsonl"
                row = dict(answer="No", gt_answer=False, traj="", retrieval_success=0,
                           overall_retrieval=searches)
                path.write_text(json.dumps(row)+"\n")
                result = subprocess.run([sys.executable, str(runner), "--path", str(path)],
                                        capture_output=True, text=True, check=True)
                self.assertIn(f"Actual Search operations:  {searches}", result.stdout)
                self.assertIn(f"Legacy retrieval denominator:  {legacy}", result.stdout)
