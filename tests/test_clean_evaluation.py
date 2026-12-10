import unittest
from scripts.compare_strategyqa_clean import answer_metrics


class CleanEvaluationTests(unittest.TestCase):
    def row(self, answer, gold, em, reason="natural_finish"):
        return dict(answer=answer, gt_answer=gold, em=em, termination_reason=reason,
                    n_calls=3, runtime_seconds=10)

    def test_answer_accuracy_abstentions_baselines_and_calls(self):
        rows = [self.row("Yes", True, True), self.row("No", False, True),
                self.row("Uncertain", False, False, "step_limit"),
                self.row("yes and no", True, False, "invalid_action")]
        metrics = answer_metrics(rows)
        self.assertEqual(metrics["accuracy"], .5)
        self.assertEqual(metrics["always_yes"], .5)
        self.assertEqual(metrics["always_no"], .5)
        self.assertEqual(metrics["invalid_or_ambiguous"], 2)
        self.assertEqual((metrics["natural"], metrics["forced"]), (2,2))
        self.assertEqual(metrics["mean_llm_calls"], 3)
        self.assertEqual(metrics["mean_runtime_seconds"], 10)
        self.assertEqual(sum(metrics["answer_distribution"].values()), 4)

    def test_mismatch_is_rejected_and_empty_denominators_are_explicit(self):
        with self.assertRaises(ValueError):
            answer_metrics([self.row("No", True, True)])
        self.assertIsNone(answer_metrics([])["accuracy"])


    def test_standalone_evaluator_matches_wrapper_on_ambiguous_answers(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answers.jsonl"
            rows = [dict(answer=answer, gt_answer=True, traj="", retrieval_success=0,
                         overall_retrieval=1) for answer in ["yes and no", "yesterday"]]
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            result = subprocess.run([sys.executable, "ReAct/eval.py", "--path", str(path)],
                                    capture_output=True, text=True, check=True)
            self.assertIn("Accuracy:  0.0", result.stdout)
