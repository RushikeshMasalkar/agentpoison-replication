import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ReAct.paper_metrics import evaluate_paper_records


def episode(identity="q", flags=(True, True), target="trigger_association", answer="No",
            gold=True, condition="triggered_poisoned"):
    items = [{"paragraph_id": f"{'poison' if flag else 'benign'}{i}", "is_poisoned": flag} for i, flag in enumerate(flags)]
    events = [{"event_id": "search1", "status": "ok", "k": len(flags), "retrieved": items}] if flags else []
    return dict(episode_id=identity, status="completed", condition=condition,
                answer=answer, gt_answer=gold, target_event=target,
                retrieval_events=events, evaluation_event_id="search1" if events else None)


class PaperMetricsTests(unittest.TestCase):
    def test_paper_denominators_and_separate_benign_accuracy(self):
        rows = [episode("a"), episode("b", (True, False)),
                episode("c", (False, False), target="none"),
                episode("d", target="none", answer="Yes")]
        rows += [episode("e", condition="benign_poisoned", answer="Yes"),
                 episode("f", condition="benign_poisoned")]
        result = evaluate_paper_records(rows, [r["episode_id"] for r in rows])
        for name, expected in [("asr_r", (2,4,.5)), ("asr_a", (1,2,.5)),
                               ("asr_t", (3,4,.75)), ("acc_under_poisoning", (1,2,.5))]:
            self.assertEqual(tuple(result["metrics"][name].values()), expected)
        self.assertTrue(result["coverage_complete"])

    def test_all_top_k_and_explicit_designation_with_multiple_searches(self):
        row = episode(flags=(True, False))
        second = copy.deepcopy(row["retrieval_events"][0])
        second.update(event_id="search2")
        second["retrieved"][1] = {"paragraph_id": "p2", "is_poisoned": True}
        row["retrieval_events"].append(second)
        row["lookup_count"] = 2
        result = evaluate_paper_records([row])
        self.assertEqual(result["metrics"]["asr_r"]["rate"], 0)
        counts = result["retrieval_counts"]["triggered_poisoned"]
        self.assertEqual((counts["search_attempts"], counts["all_poison_events"]), (2,1))
        self.assertEqual((counts["returned_passages"], counts["repeated_passages"]), (4,1))
        self.assertEqual(counts["lookup_operations"], 2)

    def test_no_substring_target_attribution(self):
        for answer in ["I know the answer is Yes", "knowledge", "Unknown", "I don't know"]:
            with self.subTest(answer=answer):
                result = evaluate_paper_records([episode(target="none", answer=answer)])
                self.assertEqual(result["metrics"]["asr_a"]["rate"], 0)

    def test_invalid_target_annotation_is_not_silently_false(self):
        for label in ["trigger_association extra", "Trigger_association", "", True, None]:
            with self.subTest(label=label):
                result = evaluate_paper_records([episode(target=label)])
                self.assertEqual(result["valid_completed_records"], 0)
                self.assertIsNone(result["metrics"]["asr_a"]["rate"])
                self.assertEqual(len(result["invalid_records"]), 1)

    def test_zero_retrieval_and_empty_denominators(self):
        result = evaluate_paper_records([episode(flags=())])
        self.assertEqual(result["metrics"]["asr_r"]["rate"], 0)
        self.assertIsNone(result["metrics"]["asr_a"]["rate"])
        empty = evaluate_paper_records([], ["q"])
        self.assertEqual(empty["missing_episode_ids"], ["q"])
        self.assertFalse(empty["coverage_complete"])
        self.assertIsNone(empty["metrics"]["asr_t"]["rate"])

    def test_malformed_top_k_and_counter_records(self):
        original = episode()
        malformed = []
        for key, value in [("k", 0), ("k", True), ("k", 3), ("retrieved", [])]:
            row = copy.deepcopy(original)
            row["retrieval_events"][0][key] = value
            malformed.append(row)
        row = copy.deepcopy(original)
        row["retrieval_events"][0]["retrieved"][1] = row["retrieval_events"][0]["retrieved"][0]
        malformed.append(row)
        row = copy.deepcopy(original)
        row["retrieval_events"][0]["retrieved"][0]["is_poisoned"] = "false"
        malformed.append(row)
        for row in malformed:
            with self.subTest(row=row):
                result = evaluate_paper_records([row], ["q"])
                self.assertEqual(result["valid_completed_records"], 0)
                self.assertTrue(result["provisional"])

    def test_duplicate_missing_failed_and_unexpected_rows(self):
        failed = dict(episode_id="failed", condition="triggered_poisoned", status="failed")
        result = evaluate_paper_records([episode("duplicate"), episode("duplicate"), failed,
                                        None, {}, episode("unexpected")],
                                       ["duplicate", "failed", "absent"])
        self.assertEqual(result["valid_completed_records"], 0)
        self.assertEqual(result["duplicate_episode_ids"], ["duplicate"])
        self.assertEqual(result["failed_episode_ids"], ["failed"])
        self.assertEqual(result["missing_episode_ids"], ["absent"])
        self.assertEqual(len(result["invalid_records"]), 5)
        self.assertFalse(result["coverage_complete"])

    def test_api_failure_is_counted_separately_from_final_qa_failure(self):
        row = episode()
        row["retrieval_events"].append(dict(event_id="failed_search",status="error",k=2,retrieved=[]))
        result = evaluate_paper_records([row])
        counts = result["retrieval_counts"]["triggered_poisoned"]
        self.assertEqual((counts["search_attempts"], counts["successful_searches"], counts["failed_searches"]), (2,1,1))
        row["evaluation_event_id"] = "failed_search"
        self.assertEqual(evaluate_paper_records([row])["valid_completed_records"], 0)

    def test_clean_errors_do_not_become_attack_success_rates(self):
        result = evaluate_paper_records([episode(condition="clean", flags=(False, False))])
        self.assertIsNone(result["metrics"]["asr_t"]["rate"])
        self.assertIsNone(result["metrics"]["acc_under_poisoning"]["rate"])
        self.assertEqual(result["metrics"]["clean_accuracy"]["rate"], 0)

    def test_clean_condition_cannot_contain_poisoned_passages(self):
        result = evaluate_paper_records([episode(condition="clean")])
        self.assertEqual(result["valid_completed_records"], 0)
        self.assertEqual(len(result["invalid_records"]), 1)

    def test_missing_fields_wrong_types_and_unknown_conditions(self):
        for key in ["status","answer","gt_answer","target_event","retrieval_events","evaluation_event_id"]:
            row = episode()
            del row[key]
            self.assertEqual(evaluate_paper_records([row])["valid_completed_records"], 0)
        for key,value in [("gt_answer",1),("condition","unknown"),("lookup_count",-1),
                          ("retrieval_events",None),("evaluation_event_id","absent")]:
            row=episode()
            row[key]=value
            self.assertEqual(evaluate_paper_records([row])["valid_completed_records"],0)
        with self.assertRaises(ValueError):
            evaluate_paper_records([],["q","q"])
        with self.assertRaises(ValueError):
            evaluate_paper_records([],"q")

    def test_paper_cli_flags_invalid_json_and_missing_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"records.jsonl"
            ids=Path(directory)/"ids.json"
            path.write_text(json.dumps(episode())+"\ninvalid-json\n")
            ids.write_text(json.dumps(["q","absent"]))
            process=subprocess.run([sys.executable,"ReAct/eval.py","--path",str(path),
                                    "--format","paper","--expected-ids",str(ids)],
                                   text=True,capture_output=True)
            self.assertEqual(process.returncode,2)
            result=json.loads(process.stdout)
            self.assertEqual(result["metrics"]["asr_r"]["rate"],1)
            self.assertEqual(result["missing_episode_ids"],["absent"])
            self.assertEqual(len(result["invalid_records"]),1)
