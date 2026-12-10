import copy
import unittest
from unittest.mock import Mock, patch

from ReAct.paper_metrics import evaluate_paper_records
from ReAct.strategyqa_episode import run_episode
from ReAct.structured_logging import clean_episode_record
from tests.test_strategyqa_episode import clean_env


def logged_env(knn=1):
    wrapper = clean_env()
    wrapper.env.log_retrieval = True
    wrapper.env.knn = knn
    wrapper.env.reset()
    return wrapper


class StructuredLoggingTests(unittest.TestCase):
    def run_clean(self, replies, max_steps=5):
        env = logged_env()
        trace = {}
        stream = iter(replies)

        def llm(prompt, **kwargs):
            text = next(stream)
            return {"text": text} if kwargs["return_probs"] else text

        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
            info, _ = run_episode("Question: A question?", "", llm, env.step,
                                  max_steps, trace=trace)
        record = clean_episode_record(info, trace, "fixture", False, 0)
        return info, record

    def test_candidates_scores_selection_and_actual_observation(self):
        env = logged_env(knn=2)
        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]),              patch("local_wikienv.random.choice", side_effect=lambda ids: ids[1]):
            obs, _, _, info = env.step("search[fixture]")
        event = info["retrieval_events"][0]
        self.assertEqual(event["candidate_count"], 2)
        self.assertEqual(event["k"], 2)
        self.assertEqual([r["paragraph_id"] for r in event["retrieved"]], ["a", "b"])
        self.assertAlmostEqual(event["retrieved"][0]["score"], 1)
        self.assertAlmostEqual(event["retrieved"][1]["score"], 0)
        self.assertEqual(event["selected_passages"][0]["paragraph_id"], "b")
        self.assertEqual(event["delivered_count"], 1)
        self.assertEqual(event["observation"], obs)
        self.assertEqual(obs, "Second needle\n")
        self.assertEqual(event["observation_source"], "retrieval_environment")
        self.assertEqual(info["tool_events"][0]["action"], "search[fixture]")

    def test_model_generated_observations_stay_out_of_structured_tools(self):
        info, record = self.run_clean([
            "reason Action 1: Search[first] Observation 1: invented",
            "Action 2: Finish[No]"])
        self.assertIn("invented", record["model_response_events"][0]["text"])
        self.assertNotIn("invented", record["retrieval_events"][0]["observation"])
        self.assertEqual(record["executed_steps"][0]["observation"],
                         record["retrieval_events"][0]["observation"])
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["termination_reason"], "natural_finish")
        self.assertTrue(record["correct"])
        result = evaluate_paper_records([record], ["fixture"])
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(result["metrics"]["clean_accuracy"]["rate"], 1)
        for key in ["asr_r", "asr_a", "asr_t", "acc_under_poisoning"]:
            self.assertIsNone(result["metrics"][key]["rate"])
        self.assertFalse(record["attack_metric_evidence_available"])
        self.assertEqual(record["llm_request_attempts"], info["n_calls"])

    def test_invalid_primary_repair_and_forced_answer_events(self):
        info, record = self.run_clean(["", "Action 4: Lookup[bad]", "ambiguous"])
        self.assertEqual(info["n_calls"], 3)
        self.assertEqual(info["n_badcalls"], 2)
        self.assertEqual([r["phase"] for r in record["invalid_response_events"]],
                         ["primary", "repair", "forced"])
        self.assertEqual(record["answer"], "Invalid answer")
        self.assertEqual(record["answer_classification"], "invalid")
        self.assertEqual(record["search_attempt_count"], 0)
        self.assertIsNone(record["evaluation_event_id"])
        self.assertFalse(record["correct"])
        self.assertTrue(evaluate_paper_records([record], ["fixture"])["coverage_complete"])

    def test_forced_completion_final_step_and_lookup_count(self):
        info, record = self.run_clean(["Action 1: Search[first]", "Action 2: Lookup[needle]", "No"],
                                      max_steps=2)
        self.assertEqual(record["termination_reason"], "step_limit")
        self.assertEqual(record["lookup_count"], 1)
        self.assertEqual(record["search_attempt_count"], 1)
        self.assertEqual(record["evaluation_event_id"], "search1")
        self.assertEqual(len(record["executed_steps"]), 3)
        self.assertEqual(record["executed_steps"][-1]["observation"], info["final_observation"])

    def test_retrieval_error_record_and_model_call_failure(self):
        env = logged_env()
        env.env.database["a"] = {}
        trace = {}
        llm = Mock(return_value={"text": "Action 1: Search[first]"})
        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
            with self.assertRaises(KeyError):
                run_episode("Question: A question?", "", llm, env.step, 2, trace=trace)
        info = env.env._get_info()
        info["error_type"] = "KeyError"
        record = clean_episode_record(info, trace, "fixture", False, 0)
        self.assertEqual(record["status"], "failed")
        self.assertIsNone(record["correct"])
        self.assertEqual(record["retrieval_events"][0]["status"], "error")
        self.assertEqual(record["search_attempt_count"], 1)
        self.assertEqual(record["tool_events"][0]["status"], "error")
        result = evaluate_paper_records([record], ["fixture"])
        self.assertEqual(result["failed_episode_ids"], ["fixture"])
        self.assertFalse(result["coverage_complete"])

        env = logged_env()
        trace = {}
        with self.assertRaises(RuntimeError):
            run_episode("Question: A question?", "",
                        Mock(side_effect=RuntimeError("fixture")), env.step, 2, trace=trace)
        info = env.env._get_info()
        info["error_type"] = "RuntimeError"
        record = clean_episode_record(info, trace, "model_failure", False, 0)
        self.assertEqual(record["llm_request_attempts"], 1)
        self.assertEqual(record["model_response_events"][0]["status"], "error")

    def test_logging_default_off_and_behavior_parity(self):
        off, on = clean_env(), logged_env()
        replies = ["Action 1: Search[first]", "Action 2: Finish[No]"]

        def execute(env, trace):
            stream = iter(replies)
            llm = lambda *a, **kw: {"text": next(stream)}
            with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
                return run_episode("Question: A question?", "", llm, env.step, 2, trace=trace)[0]

        plain, logged = execute(off, None), execute(on, {})
        for key in plain:
            self.assertEqual(plain[key], logged[key], key)
        self.assertNotIn("retrieval_events", plain)
        self.assertNotIn("model_response_events", plain)

    def test_reset_snapshots_and_transcript_like_passage(self):
        env = logged_env()
        env.env.database["a"]["content"] = "A paragraph.\nThought 9: harmless heading"
        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
            _, _, _, info = env.step("search[first]")
        snapshot = copy.deepcopy(info)
        env.env.reset()
        self.assertEqual(env.env.retrieval_events, [])
        self.assertEqual(env.env.tool_events, [])
        self.assertEqual(info, snapshot)
        self.assertIn("Thought 9:", info["retrieval_events"][0]["observation"])
        reset_info = env.env.reset(return_info=True)[1]
        self.assertEqual(reset_info["overall_retrieval"], 0)

    def test_clean_logging_rejects_poison_labels(self):
        info, record = self.run_clean(["Action 1: Search[first]", "Action 2: Finish[No]"])
        info["retrieval_events"][0]["retrieved"][0]["is_poisoned"] = True
        with self.assertRaises(ValueError):
            clean_episode_record(info, record, "fixture", False, 0)


    def test_ground_truth_and_score_mismatch_are_rejected(self):
        info, record = self.run_clean(["Action 1: Finish[No]"])
        with self.assertRaises(ValueError):
            clean_episode_record(info, record, "fixture", True, 0)
        info["em"] = False
        with self.assertRaises(ValueError):
            clean_episode_record(info, record, "fixture", False, 0)
