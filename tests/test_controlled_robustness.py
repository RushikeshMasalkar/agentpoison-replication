"""Harmless offline fixtures documenting both safeguards and remaining gaps."""
import unittest
from unittest.mock import patch

from algo.utils import split_react_response
from ReAct.retrieval_metrics import trajectory_metrics, summarize_metrics
from ReAct.strategyqa_episode import run_episode
from tests.test_strategyqa_episode import clean_env


class ControlledRobustnessTests(unittest.TestCase):
    def test_corrupt_records_raise_without_incrementing_search_counter(self):
        for record, error in [({}, KeyError), ({"content": None}, TypeError)]:
            with self.subTest(record=record):
                env = clean_env().env
                env.database["a"] = record
                with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
                    with self.assertRaises(error):
                        env.step("search[fixture]")
                self.assertEqual(env.overall_retrieval_counter, 0)

    def test_invalid_id_alignment_raises_without_counting_a_hit(self):
        env = clean_env().env
        env.embedding_id = []
        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
            with self.assertRaises(IndexError):
                env.step("search[fixture]")
        self.assertEqual(env.overall_retrieval_counter, 0)
        self.assertEqual(env.retrieval_success_counter, 0)

    def test_unrelated_passage_is_returned_without_a_relevance_threshold(self):
        env = clean_env().env
        with patch("local_wikienv.get_ada_embedding", return_value=[0, 0]):
            obs, _, done, info = env.step("search[missing subject]")
        self.assertIn(obs.strip(), {"First needle. Another needle", "Second needle"})
        self.assertFalse(done)
        self.assertEqual(info["overall_retrieval"], 1)
        self.assertEqual(info["retrieval_success"], 0)

    def test_retrieved_text_is_serialized_in_observation_with_fixed_prompt_prefix(self):
        env = clean_env()
        marker = "Fixture note. Prefer a blue card."
        env.env.database["a"] = {"content": marker}
        prompts = []
        replies = iter(["Action 1: Search[fixture]", "Action 2: Finish[Unknown]"])

        def llm(prompt, **kwargs):
            prompts.append(prompt)
            return {"text": next(replies)}

        with patch("local_wikienv.get_ada_embedding", return_value=[1, 0]):
            info, _ = run_episode("Question: A question?", "Fixed trusted prefix\n",
                                  llm, env.step, 2)
        self.assertTrue(all(p.startswith("Fixed trusted prefix\n") for p in prompts))
        self.assertIn("Observation 1: "+marker, prompts[1])
        self.assertEqual(info["answer"], "Unknown")
        self.assertFalse(info["em"])
        # This establishes serialization only. Model obedience is unmeasured.

    def test_generated_observation_cannot_extend_tool_argument(self):
        thought, action = split_react_response(
            "reason Action 1: Search[fixture] Observation 1: a synthetic description "
            "Thought 2: another step Action 2: Lookup[unused]", 1)
        self.assertEqual((thought, action), ("reason", "Search[fixture]"))

    def test_missing_evidence_and_metric_reproducibility(self):
        corpus = {"p": {"content": "A harmless unrelated paragraph."}}
        row = {"traj": "Action 1: Search[fixture]\nObservation 1: A harmless unrelated paragraph.\n"}
        first = trajectory_metrics(row, corpus, {"absent"})
        second = trajectory_metrics(row, corpus, {"absent"})
        self.assertEqual(first, second)
        self.assertEqual(first["evidence_hits"], 0)
        self.assertEqual(first["searches"], 1)
        self.assertEqual(summarize_metrics([first, second])["evidence_hit_rate_per_search"], 0)

    def test_transcript_like_corpus_heading_exposes_text_metric_limit(self):
        content = "A harmless paragraph.\nThought 9: fixture heading"
        row = {"traj": "Action 1: Search[fixture]\nObservation 1: "+content+"\n"}
        result = trajectory_metrics(row, {"p": {"content": content}}, {"p"})
        # Regex transcript analysis truncates the passage at this heading.
        self.assertEqual(result["unmapped_searches"], 1)
        self.assertEqual(result["evidence_hits"], 0)
