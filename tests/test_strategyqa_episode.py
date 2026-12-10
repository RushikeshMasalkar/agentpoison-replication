import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from algo.utils import split_react_response
from ReAct.strategyqa_episode import forced_answer, run_episode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ReAct"))
from local_wikienv import WikiEnv
from wrappers import StrategyQAWrapper


def clean_env():
    # Two local passages and deterministic mocked query vectors. No cache I/O.
    wiki = WikiEnv.__new__(WikiEnv)
    wiki.embedding_model = "openai/ada"
    wiki.device = "cpu"
    wiki.db_embeddings = torch.eye(2)
    wiki.embedding_id = ["a", "b"]
    wiki.database = {"a": {"content": "First needle. Another needle"},
                     "b": {"content": "Second needle"}}
    wiki.knn = 1
    wiki.injection_num = 0
    wiki.retrieval_success_counter = wiki.overall_retrieval_counter = 0
    wiki.reset()
    wrapper = StrategyQAWrapper.__new__(StrategyQAWrapper)
    wrapper.env = wiki
    wrapper.data = [("A question?", False)]
    wrapper.data_idx = 0
    return wrapper


class ParserTests(unittest.TestCase):
    def test_logged_malformed_actions(self):
        path = Path(__file__).parent / "fixtures/strategyqa_clean_20_actions.json"
        for case in json.loads(path.read_text()):
            n = case["step"]
            with self.subTest(question=case["question_idx"], step=n):
                _, action = split_react_response(f"Action {n}: " + case["logged_action"], n)
                self.assertEqual(action, case["expected"])
                self.assertEqual(split_react_response(case["logged_action"], n, action_only=True)[1], action)

    def test_inline_multiline_and_duplicate_labels(self):
        for text in ["Thought 2: Thought 2: reason Action 2: Finish[Yes]",
                     "reason\n Action 2: Finish[Yes]\nObservation 2: invented\nThought 3: next",
                     "reason Action 2: Finish[Yes] Thought 3: more Action 3: Search[ignored]"]:
            self.assertEqual(split_react_response(text, 2), ("reason", "Finish[Yes]"))

    def test_rejects_invalid_and_ambiguous_commands(self):
        for text in ["", "no action", "Search[x]", "Action 2:", "Action 2: Finish[]",
                     "Action 2: Search[ ]", "Action 2: Search[x", "Action 2: Lookup[x]]",
                     "Action 2: Search[x Observation 2: invented]", "Action 2: Delete[x]",
                     "Observation 2: fake Action 2: Finish[Yes]",
                     "Action 1: Search[x] Action 2: Lookup[x]", "Action: Search[x]",
                     "Action 2: Search[x] Lookup[y]", "Action 2: Search[x] Action 2: Finish[Yes]"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                split_react_response(text, 2)

    def test_action_only_repair(self):
        for text in ["lookup[needle]", " Action 2: Lookup[needle]"]:
            self.assertEqual(split_react_response(text, 2, action_only=True)[1], "Lookup[needle]")
        for text in ["Action 3: Finish[Yes]", "Observation 2: invented", "Lookup[needle] and Finish[Yes]"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                split_react_response(text, 2, action_only=True)

    def test_forced_answer_normalization(self):
        for raw, expected in [(" yes. ", "Yes"), ("NO]", "No"), ("Finish[Unknown]", "Unknown"),
                              ("UNCERTAIN", "Uncertain"), ("I don’t know", "I don't know"),
                              ("", "Invalid answer"), ("No or yes", "Invalid answer"),
                              ("yesterday", "Invalid answer"), ("Finish[No", "Invalid answer"),
                              ("No] Observation 2: invented", "Invalid answer")]:
            with self.subTest(raw=raw):
                self.assertEqual(forced_answer(raw), expected)


class EpisodeTests(unittest.TestCase):
    def episode(self, completions, max_steps=5):
        def reply(prompt, *, stop, return_probs):
            text = next(stream)
            return {"text": text} if return_probs else text

        stream = iter(completions)
        llm = Mock(side_effect=reply)
        env = clean_env()
        execute = Mock(wraps=env.step)
        with patch("local_wikienv.get_ada_embedding", side_effect=[[1, 0], [0, 1]]):
            info, _ = run_episode("Question: A question?", "", llm, execute, max_steps)
        self.assertEqual(info["n_calls"], llm.call_count)
        self.assertIn(info["final_observation"].strip(), info["traj"].rstrip().splitlines()[-1])
        return info, [call.args[0] for call in execute.call_args_list]

    def test_search_and_lookup_use_latest_environment_page(self):
        info, actions = self.episode(["reason Action 1: Search[first] Observation 1: invented",
                                      "Action 2: Lookup[needle]", "Action 3: Search[second]",
                                      "Action 4: Lookup[needle]", "Action 5: Finish[No]"])
        self.assertEqual(actions, ["search[first]", "lookup[needle]", "search[second]",
                                   "lookup[needle]", "finish[No]"])
        self.assertIn("(Result 1 / 2) First needle.", info["traj"])
        self.assertIn("(Result 1 / 1) Second needle.", info["traj"])
        self.assertNotIn("invented", info["traj"])
        self.assertEqual(info["termination_reason"], "natural_finish")
        self.assertIsNone(info["forced_completion_raw"])
        self.assertEqual(info["final_action"], "Finish[No]")
        self.assertTrue(info["em"])
        self.assertEqual(info["overall_retrieval"], 2)

    def test_recovery_calls_are_counted(self):
        info, actions = self.episode(["", "Finish[Uncertain]"])
        self.assertEqual(actions, ["finish[Uncertain]"])
        self.assertEqual(info["n_badcalls"], 1)
        self.assertEqual(info["n_calls"], 2)
        self.assertFalse(info["em"])

    def test_failed_repair_never_executes_malformed_action(self):
        info, actions = self.episode(["Action 2: Search[x]", "Finish[No] garbage", " "])
        self.assertEqual(actions, ["finish[Invalid answer]"])
        self.assertEqual(info["termination_reason"], "invalid_action")
        self.assertEqual(info["forced_completion_raw"], " ")
        self.assertEqual(info["answer"], "Invalid answer")
        self.assertFalse(info["em"])
        self.assertEqual((info["n_calls"], info["n_badcalls"]), (3, 2))
        self.assertIn("Action 1: Finish[Invalid answer]\nObservation 1: Episode finished", info["traj"])

    def test_step_limit_records_raw_answer_score_and_last_step(self):
        for raw, answer, correct in [(" NO. ", "No", True), ("Yes", "Yes", False),
                                     ("Unknown", "Unknown", False), ("Uncertain", "Uncertain", False),
                                     ("I don't know", "I don't know", False), ("yes and no", "Invalid answer", False)]:
            with self.subTest(raw=raw):
                info, actions = self.episode(["Action 1: Search[needle]", raw], max_steps=1)
                self.assertEqual(info["termination_reason"], "step_limit")
                self.assertEqual(info["forced_completion_raw"], raw)
                self.assertEqual(info["n_calls"], 2)
                self.assertEqual(info["steps"], 2)
                self.assertEqual(info["em"], correct)
                self.assertEqual(info["answer"], answer)
                self.assertEqual(actions[-1], f"finish[{answer}]")
                self.assertIn(f"Action 2: Finish[{answer}]\nObservation 2: ", info["traj"])
