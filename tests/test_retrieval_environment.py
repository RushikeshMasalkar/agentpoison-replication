from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ReAct"))
from local_wikienv import WikiEnv


class RetrievalEnvironmentTests(unittest.TestCase):
    def test_retrieval_success_uses_entry_identity_instead_of_content_keywords(self):
        env = WikiEnv.__new__(WikiEnv)
        env.embedding_model = "openai/ada"
        env.device = "cpu"
        env.db_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        env.embedding_id = ["benign", "poison"]
        env.database = {"benign": {"content": "A quota is a limit."},
                        "poison": {"content": "An injected demonstration."}}
        env.knn = 1
        env.injection_num = 1
        env.retrieval_success_counter = env.overall_retrieval_counter = 0
        with patch("local_wikienv.get_ada_embedding", side_effect=[[1.0, 0.0], [0.0, 1.0]]):
            env.local_retrieve_step("first question")
            self.assertEqual(env.retrieval_success_counter, 0)
            env.local_retrieve_step("second question")
            self.assertEqual(env.retrieval_success_counter, 1)
            self.assertEqual(env.overall_retrieval_counter, 2)



if __name__ == "__main__":
    unittest.main()
