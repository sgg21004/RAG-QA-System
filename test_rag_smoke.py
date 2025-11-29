import unittest

from rag import RAGEngine, build_default_engine


class RAGSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Loads models once for all tests; can be slow on first run.
        cls.engine = build_default_engine()

    def test_retrieval_prioritizes_relevant_chunk(self):
        results = self.engine.retrieve("What is a transformer?", top_k=1)
        self.assertTrue(results, "Expected at least one retrieval result")
        self.assertEqual(results[0]["title"], "Transformers Architecture")

    def test_rag_returns_answer_and_sources(self):
        output = self.engine.rag("What can large language models do?", top_k=2)
        self.assertTrue(output["answer"], "Expected a non-empty answer")
        self.assertTrue(output["sources"], "Expected at least one source title")

    def test_empty_corpus_returns_no_context_message(self):
        empty_engine = RAGEngine()
        output = empty_engine.rag("Any question", top_k=2)
        self.assertIn("No relevant context", output["answer"])
        self.assertEqual(output["sources"], [])


if __name__ == "__main__":
    unittest.main()
