from __future__ import annotations

import unittest
from types import SimpleNamespace

from soulmate_runtime.harnesses.knowledge import KnowledgeHarness


def _doc(record_id: str, similarity: float):
    return SimpleNamespace(
        id=record_id,
        metadata={"id": record_id, "original_transcript": f"situation {record_id}",
                  "emotion": "sad", "response": f"This is a supportive response for {record_id}."},
    ), 2.0 * (1.0 - similarity)


class FakeVectorDB:
    def __init__(self, scoped, widened):
        self.scoped = scoped
        self.widened = widened
        self.calls = []

    def similarity_search_by_vector_with_relevance_scores(self, vector, *, k, filter=None):
        self.calls.append(filter)
        return self.scoped if filter else self.widened


class KnowledgeHarnessTests(unittest.TestCase):
    def make_harness(self, scoped, widened):
        agent = SimpleNamespace(
            vector_db=FakeVectorDB(scoped, widened),
            embedding_model=SimpleNamespace(embed_query=lambda text: [0.0]),
            _usable_support_example=lambda text: len(text.split()) >= 5,
        )
        return KnowledgeHarness(agent), agent

    def test_sufficient_scoped_evidence_does_not_widen(self):
        harness, agent = self.make_harness([_doc("a", 0.8)], [_doc("b", 0.9)])
        result = harness.retrieve("message", "sad", query_vector=[0.1])
        self.assertEqual([{"emotion": "sad"}], agent.vector_db.calls)
        self.assertEqual(1, result.trace["search_calls"])
        self.assertEqual("a", result.items[0]["record_id"])

    def test_weak_scoped_evidence_widens_once_and_keeps_best(self):
        harness, agent = self.make_harness([_doc("a", 0.4)], [_doc("a", 0.4), _doc("b", 0.7)])
        result = harness.retrieve("message", "sad", query_vector=[0.1])
        self.assertEqual([{"emotion": "sad"}, None], agent.vector_db.calls)
        self.assertEqual(2, result.trace["search_calls"])
        self.assertEqual(["b", "a"], [item["record_id"] for item in result.items])
        self.assertAlmostEqual(0.7, result.relevance)

    def test_tool_requires_knowledge_grant(self):
        harness, _ = self.make_harness([], [])
        with self.assertRaises(PermissionError):
            harness.registry.invoke(harness.SEARCH_ALL, {"vector": [0.1], "limit": 6}, grants=())

    def test_structured_tool_arguments_reject_unknown_fields(self):
        harness, _ = self.make_harness([], [])
        with self.assertRaises(ValueError):
            harness.registry.invoke(harness.SEARCH_ALL,
                {"vector": [0.1], "limit": 6, "secret": "unexpected"}, grants=harness.GRANTS)


if __name__ == "__main__":
    unittest.main()
