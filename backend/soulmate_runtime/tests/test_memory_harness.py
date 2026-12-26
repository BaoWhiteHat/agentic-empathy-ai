from __future__ import annotations

import unittest
from unittest.mock import patch

from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4


class MemoryHarnessTests(unittest.TestCase):
    def test_candidate_budget_must_exceed_existing_threshold(self):
        with self.assertRaises(ValueError):
            LexicalShortlistListwiseV4(object(), shortlist_size=20)
        with self.assertRaises(ValueError):
            LexicalShortlistListwiseV4(object(), shortlist_size=0)

    def test_should_rank_matches_existing_large_history_gate(self):
        selector = LexicalShortlistListwiseV4(object(), shortlist_size=80)
        self.assertFalse(selector.should_rank([{}] * 20))
        self.assertTrue(selector.should_rank([{}] * 21))

    def test_bm25_top_k_is_passed_to_existing_listwise_selector(self):
        rows = [{"record_id": str(i), "input": f"Earlier note {i} about unrelated topics", "response": "ok",
                 "time": float(i)} for i in range(79)]
        rows.append({"record_id": "answer", "input": "My passport appointment is Tuesday", "response": "ok",
                     "time": 0.0})

        class FakeCached:
            def select(self, query, candidates, **kwargs):
                self.candidate_ids = {row["record_id"] for row in candidates}
                return candidates[:1], {"status": "ranked", "embedding_input_tokens": 123}

        fake = FakeCached()
        with patch("soulmate_runtime.harnesses.memory.CachedOwnerListwiseV3") as cached_type:
            cached_type.return_value.for_user.return_value = fake
            selector = LexicalShortlistListwiseV4(object(), shortlist_size=40)
            selected, metrics = selector.for_user(object(), "owner").select(
                "When is my passport appointment?", rows, question_date="2026-12-16")

        self.assertEqual(len(fake.candidate_ids), 40)
        self.assertIn("answer", fake.candidate_ids)
        self.assertEqual("answer", selected[0]["record_id"])
        self.assertEqual("bm25_top_k", metrics["preselection"])
        self.assertEqual(80, metrics["candidate_count"])
        self.assertEqual(40, metrics["preselection_count"])
        self.assertEqual(123, metrics["embedding_input_tokens"])

    def test_no_lexical_overlap_raises_for_existing_hybrid_fallback(self):
        class FakeCached:
            def select(self, query, candidates, **kwargs):
                raise AssertionError("dense/ranker path must not run")

        with patch("soulmate_runtime.harnesses.memory.CachedOwnerListwiseV3") as cached_type:
            cached_type.return_value.for_user.return_value = FakeCached()
            selector = LexicalShortlistListwiseV4(object(), shortlist_size=30)
            scoped = selector.for_user(object(), "owner")
            rows = [{"record_id": str(i), "input": "A conversation about something else", "response": "Ok"}
                    for i in range(31)]
            with self.assertRaisesRegex(ValueError, "No lexical overlap"):
                scoped.select("Where is the moon?", rows, question_date="2026-12-16")


if __name__ == "__main__":
    unittest.main()
