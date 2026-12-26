import unittest
from agent.context_evidence_v3 import format_memory, token_count
from memory_fix import preserve_updates

def row(i, text):
    return {"record_id": str(i), "time": i, "input": text, "response": ""}

class PreservationTests(unittest.TestCase):
    def test_explicit_update_keeps_commitment(self):
        old = row(1, "I agreed to finish the shift at six.")
        new = row(2, "I now need to leave at five for an appointment.")
        self.assertEqual(preserve_updates([new, old], [old]), [old, new])

    def test_unchanged_selection(self):
        old = row(1, "I prefer short replies.")
        other = row(2, "My bicycle is blue.")
        self.assertEqual(preserve_updates([old, other], [old]), [old])

    def test_unresolved_conflict_retained(self):
        old = row(1, "The meeting is on Tuesday.")
        other = row(2, "I also heard Wednesday, but it is not confirmed.")
        self.assertEqual(preserve_updates([old, other], [old]), [old, other])

    def test_budget_and_limit(self):
        old = row(1, "I agreed to stay.")
        new = row(2, "Actually " + "something " * 100)
        self.assertEqual(preserve_updates([old, new], [old], limit=1), [old])
        self.assertEqual(preserve_updates([old, new], [old],
            token_budget=token_count(format_memory([old]))), [old])

    def test_no_anchor_or_duplicate(self):
        old = row(1, "I agreed to stay.")
        new = row(2, "Actually I need to leave.")
        self.assertEqual(preserve_updates([old, new], []), [])
        self.assertEqual(preserve_updates([old, new], [old, new]), [old, new])

if __name__ == "__main__":
    unittest.main()
