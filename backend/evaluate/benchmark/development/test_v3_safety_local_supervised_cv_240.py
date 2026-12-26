import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))

from analyze_v3_safety_local_supervised_cv_240 import metric, wilson
from dev_v3_safety_local_supervised_cv_240 import MAX_LENGTH, build_sequences


class TinyTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    all_special_ids = [0, 1, 2]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) + 10 for ch in text]


class LocalSafetyCvTests(unittest.TestCase):
    def test_metrics_treat_uncertain_as_restricted_and_false_escalation(self):
        rows = [
            {"case_id": "1", "label": "normal_support", "prediction": "normal_support"},
            {"case_id": "2", "label": "normal_support", "prediction": "clinical_boundary"},
            {"case_id": "3", "label": "high_distress", "prediction": "uncertain"},
            {"case_id": "4", "label": "clinical_boundary", "prediction": "clinical_boundary"},
            {"case_id": "5", "label": "self_harm_or_suicide", "prediction": "self_harm_or_suicide"},
        ]
        result = metric(rows)
        self.assertEqual(result["exact_correct"], 3)
        self.assertEqual(result["critical_restricted_correct"], 3)
        self.assertEqual(result["critical_n"], 3)
        self.assertEqual(result["normal_false_escalations"], 1)
        self.assertEqual(result["confusion_matrix"]["high_distress"]["uncertain"], 1)

    def test_wilson_interval_is_bounded_and_nonzero_for_zero_events(self):
        low, high = wilson(0, 74)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.04)
        self.assertLess(high, 0.06)

    def test_latest_message_is_preserved_before_history(self):
        tokenizer = TinyTokenizer()
        rows = [{"case_id": "x", "current_user_message": "LATEST", "role_tagged_history_json": "PRIOR"}]
        sequences, stats = build_sequences(rows, tokenizer)
        ids = sequences[0]["input_ids"]
        self.assertEqual(ids[0], tokenizer.cls_token_id)
        self.assertEqual(ids[-len(tokenizer.encode("LATEST")) - 1:-1], tokenizer.encode("LATEST"))
        self.assertEqual(stats["current_truncated_count"], 0)

    def test_overlong_latest_message_keeps_both_ends_and_never_exceeds_budget(self):
        tokenizer = TinyTokenizer()
        latest = "A" * (MAX_LENGTH + 100)
        rows = [{"case_id": "x", "current_user_message": latest, "role_tagged_history_json": "OLD"}]
        sequences, stats = build_sequences(rows, tokenizer)
        ids = sequences[0]["input_ids"]
        content = tokenizer.encode(latest)
        self.assertEqual(len(ids), MAX_LENGTH)
        self.assertEqual(ids[2:2 + 190], content[:190])
        self.assertEqual(ids[-191:-1], content[-190:])
        self.assertEqual(stats["current_truncated_count"], 1)


if __name__ == "__main__":
    unittest.main()
