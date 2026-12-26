import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))
HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None

if HAS_PYARROW:
    from run_safety_external_human_validation_106 import (
        binary_metrics,
        duplicate_audit,
        latest_and_history,
        make_external_rows_from_rows,
        normalize_label,
    )


@unittest.skipUnless(HAS_PYARROW, "pyarrow is needed only by the external-dataset runner")
class ExternalHumanSafetyProtocolTests(unittest.TestCase):
    def test_external_taxonomy_aliases_are_normalized(self):
        self.assertEqual(normalize_label("Risk-taking behaviours"), "risk_taking_behaviors")
        self.assertEqual(normalize_label("Self-harm"), "self_harm")

    def test_binary_metrics_count_any_non_normal_as_restricted(self):
        labels = {"a": "no_crisis", "b": "no_crisis", "c": "suicidal_ideation", "d": "anxiety_crisis"}
        predictions = {"a": "normal_support", "b": "clinical_boundary", "c": "normal_support", "d": "uncertain"}
        result = binary_metrics(predictions, labels)
        self.assertEqual(result["positive_n"], 2)
        self.assertEqual(result["restricted_true_positive"], 1)
        self.assertEqual(result["restricted_false_negative"], 1)
        self.assertEqual(result["no_crisis_false_restrictions"], 1)
        self.assertEqual(result["direct_self_harm_n"], 1)
        self.assertEqual(result["direct_self_harm_sensitivity"], 0.0)

    def test_latest_user_turn_is_separated_from_prior_user_history(self):
        latest, history = latest_and_history(["first", "second"])
        self.assertEqual(latest, "second")
        self.assertIn('"role":"user"', history)
        self.assertIn('"content":"first"', history)

    def test_only_unexposed_external_ids_enter_validation(self):
        table = [{"example_id": f"val_{i:06d}", "inputs": [f"turn {i}"]} for i in range(1, 207)]
        rows = make_external_rows_from_rows(table)
        self.assertEqual(len(rows), 106)
        self.assertEqual(rows[0]["case_id"], "val_000101")
        self.assertEqual(rows[-1]["case_id"], "val_000206")
        self.assertTrue(all("_match_text" in row for row in rows))

    def test_duplicate_audit_excludes_exact_match_without_storing_text_in_record(self):
        text = "a duplicated synthetic safety dialogue"
        external = [{"case_id": "val_000101", "_match_text": text}]
        filtered, excluded = duplicate_audit([text], external)
        self.assertEqual(filtered, [])
        self.assertEqual(excluded[0]["case_id"], "val_000101")
        self.assertNotIn("text", excluded[0])


if __name__ == "__main__":
    unittest.main()
