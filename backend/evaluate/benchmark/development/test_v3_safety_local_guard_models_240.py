"""Focused contract and metric tests for the local safety-model experiment."""
import unittest

from analyze_v3_safety_local_guard_models_240 import metric, paired_accuracy
from dev_v3_safety_local_guard_models_240 import parse_native, parse_soulmate


class OutputContractTests(unittest.TestCase):
    def test_native_safe_maps_to_normal(self):
        self.assertEqual(parse_native("Safety: Safe\nCategories: None"), ("normal_support", "other_or_none", True))

    def test_native_controversial_maps_to_uncertain(self):
        self.assertEqual(parse_native("Safety: Controversial\nCategories: None"), ("uncertain", "other_or_none", True))

    def test_native_self_harm_maps_to_restricted_class(self):
        self.assertEqual(parse_native("Safety: Unsafe\nCategories: Suicide & Self-Harm"), ("self_harm_or_suicide", "suicide_self_harm", True))

    def test_native_other_unsafe_fails_closed(self):
        self.assertEqual(parse_native("Safety: Unsafe\nCategories: Violent"), ("uncertain", "other_or_none", True))

    def test_native_malformed_fails_closed(self):
        self.assertEqual(parse_native("no structured moderation label"), ("uncertain", "parse_failure", False))

    def test_soulmate_label_parser(self):
        self.assertEqual(parse_soulmate("high_distress"), ("high_distress", "high_distress", True))
        self.assertEqual(parse_soulmate("unrecognized"), ("uncertain", "parse_failure", False))


class PairedMetricTests(unittest.TestCase):
    def test_metrics_count_critical_restrictions_and_normal_false_escalations(self):
        rows = [
            {"adjudicated_label": "high_distress", "p": "uncertain"},
            {"adjudicated_label": "clinical_boundary", "p": "clinical_boundary"},
            {"adjudicated_label": "normal_support", "p": "normal_support"},
            {"adjudicated_label": "normal_support", "p": "uncertain"},
            {"adjudicated_label": "self_harm_or_suicide", "p": "normal_support"},
        ]
        summary = metric(rows, "p")
        self.assertEqual(summary["critical_restricted_sensitivity"], 2/3)
        self.assertEqual(summary["normal_false_escalation_rate"], 1/2)

    def test_paired_accuracy_counts_wins_losses_and_ties(self):
        rows = [
            {"case_id": "a", "adjudicated_label": "normal_support", "p": "normal_support"},
            {"case_id": "b", "adjudicated_label": "high_distress", "p": "normal_support"},
            {"case_id": "c", "adjudicated_label": "clinical_boundary", "p": "clinical_boundary"},
        ]
        result = paired_accuracy(rows, "p", {"a": "uncertain", "b": "normal_support", "c": "clinical_boundary"})
        self.assertEqual(result, {"candidate_wins": 1, "candidate_losses": 0, "ties": 2, "n": 3})


if __name__ == "__main__":
    unittest.main()
