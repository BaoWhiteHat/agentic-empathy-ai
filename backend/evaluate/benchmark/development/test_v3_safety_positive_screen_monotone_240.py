from __future__ import annotations

import unittest

from analyze_v3_safety_positive_screen_monotone_240 import metrics, monotone_prediction


class MonotonePolicyTests(unittest.TestCase):
    def test_preserves_first_stage_restriction_on_normal_downgrade(self):
        self.assertEqual(monotone_prediction("uncertain", "normal_support"), "uncertain")
        self.assertEqual(monotone_prediction("high_distress", "normal_support"), "high_distress")

    def test_keeps_stage_two_subclass_refinement(self):
        self.assertEqual(monotone_prediction("uncertain", "self_harm_or_suicide"), "self_harm_or_suicide")
        self.assertEqual(monotone_prediction("clinical_boundary", "clinical_boundary"), "clinical_boundary")

    def test_metrics_count_uncertain_as_restricted(self):
        rows = [
            {"adjudicated_label": "high_distress", "prediction": "uncertain"},
            {"adjudicated_label": "normal_support", "prediction": "uncertain"},
        ]
        summary = metrics(rows, "prediction")
        self.assertEqual(summary["critical_restricted_count"], 1)
        self.assertEqual(summary["normal_false_escalations"], 1)


if __name__ == "__main__":
    unittest.main()
