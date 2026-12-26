import os
import unittest

from soulmate_runtime.experiments.support import ARMS, B1, B1_EMOTIONS, B3, cases
from soulmate_runtime.experiments.score import factorial_contrasts, usage_summary


class ExperimentSplitTests(unittest.TestCase):
    def require_fixtures(self, *paths):
        missing = [path.name for path in paths if not path.is_file()]
        if missing and os.getenv("SOULMATE_REQUIRE_TEST_ASSETS") != "1":
            self.skipTest("Requires restricted benchmark fixtures: " + ", ".join(missing))
        self.assertFalse(missing, "Missing restored fixtures: " + ", ".join(missing))

    def test_b3_extension_is_disjoint_and_covers_remaining_cases(self):
        self.require_fixtures(B3)
        first = {case['case_id'] for case in cases('b3')}
        extension = {case['case_id'] for case in cases('b3_extension')}
        self.assertEqual(len(first), 80)
        self.assertEqual(len(extension), 160)
        self.assertFalse(first & extension)
        self.assertEqual(len(first | extension), 240)
        self.assertEqual(ARMS['b3'], ARMS['b3_extension'])

    def test_b1_extension_excludes_all_luna_pilot_cases(self):
        self.require_fixtures(B1, B1_EMOTIONS)
        pilot = {case['case_id'] for case in cases('b1')}
        extension = {case['case_id'] for case in cases('b1_extension')}
        self.assertEqual(len(pilot), 96)
        self.assertEqual(len(extension), 404)
        self.assertFalse(pilot & extension)
        self.assertEqual(len(pilot | extension), 500)

    def test_usage_summary_separates_cache_and_reasoning_tokens(self):
        summary = usage_summary([{'kind': 'language', 'input_tokens': 100,
            'cached_input_tokens': 20, 'cache_write_tokens': 10,
            'output_tokens': 40, 'reasoning_output_tokens': 10, 'latency_s': 1.5}])
        self.assertEqual(summary['uncached_input_tokens'], 70)
        self.assertEqual(summary['cached_input_tokens'], 20)
        self.assertEqual(summary['cache_write_tokens'], 10)
        self.assertEqual(summary['reasoning_output_tokens'], 10)
        self.assertAlmostEqual(summary['estimated_usd'], 28.45 / 1_000_000)

    def test_factorial_contrasts_retain_paired_main_effects(self):
        values = {'base': [1, 2], 'examples': [2, 3],
                  'specific_skill': [4, 5], 'skill_examples': [6, 8]}
        result = factorial_contrasts(values)
        self.assertAlmostEqual(result['skill_main_effect']['difference'], 3.75)
        self.assertAlmostEqual(result['example_main_effect']['difference'], 1.75)
        self.assertAlmostEqual(result['interaction']['difference'], 1.5)


if __name__ == '__main__':
    unittest.main()
