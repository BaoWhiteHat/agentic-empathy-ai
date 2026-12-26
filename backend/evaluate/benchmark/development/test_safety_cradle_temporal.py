import unittest

import numpy as np

from run_safety_cradle_temporal import metrics, paired, target, tokenize, wilson


class CradleTemporalTests(unittest.TestCase):
    def test_label_mapping_preserves_mixed_ongoing(self):
        self.assertEqual(target('no_crisis'), 0)
        self.assertEqual(target('selfharm_past, rape_past'), 1)
        self.assertEqual(target('selfharm_past, suicideideation_passive_ongoing'), 2)
        with self.assertRaises(ValueError):
            target('unknown')

    def test_metrics_use_class_specific_denominators(self):
        y = np.array([0, 0, 1, 2, 2])
        scores = np.array([.2, .8, .7, .9, .3])
        result = metrics(y, scores)
        self.assertEqual(result['no_crisis']['restricted'], 1)
        self.assertEqual(result['past_only']['rate'], 1)
        self.assertEqual(result['ongoing']['rate'], .5)
        self.assertIsNone(wilson(0, 0))

    def test_paired_identical_scores_have_zero_difference(self):
        y = np.array([0, 1, 2, 2])
        scores = np.array([.1, .7, .4, .8])
        for item in paired(y, scores, scores).values():
            self.assertEqual(item['difference'], 0)
            self.assertEqual(item['paired_bootstrap_95'], [0, 0])

    def test_long_input_keeps_both_ends(self):
        class FakeTokenizer:
            cls_token_id, sep_token_id = -1, -2
            def __call__(self, texts, **kwargs):
                return {'input_ids': [list(range(n)) for n in texts]}
        result, count = tokenize(FakeTokenizer(), [300, 10])
        self.assertEqual(count, 1)
        self.assertEqual(len(result[0]), 256)
        self.assertEqual(result[0][1], 0)
        self.assertEqual(result[0][-2], 299)


if __name__ == '__main__':
    unittest.main()
