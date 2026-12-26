"""Analyze the completed cloud B2 checkpoint and original-policy controls."""
import json
import codecs
import csv
import numpy as np
from scipy.stats import binomtest
import analyze_v3_memory_controls_b2_additional150 as analysis
from local_v3_common import RESULTS, write_json

# The historical analyzer spells the UTF-8 BOM codec without the first hyphen.
codecs.register(lambda name: codecs.lookup('utf-8-sig') if name == 'utf8_sig' else None)
_writer = csv.DictWriter
def compatible_writer(stream, fieldnames, **kwargs):
    if 'outcome' in fieldnames:
        fieldnames = list(dict.fromkeys([*fieldnames, 'mean_quality_difference_1_to_5', 'paired_sign_test_p']))
    return _writer(stream, fieldnames=fieldnames, **kwargs)
csv.DictWriter = compatible_writer

out = RESULTS / 'cloud_v3_b2_additional150_resume_20261215'
analysis.OUT_DIR = out
for name, filename in {'INPUT': 'all_results.json', 'ANALYSIS': 'analysis.json', 'SUMMARY_CSV': 'summary.csv',
                       'PAIRED_CSV': 'paired_comparisons.csv', 'PER_CASE_CSV': 'per_case_metrics.csv'}.items():
    setattr(analysis, name, out / filename)
analysis.main()
data = json.loads((out / 'all_results.json').read_text(encoding='utf8'))['results']
comparisons = {}
for method in analysis.METHODS:
    comparisons[method] = {}
    for reference in ('recent_history_native', 'recent_history_budget_matched', 'graphmemory_v1_native',
                      'graphmemory_v1_budget_matched', 'bm25', 'current_hybrid_v3_exact'):
        if method == reference:
            continue
        delta = np.asarray([int(r['exact_answer_correctness'][method]) - int(r['exact_answer_correctness'][reference]) for r in data])
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        comparisons[method][reference] = {'accuracy_difference': float(delta.mean()),
            'paired_bootstrap_95ci': analysis.bootstrap_ci(delta.tolist(), 42), 'wins': wins, 'losses': losses,
            'ties': int((delta == 0).sum()), 'exact_mcnemar_p': float(binomtest(wins, wins+losses, .5).pvalue) if wins+losses else 1.0}
write_json(out / 'original_control_comparisons.json', {'designation': 'supplementary unadjusted paired contrasts',
                                                      'comparisons': comparisons})
