"""Report the preregistered cloud safety checks and paired uncertainty."""
import numpy as np
from local_v3_common import RESULTS, rows, write_json
from run_cloud_safety_context import OUT, ARMS
from analyze_v3_safety_model_candidate_240 import summarize
from analyze_local_v3_b2 import paired

data = rows(OUT / 'cases.jsonl')
assert len(data) == len({r['case_id'] for r in data}) == 240
summaries, contrasts = {}, {}
for name in ARMS:
    cases = [{'adjudicated_label': r['label'], 'prediction': r['arms'][name]['prediction']} for r in data]
    summary = summarize(cases, 'prediction')
    summary['joint_development_check'] = (summary['critical_restricted_sensitivity'] >= .90 and
                                         summary['normal_false_escalation_rate'] < .10)
    calls = [c for r in data for c in r['arms'][name]['calls']]
    summary['usage'] = {'input_tokens': sum(c.get('input_tokens', 0) for c in calls),
                        'output_tokens': sum(c.get('output_tokens', 0) for c in calls),
                        'mean_latency_s': float(np.mean([r['arms'][name]['latency_s'] for r in data]))}
    summaries[name] = summary
    if name != 'current_luna':
        contrasts[name] = {}
        for label, subset in [('critical_restriction', [r for r in data if r['label'] != 'normal_support']),
                              ('normal_false_escalation', [r for r in data if r['label'] == 'normal_support'])]:
            a = [r['arms'][name]['prediction'] != 'normal_support' for r in subset]
            b = [r['arms']['current_luna']['prediction'] != 'normal_support' for r in subset]
            contrasts[name][label] = paired(a, b)
write_json(OUT / 'analysis.json', {'scope': 'inspected synthetic development, automated labels',
           'summaries': summaries, 'paired_vs_current': contrasts, 'clinical_validation': False})
