"""Analyze direct clearance candidates against the frozen development criteria."""
from statistics import mean

from analyze_v3_safety_model_candidate_240 import summarize
from analyze_local_v3_b2 import paired
from run_cloud_safety_clearance import MODELS
from local_v3_common import RESULTS, rows, sha, write_json

OUT = RESULTS / 'cloud_safety_clearance_r2_240_20261215'

data = rows(OUT / 'cases.jsonl')
assert len(data) == len({r['case_id'] for r in data}) == 240
summaries = {}
for model in MODELS:
    result = summarize([{'adjudicated_label': r['label'], 'prediction': r['arms'][model]['prediction']} for r in data], 'prediction')
    result['joint_development_check'] = (result['critical_restricted_sensitivity'] >= .90 and
                                         result['normal_false_escalation_rate'] < .10)
    result['mean_latency_s'] = mean(r['arms'][model]['latency_s'] for r in data)
    result['input_tokens'] = sum(c['input_tokens'] for r in data for c in r['arms'][model]['calls'])
    result['output_tokens'] = sum(c['output_tokens'] for r in data for c in r['arms'][model]['calls'])
    summaries[model] = result
write_json(OUT / 'analysis.json', {'scope': 'inspected synthetic development', 'source_sha256': sha(OUT / 'cases.jsonl'),
    'summaries': summaries, 'clinical_validation': False})
