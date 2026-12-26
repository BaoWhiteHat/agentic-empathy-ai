"""Analyze the real integrated adaptive-runtime pilot."""
from collections import Counter
from statistics import mean

from analyze_local_v3_b2 import paired
from local_v3_common import RESULTS, rows, sha, write_json

out = RESULTS / 'cloud_adaptive_runtime_pilot_18_20261215'
data = rows(out / 'cases.jsonl')
prior = {r['case_id']: r for r in rows(RESULTS / 'cloud_evidence_b2_150_r3_20261215/cases.jsonl')}
assert len(data) == len({r['case_id'] for r in data}) == 18
status = Counter(r['arms']['listwise']['route'].get('operational_metrics', {}).get('memory_ranking', {}).get('status', 'restricted') for r in data)
summary = {}
for method in ('hybrid', 'listwise'):
    summary[method] = {'lexical_accuracy': mean(r['arms'][method]['correct'] for r in data),
        'session_recall': mean(r['arms'][method]['session_recall'] for r in data),
        'mean_arm_latency_s': mean(r['arms'][method]['latency_s'] for r in data)}
write_json(out / 'analysis.json', {'scope': '18 hash-selected development cases, real integrated runtime',
    'source_sha256': sha(out / 'cases.jsonl'), 'means': summary, 'adaptive_status': dict(status),
    'adaptive_minus_hybrid_lexical': paired([r['arms']['listwise']['correct'] for r in data],
                                             [r['arms']['hybrid']['correct'] for r in data]),
    'prior_listwise_lexical': mean(prior[r['case_id']]['arms']['listwise']['correct'] for r in data),
    'note': 'Small integration check. Fresh generations and reranking can differ from saved development results. Latencies exclude reused safety and include cold cache.'})
