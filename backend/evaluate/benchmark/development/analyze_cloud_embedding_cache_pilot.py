"""Summarize all selected cache-pilot cases, including unresolved rank failures."""
from collections import Counter
from statistics import mean, median

from local_v3_common import RESULTS, rows, sha, write_json

out = RESULTS / 'cloud_embedding_cache_pilot_18_20261215'
manifest = __import__('json').loads((out / 'manifest.json').read_text())
data = rows(out / 'cases.jsonl'); errors = rows(out / 'errors.jsonl')
done = {r['case_id'] for r in data}; missing = set(manifest['case_ids']) - done
assert len(done) == len(data) and all(r['same_selected_ids'] for r in data)
assert missing <= {e['case_id'] for e in errors}
def embedded(r, key):
    return sum(c['input_tokens'] for c in r[key] if c.get('kind') == 'embedding')
def embedding_latency(r, key):
    return sum(c['latency_s'] for c in r[key] if c.get('kind') == 'embedding')
write_json(out / 'analysis.json', {'selected': len(manifest['case_ids']), 'equivalent_successes': len(data),
    'unresolved_case_ids': sorted(missing), 'error_attempts': dict(Counter(e['error'] for e in errors)),
    'cold_embedding_tokens_mean': mean(embedded(r, 'cold_calls') for r in data),
    'warm_embedding_tokens_mean': mean(embedded(r, 'warm_calls') for r in data),
    'cold_embedding_s_mean': mean(embedding_latency(r, 'cold_calls') for r in data),
    'warm_embedding_s_mean': mean(embedding_latency(r, 'warm_calls') for r in data),
    'cold_total_s_median': median(r['cold_s'] for r in data),
    'warm_s_excluding_rerank_median': median(r['warm_s_excluding_replayed_rerank'] for r in data),
    'warm_cache_hits_mean': mean(r['warm_metrics']['embedding_cache_hits'] for r in data),
    'source_sha256': sha(out / 'cases.jsonl'),
    'limitations': 'Only successful paired rankings support equivalence. Warm reranking is replayed, so total latency is not directly comparable. Two failures persisted after retry. Index creation and graph storage costs remain.'})
