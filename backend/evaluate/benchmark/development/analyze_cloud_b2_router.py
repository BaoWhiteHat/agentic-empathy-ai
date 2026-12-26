"""Paired lexical analysis of the B2 routing diagnostic."""
from statistics import mean
from analyze_local_v3_b2 import paired
from local_v3_common import RESULTS, rows, sha, write_json

out = RESULTS / 'cloud_evidence_b2_router_150_20261215'
data = rows(out / 'cases.jsonl')
assert len(data) == len({r['case_id'] for r in data}) == 150
write_json(out / 'analysis.json', {'scope': 'same 150 inspected development cases',
    'source_sha256': sha(out / 'cases.jsonl'), 'full_accuracy': mean(r['full_correct'] for r in data),
    'agentic_accuracy': mean(r['agentic_correct'] for r in data),
    'agentic_minus_full': paired([r['agentic_correct'] for r in data], [r['full_correct'] for r in data]),
    'memory_suppressed': sum(r['full_memory'] and not r['agentic_memory'] for r in data),
    'new_generations': sum(not r['response_reused'] for r in data),
    'note': 'Same saved listwise evidence and no user-supplied profile. Full corresponds to the fixed listwise arm. Only changed prompts were generated.'})
