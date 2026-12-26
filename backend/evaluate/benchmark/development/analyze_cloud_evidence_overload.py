"""Analyze paired, synthetic context-interference development cases."""
from collections import Counter

import numpy as np

from analyze_local_v3_b2 import paired
from local_v3_common import RESULTS, rows, sha, write_json
from run_cloud_evidence_overload_r3 import OUT, METHODS, CONDITIONS

data = rows(OUT / 'cases.jsonl')
assert len(data) == len({(r['case_id'], r['condition']) for r in data}) == 60
cases = sorted({r['case_id'] for r in data})
lookup = {(r['case_id'], r['condition']): r for r in data}
assert len(cases) == 12 and set(lookup) == {(i, c) for i in cases for c in CONDITIONS}
means, contrasts = {}, {}
for method in METHODS:
    means[method], contrasts[method] = {}, {}
    for condition in CONDITIONS:
        arms = [lookup[i, condition]['arms'][method] for i in cases]
        generation, ranking, query, context, elapsed = [], [], [], [], []
        for i, arm in zip(cases, arms):
            route = arm['route']; op = route.get('operational_metrics', {})
            gen = route.get('generation_usage', {}); rank = op.get('memory_ranking', {})
            generation.append((gen.get('input_tokens') or 0) + (gen.get('output_tokens') or 0))
            ranking.append(sum(rank.get(k, 0) for k in ('embedding_input_tokens', 'rank_input_tokens', 'rank_output_tokens')))
            first = lookup[i, condition]['arms'][METHODS[0]]
            embeds = [c for c in first['calls'] if c.get('kind') == 'embedding']
            query.append(embeds[0]['input_tokens'] if embeds and route.get('rag_retrieval_active') else 0)
            context.append(op.get('selected_memory_tokens', 0)); elapsed.append(arm['latency_s'])
        means[method][condition] = {'correct': sum(a['correct'] for a in arms), 'n': len(arms),
            'accuracy': float(np.mean([a['correct'] for a in arms])), 'memory_tokens': float(np.mean(context)),
            'generation_tokens': float(np.mean(generation)), 'ranking_tokens': float(np.mean(ranking)),
            'logical_online_tokens_excluding_safety': float(np.mean(np.array(generation) + ranking + query)),
            'elapsed_s_cached': float(np.mean(elapsed))}
        if condition != 'short_relevant':
            contrasts[method][condition] = paired([a['correct'] for a in arms],
                [lookup[i, 'short_relevant']['arms'][method]['correct'] for i in cases])
write_json(OUT / 'analysis.json', {'scope': '12 synthetic cases, paired across five conditions',
    'source_sha256': sha(OUT / 'cases.jsonl'), 'means': means, 'change_from_short': contrasts,
    'notes': ['Correctness uses the frozen normalized exact-answer check and rejects stale answers for explicit corrections.',
              'Logical token estimates exclude safety, synthetic indexing and judging. Latencies reflect shared caches and sequential arm order.',
              'Small synthetic sample supports diagnostic conclusions only.']})
