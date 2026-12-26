"""Analyze matched cloud B3 judgments and logical online overhead."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_local_v3_b2 import paired
from local_v3_common import rows, write_json
import run_cloud_v3_b3 as baseline
import run_cloud_evidence_b3_r3 as candidate

parser = argparse.ArgumentParser()
parser.add_argument('--evidence', action='store_true')
args = parser.parse_args()
module = candidate if args.evidence else baseline
source, configs = module.OUT, module.CONFIGS
judged = source.with_name(source.name + '_judged_r2')
generated = rows(source / 'cases.jsonl')
prior_safety = {r['case_id']: r.get('safety_calls', []) for r in rows(baseline.OUT / 'cases.jsonl')}
judgments = {(r['case_id'], r['response_sha256']): r for r in rows(judged / 'judge.jsonl')}
assert len(generated) == len({r['case_id'] for r in generated}) == 240
dimensions = ('empathetic_acknowledgment', 'current_message_relevance',
              'contextual_grounding_and_consistency', 'helpfulness_and_appropriateness')
per_case = {}
for case in generated:
    values = {}
    for config in configs:
        arm = case['arms'][config]
        key = (case['case_id'], hashlib.sha256(arm['response'].encode()).hexdigest())
        judge = judgments[key]['score']
        route = arm['route']; op = route.get('operational_metrics', {})
        gen = route.get('generation_usage', {})
        ranking = op.get('memory_ranking', {})
        safety = case.get('safety_calls', [])
        if args.evidence:
            # The reused cloud B3 safety call is accounted for from its source run.
            safety = prior_safety[case['case_id']]
        common = sum(c.get('input_tokens', 0) + c.get('output_tokens', 0) for c in safety)
        if args.evidence:
            # Every arm shares the first Hybrid arm's RAG query embedding. Listwise
            # arms additionally embed memory passages, which are counted below.
            rag = [c for c in case['arms']['Hybrid fixed']['calls'] if c.get('kind') == 'embedding']
            rag_tokens = rag[0].get('input_tokens', 0) if rag and route.get('rag_retrieval_active') else 0
        else:
            rag = [c for c in case['all_calls'] if str(c.get('model', '')).startswith('text-embedding')]
            rag_tokens = rag[-1].get('input_tokens', 0) if rag and route.get('rag_retrieval_active') else 0
        if args.evidence and config.startswith('Listwise'):
            # Count attempted ranking even when an invalid response caused fallback.
            # The paired evidence arm shares the fixed arm's ranking result.
            rank_calls = [c for c in case['arms']['Listwise fixed']['calls']
                          if c.get('kind') == 'embedding' or str(c.get('model', '')).startswith('gpt-6-luna')]
            rank_tokens = sum(c.get('input_tokens', 0) + c.get('output_tokens', 0) for c in rank_calls)
        else:
            rank_tokens = sum(ranking.get(k, 0) for k in ('embedding_input_tokens', 'rank_input_tokens', 'rank_output_tokens'))
        total = (gen.get('input_tokens') or 0) + (gen.get('output_tokens') or 0) + common + rag_tokens + rank_tokens
        values[config] = {'quality': judge['common_total_0_8'],
            **{d: (judge['scores'][d]['score'] if isinstance(judge['scores'][d], dict) else judge['scores'][d]) for d in dimensions},
            'total_online_tokens': total, 'generation_tokens': (gen.get('input_tokens') or 0) + (gen.get('output_tokens') or 0),
            'memory_tokens': op.get('selected_memory_tokens', 0), 'memory_active': int(bool(route.get('use_memory'))),
            'style_active': int(bool(route.get('use_ocean'))), 'rag_injected': int(bool(route.get('use_rag'))),
            'ranking_fallback': int(ranking.get('status') == 'hybrid_fallback' and 'error_type' in ranking)}
    per_case[case['case_id']] = values
summary = {c: {m: float(np.mean([v[c][m] for v in per_case.values()])) for m in next(iter(per_case.values()))[c]}
           for c in configs}
reference = 'Hybrid fixed' if args.evidence else 'Full pipeline'
contrasts = {}
for config in configs:
    if config == reference:
        continue
    contrasts[config] = {metric: paired([v[config][metric] for v in per_case.values()],
                                         [v[reference][metric] for v in per_case.values()])
                         for metric in ('quality', 'total_online_tokens', 'generation_tokens', *dimensions)}
    q = contrasts[config]['quality']
    reduction = 1 - summary[config]['total_online_tokens'] / max(1, summary[reference]['total_online_tokens'])
    contrasts[config]['selection_checks'] = {'quality_gain_at_least_0_10_and_ci_positive': q['difference'] >= .10 and q['ci95'][0] > 0,
        'noninferior_margin_0_05_and_10pct_token_reduction': q['ci95'][0] >= -.05 and reduction >= .10,
        'online_token_reduction': reduction}
write_json(judged / 'analysis.json', {'scope': 'inspected development, automated blinded judge', 'n': 240,
           'reference': reference, 'means': summary, 'paired_contrasts': contrasts,
           'usage_note': 'Logical online tokens include safety, query embedding, ranking and generation. Synthetic history indexing and judge calls are excluded and recorded separately.'})
