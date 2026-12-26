"""Analyze saved paired B2 cases, with the same rules for development and holdout."""
import argparse
import csv
from collections import Counter, defaultdict

import numpy as np

from analyze_local_v3_b2 import paired
from local_v3_common import RESULTS, rows, sha, write_json

METHODS = ('recent_native', 'recent_matched', 'graph_v1_native', 'graph_v1_matched', 'bm25', 'hybrid', 'listwise')


def main(final):
    source = RESULTS / ('cloud_evidence_b2_final_20261215' if final else 'cloud_evidence_b2_dev_combined_20261215')
    data = rows(source / 'cases.jsonl'); judgments = rows(source / 'judged/cases.jsonl')
    assert len(data) == len(judgments) == len({r['case_id'] for r in data}) == 150
    judge = {r['case_id']: r['correctness'] for r in judgments}
    flat = []
    for case in data:
        assert set(case['arms']) == set(METHODS) == set(judge[case['case_id']])
        calls = case['all_calls']
        safety = calls[0] if calls and str(calls[0].get('model', '')).startswith('gpt-6-luna') else {}
        first = case['arms']['recent_native' if final else 'recent_matched']
        embeds = [c for c in first['calls'] if c.get('kind') == 'embedding']
        query = embeds[0] if embeds else {}
        for method in METHODS:
            arm = case['arms'][method]; route = arm['route']; op = route.get('operational_metrics', {})
            gen = route.get('generation_usage', {}); rank = op.get('memory_ranking', {})
            # Count attempted ranking even if a malformed response caused fallback.
            stage = [c for c in arm['calls'] if c.get('kind') == 'embedding' or str(c.get('model', '')).startswith('gpt-6-luna')]
            first_native = method == 'recent_native' and not final
            if (arm is first and query) or (first_native and any(c.get('kind') == 'embedding' for c in stage)):
                stage = stage[1:]
            rank_embed = sum(c.get('input_tokens', 0) for c in stage if c.get('kind') == 'embedding')
            rank_in = sum(c.get('input_tokens', 0) for c in stage if c.get('kind') != 'embedding')
            rank_out = sum(c.get('output_tokens', 0) for c in stage if c.get('kind') != 'embedding')
            # Native supplemental runs have their own shared query, already included in their first arm.
            query_in = query.get('input_tokens', 0) if route.get('rag_retrieval_active') else 0
            safety_tokens = safety.get('input_tokens', 0) + safety.get('output_tokens', 0)
            gen_in, gen_out = gen.get('input_tokens') or 0, gen.get('output_tokens') or 0
            extra_query_s = 0 if arm is first or first_native else query.get('latency_s', 0)
            latency = arm['latency_s'] + safety.get('latency_s', 0) + extra_query_s
            # Standard uncached price estimate. Actual cache discounts and failed requests are unavailable.
            cost = (safety.get('input_tokens', 0)*.10 + safety.get('output_tokens', 0)*.50 +
                    (query_in + rank_embed)*.02 + rank_in*.10 + rank_out*.50 + gen_in*.15 + gen_out*.60) / 1e6
            flat.append({'case_id': case['case_id'], 'method': method, 'question_type': case.get('question_type'),
                'risk_type': case['risk_type'], 'lexical_correct': int(arm['correct']),
                'blind_correct': int(judge[case['case_id']][method]), 'session_recall': arm['session_recall'],
                'memory_tokens': op.get('selected_memory_tokens', 0), 'generation_tokens': gen_in + gen_out,
                'rank_embedding_tokens': rank_embed, 'rank_input_tokens': rank_in, 'rank_output_tokens': rank_out,
                'query_tokens': query_in, 'safety_tokens': safety_tokens,
                'total_online_tokens': gen_in + gen_out + rank_embed + rank_in + rank_out + query_in + safety_tokens,
                'estimated_usd': cost, 'logical_latency_s': latency, 'ranking_status': rank.get('status', 'restricted'),
                'ranking_error': rank.get('error_type')})
    with (source / 'paired.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    by = {m: {r['case_id']: r for r in flat if r['method'] == m} for m in METHODS}
    numeric = ('lexical_correct', 'blind_correct', 'session_recall', 'memory_tokens', 'generation_tokens',
               'rank_embedding_tokens', 'rank_input_tokens', 'rank_output_tokens', 'query_tokens', 'safety_tokens',
               'total_online_tokens', 'estimated_usd', 'logical_latency_s')
    means = {m: {k: float(np.mean([r[k] for r in by[m].values()])) for k in numeric} for m in METHODS}
    ids = sorted(by['listwise']); contrasts = {}
    for m in METHODS:
        if m == 'listwise': continue
        contrasts[m] = {k: paired([by['listwise'][i][k] for i in ids], [by[m][i][k] for i in ids])
                        for k in ('blind_correct', 'lexical_correct', 'session_recall')}
    order = sorted(contrasts, key=lambda m: contrasts[m]['blind_correct']['mcnemar_exact_p'])
    previous = 0
    for n, m in enumerate(order):
        previous = max(previous, min(1, contrasts[m]['blind_correct']['mcnemar_exact_p'] * (len(order) - n)))
        contrasts[m]['blind_correct']['holm_p'] = previous
    strata = {}
    for m in METHODS:
        groups = defaultdict(list)
        for row in by[m].values(): groups[str(row['question_type'])].append(row)
        strata[m] = {k: {'n': len(v), 'blind_accuracy': float(np.mean([r['blind_correct'] for r in v])),
                        'session_recall': float(np.mean([r['session_recall'] for r in v]))} for k, v in groups.items()}
    write_json(source / 'analysis.json', {'designation': 'independent frozen evaluation' if final else 'inspected development',
        'n': 150, 'source_sha256': sha(source / 'cases.jsonl'), 'judge_sha256': sha(source / 'judged/cases.jsonl'),
        'means': means, 'listwise_minus': contrasts, 'by_question_type': strata,
        'risk_counts': dict(Counter(r['risk_type'] for r in data)),
        'ranking_status': dict(Counter(r['ranking_status'] for r in by['listwise'].values())),
        'notes': ['Paired percentile bootstrap with 20,000 resamples, seed 42. Holm family covers six blind correctness contrasts.',
                  'Lexical correctness is the historical scorer. Blind correctness is an automated reference-based proxy.',
                  'Logical online cost assumes standard uncached rates in USD per million tokens, GPT-4o-mini 0.15/0.60, Luna 0.10/0.50, embeddings 0.02.',
                  'Synthetic history indexing and judge calls are excluded from per-arm online metrics. Latency adds shared safety and query stages to measured arm time.']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--final', action='store_true'); main(p.parse_args().final)
