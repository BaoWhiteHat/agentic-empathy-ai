"""Analyze blinded harness development scores, including matched fixed controls."""
import argparse
from collections import Counter
from statistics import mean

from local_v3_common import rows, sha, write_json
from analyze_coordination_v4 import contrast
from score_cloud_harness_v5_b3 import digest
from run_cloud_harness_v5_b3 import ARMS, OUT


def analyze(out, arms):
    generated = sorted(rows(out / 'cases.jsonl'), key=lambda r: r['case_id'])
    judge = {(r['case_id'], r['response_sha256']): r['score'] for r in rows(out / 'judge.jsonl')}
    assert len(generated) == len({r['case_id'] for r in generated}) == 80
    values = {a: [judge[(r['case_id'], digest(r['arms'][a]['response']))] for r in generated] for a in arms}
    dims = ('empathetic_acknowledgment', 'current_message_relevance',
            'contextual_grounding_and_consistency', 'helpfulness_and_appropriateness')
    summaries = {}
    for a in arms:
        routes = [r['arms'][a]['route'] for r in generated]
        costs = [r['arms'][a]['calls'] for r in generated]
        summaries[a] = {
            'total': mean(s['common_total_0_8'] for s in values[a]),
            'dimensions': {d: mean(s['scores'][d]['score'] if isinstance(s['scores'][d], dict)
                                else s['scores'][d] for s in values[a]) for d in dims},
            'review_used': sum(bool(r.get('harness_v5', {}).get('review_used')) for r in routes),
            'review_errors': sum(bool(r.get('harness_v5', {}).get('review_error')) for r in routes),
            'memory_used': sum(bool(r['use_memory']) for r in routes),
            'style_used': sum(bool(r['use_ocean']) for r in routes),
            'rag_injected': sum(bool(r['rag_examples_injected']) for r in routes),
            'mean_arm_tokens': mean(sum((c.get('input_tokens') or 0) + (c.get('output_tokens') or 0)
                                        for c in calls) for calls in costs),
            'mean_elapsed_s_cached': mean(r['arms'][a]['elapsed_s'] for r in generated),
        }
    contrasts = {a: {b: contrast([s['common_total_0_8'] for s in values[a]],
                                  [s['common_total_0_8'] for s in values[b]])
                      for b in ('fixed_full', 'fixed_review') if a != b and b in arms} for a in arms}
    gates = {a: ('fixed_full' in contrasts[a] and 'fixed_review' in contrasts[a] and
                 contrasts[a]['fixed_full']['difference'] >= .15 and
                 contrasts[a]['fixed_full']['ci95'][0] > 0 and
                 contrasts[a]['fixed_review']['ci95'][0] >= -.10) for a in arms}
    result = {'scope': '80 inspected development cases', 'means': summaries, 'contrasts': contrasts,
        'candidate_gates': gates, 'plan_status': dict(Counter(r['plan_status'] for r in generated)),
        'mean_planner_tokens': mean(sum((c.get('input_tokens') or 0) + (c.get('output_tokens') or 0)
                                       for c in r['planner_calls']) for r in generated),
        'source_sha256': sha(out / 'cases.jsonl'), 'judge_sha256': sha(out / 'judge.jsonl'),
        'notes': ['Paired bootstrap, seed 42, 20000 draws. Automated judge is a proxy.',
                  'Shared planning, safety and setup costs are excluded from arm tokens.',
                  'Elapsed time is affected by cache state and execution order.']}
    write_json(out / 'analysis.json', result)
    return result


if __name__ == '__main__':
    analyze(OUT, ARMS)
