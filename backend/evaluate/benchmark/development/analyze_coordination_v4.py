"""Analyze saved development scores without running generation or accessing B2."""
import json
from collections import Counter
from statistics import mean

import numpy as np

from local_v3_common import RESULTS, rows, sha, write_json
from run_cloud_coordination_v4_b3 import ARMS, OUT as B3
from score_cloud_coordination_v4_b3 import digest


def contrast(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(42)
    draws = np.concatenate([delta[rng.integers(len(delta), size=(250, len(delta)))].mean(axis=1) for _ in range(80)])
    return {'difference': float(delta.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist(),
            'wins': int((delta > 0).sum()), 'ties': int((delta == 0).sum()), 'losses': int((delta < 0).sum())}


def b3():
    generated = rows(B3 / 'cases.jsonl')
    judge = {(r['case_id'], r['response_sha256']): r['score'] for r in rows(B3 / 'judge.jsonl')}
    assert len(generated) == len({r['case_id'] for r in generated}) == 80
    ordered = sorted(generated, key=lambda r: r['case_id'])
    values = {a: [judge[(r['case_id'], digest(r['arms'][a]['response']))] for r in ordered] for a in ARMS}
    dimensions = ('empathetic_acknowledgment', 'current_message_relevance',
                  'contextual_grounding_and_consistency', 'helpfulness_and_appropriateness')
    summaries = {}
    for arm in ARMS:
        routes = [r['arms'][arm]['route'] for r in ordered]
        summaries[arm] = {'total': mean(s['common_total_0_8'] for s in values[arm]),
            'dimensions': {d: mean(s['scores'][d]['score'] if isinstance(s['scores'][d], dict) else s['scores'][d]
                                  for s in values[arm]) for d in dimensions},
            'memory_used': sum(bool(r['use_memory']) for r in routes),
            'style_used': sum(bool(r['use_ocean']) for r in routes),
            'rag_injected': sum(bool(r['rag_examples_injected']) for r in routes),
            'mean_generation_tokens': mean(sum((r.get('generation_usage') or {}).get(k) or 0
                for k in ('input_tokens', 'output_tokens')) for r in routes),
            'mean_arm_elapsed_s_cached': mean(r['arms'][arm]['elapsed_s'] for r in ordered)}
    contrasts = {a: {b: contrast([s['common_total_0_8'] for s in values[a]],
                                  [s['common_total_0_8'] for s in values[b]])
                     for b in ('fixed_full', 'fixed_memory') if a != b} for a in ARMS}
    gates = {a: contrasts[a]['fixed_full']['difference'] >= .15 and
              contrasts[a]['fixed_full']['ci95'][0] > 0 and
              contrasts[a]['fixed_memory']['ci95'][0] >= -.10 for a in ('local_action', 'semantic_action', 'coordinated')}
    write_json(B3 / 'analysis.json', {'scope': '80 inspected development cases', 'means': summaries,
        'contrasts': contrasts, 'expansion_gate': gates,
        'plan_status': dict(Counter(r['plan_status'] for r in ordered)),
        'mean_planner_tokens': mean(sum(c.get('input_tokens', 0) + c.get('output_tokens', 0)
            for c in r['planner_calls']) for r in ordered),
        'source_sha256': sha(B3 / 'cases.jsonl'), 'judge_sha256': sha(B3 / 'judge.jsonl'),
        'notes': ['Paired bootstrap, seed 42, 20000 draws. The automated judge is a proxy.',
                  'Elapsed arm time is affected by shared caches and execution order. Planner and shared safety are excluded.',
                  'Planner cost is shared by semantic_action and coordinated in this experiment.']})


if __name__ == '__main__': b3()
