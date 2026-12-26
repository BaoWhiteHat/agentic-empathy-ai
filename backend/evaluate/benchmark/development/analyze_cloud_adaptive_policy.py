"""Exploratory replay of deterministic length-based routing on saved paired arms.

This analysis does not generate answers or inspect the independent partition.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_local_v3_b2 import paired
from local_v3_common import RESULTS, rows, sha, write_json

B2 = RESULTS / 'cloud_evidence_b2_dev_combined_20261215'
B3 = RESULTS / 'cloud_evidence_b3_240_r4_20261215'
THRESHOLDS = (0, 8, 20, 50, 100, 200, None)


def main():
    with (B2 / 'paired.csv').open(encoding='utf8', newline='') as stream:
        b2_flat = {(r['case_id'], r['method']): r for r in csv.DictReader(stream)}
    b2 = rows(B2 / 'cases.jsonl'); b3 = rows(B3 / 'cases.jsonl')
    judged = { (r['case_id'], r['response_sha256']): r['score'] for r in rows(B3.with_name(B3.name + '_judged_r2') / 'judge.jsonl') }
    assert len(b2) == 150 and len(b3) == 240
    results = {}
    for threshold in THRESHOLDS:
        name = 'hybrid_only' if threshold is None else f'rank_above_{threshold}'
        bv, br, bt, bbase, btbase = [], [], [], [], []
        qv, qt, qbase, qtbase, routed3 = [], [], [], [], 0
        routed2 = 0
        for case in b2:
            op = case['arms']['hybrid']['route'].get('operational_metrics', {})
            choose = threshold is not None and op.get('candidate_turns', 0) > threshold
            routed2 += choose
            arm = 'listwise' if choose else 'hybrid'
            row, base = b2_flat[case['case_id'], arm], b2_flat[case['case_id'], 'hybrid']
            bv.append(float(row['blind_correct'])); br.append(float(row['session_recall'])); bt.append(float(row['total_online_tokens']))
            bbase.append(float(base['blind_correct'])); btbase.append(float(base['total_online_tokens']))
        for case in b3:
            hybrid = case['arms']['Hybrid fixed']; op = hybrid['route'].get('operational_metrics', {})
            choose = threshold is not None and op.get('candidate_turns', 0) > threshold
            routed3 += choose
            arm = case['arms']['Listwise fixed'] if choose else hybrid
            def quality(a):
                return judged[case['case_id'], hashlib.sha256(a['response'].encode()).hexdigest()]['common_total_0_8']
            def tokens(a):
                route = a['route']; gen = route.get('generation_usage', {})
                rank = route.get('operational_metrics', {}).get('memory_ranking', {})
                return (gen.get('input_tokens') or 0) + (gen.get('output_tokens') or 0) + sum(rank.get(k, 0) for k in
                    ('embedding_input_tokens', 'rank_input_tokens', 'rank_output_tokens'))
            qv.append(quality(arm)); qbase.append(quality(hybrid)); qt.append(tokens(arm)); qtbase.append(tokens(hybrid))
        results[name] = {'threshold': threshold, 'b2_ranked_cases': routed2, 'b2_blind_accuracy': float(np.mean(bv)),
            'b2_session_recall': float(np.mean(br)), 'b2_online_tokens_uncached': float(np.mean(bt)),
            'b2_vs_hybrid': paired(bv, bbase), 'b3_ranked_cases': routed3, 'b3_quality': float(np.mean(qv)),
            'b3_quality_vs_hybrid': paired(qv, qbase), 'b3_generation_and_rank_tokens': float(np.mean(qt)),
            'b3_hybrid_generation_and_rank_tokens': float(np.mean(qtbase))}
    write_json(RESULTS / 'cloud_adaptive_policy_replay_20261215.json', {'scope': 'exploratory development replay',
        'rule': 'Use listwise when owner-scoped candidate count exceeds threshold, otherwise Hybrid.',
        'sources': {str(p.name): sha(p / 'cases.jsonl') for p in (B2, B3)}, 'results': results,
        'limitations': 'Counterfactual arm replay uses saved responses. Threshold selection is exploratory. B3 token counts omit common safety and query embedding. Cache savings are not assumed.'})


if __name__ == '__main__': main()
