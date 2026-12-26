"""Propose, probe and compose using aggregate development evidence only.

The experience store contains policy IDs, metrics and hashes. It never stores
messages, responses, grading prompts, reference answers or holdout data.
"""
import argparse
import json
from pathlib import Path

from local_v3_common import RESULTS, append, rows, sha, write_json
from run_cloud_harness_v5_b3 import OUT as V5

OUT = RESULTS / 'cloud_harness_v6_b3_probe_20261215'
PARENTS = ('action_fixed_review', 'coordinated_no_review', 'coordinated_review', 'coordinated_conditional')


def record(event):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'experience.jsonl'
    if event not in rows(path): append(path, event)


def propose():
    source = V5 / 'analysis.json'; a = json.loads(source.read_text(encoding='utf8'))
    parent = max(PARENTS, key=lambda p: (a['means'][p]['total'], -a['means'][p]['mean_arm_tokens']))
    evidence = {'stage': 'probe_v5', 'source_sha256': sha(source), 'parent': parent,
        'comparisons': {p: {'total': a['means'][p]['total'], 'vs_fixed_full': a['contrasts'][p]['fixed_full'],
            'vs_fixed_review': a['contrasts'][p]['fixed_review'] if p != 'fixed_review' else None}
            for p in PARENTS}}
    record(evidence)
    proposal = {'parent': parent, 'source_sha256': sha(source),
        'arms': ['fixed_full', 'fixed_review', parent, 'targeted_fixed', 'targeted_coordinated',
                 'targeted_conditional', 'targeted_review'],
        'rationale': 'Contrast action-specific skills, context coordination and review depth on a disjoint development block.',
        'selection': 'Highest V5 mean among coordinated/action candidates, with token usage as tie-breaker. Exploratory only.'}
    path = OUT / 'proposal.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != proposal: raise ValueError('Proposal changed')
    if not path.exists(): write_json(path, proposal)
    return proposal


def compose():
    proposal = json.loads((OUT / 'proposal.json').read_text(encoding='utf8'))
    source = OUT / 'analysis.json'; a = json.loads(source.read_text(encoding='utf8'))
    eligible = [p for p in proposal['arms'] if p.startswith('targeted_') and a['candidate_gates'].get(p)]
    choice = max(eligible, key=lambda p: (a['means'][p]['total'], -a['means'][p]['mean_arm_tokens'])) if eligible else None
    result = {'stage': 'compose_v6', 'source_sha256': sha(source), 'eligible': eligible, 'selected': choice,
        'fallback': proposal['parent'], 'decision': 'advance to fresh validation' if choice else 'retain existing parent',
        'contrasts': {p: a['contrasts'][p] for p in proposal['arms'] if p.startswith('targeted_')}}
    record(result); write_json(OUT / 'composition.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=('propose', 'compose'))
    print(json.dumps((propose if p.parse_args().stage == 'propose' else compose)(), indent=2))
