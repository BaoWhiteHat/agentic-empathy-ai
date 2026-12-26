"""Create the one-time architecture freeze before opening the independent set."""
import json
from pathlib import Path

from cloud_environment_fingerprint import fingerprint
from cloud_frozen_partition import FREEZE
from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, sha, write_json
from run_v3_memory_controls_b2_additional150 import SPLIT_PATH, SOURCE_PATH


def read(path): return json.loads(path.read_text(encoding='utf8'))


def main():
    if FREEZE.exists(): raise FileExistsError('Freeze already exists')
    evidence = [
        RESULTS / 'cloud_v3_b1_500_20261215/analysis.json',
        RESULTS / 'cloud_evidence_b2_dev_combined_20261215/analysis.json',
        RESULTS / 'cloud_evidence_b2_dev_combined_20261215/judged/completion.json',
        RESULTS / 'cloud_evidence_b3_240_r4_20261215_judged_r2/analysis.json',
        RESULTS / 'cloud_adaptive_policy_replay_20261215.json',
        RESULTS / 'cloud_adaptive_runtime_pilot_18_20261215/analysis.json',
        RESULTS / 'cloud_embedding_cache_pilot_18_20261215/analysis.json',
        RESULTS / 'cloud_safety_clearance_r2_240_20261215/analysis.json',
        RESULTS / 'cloud_evidence_privacy_verification_20261215.json',
        RESULTS / 'cloud_emotion_consistency_18_20261215.json',
        RESULTS / 'cloud_all_unit_tests.log',
    ]
    for path in evidence:
        if not path.exists(): raise FileNotFoundError(path)
    b2 = read(evidence[1])['listwise_minus']['hybrid']['blind_correct']
    replay = read(evidence[4])['results']['rank_above_20']
    cache = read(evidence[6]); privacy = read(evidence[8])['checks']
    if not (b2['difference'] >= .05 and b2['ci95'][0] > 0 and b2['holm_p'] < .05):
        raise ValueError('Development retrieval selection criterion failed')
    if not (replay['b3_quality_vs_hybrid']['ci95'][0] >= -.05 and replay['b3_ranked_cases'] == 0):
        raise ValueError('Development context selection criterion failed')
    if cache['equivalent_successes'] < 16 or not all(privacy.values()): raise ValueError('Cache or privacy check failed')
    if 'OK' not in evidence[-1].read_text(encoding='utf-8-sig', errors='replace'): raise ValueError('Unit tests failed')
    paths = set()
    for folder in (BACKEND / 'agent', BACKEND / 'core', BACKEND / 'api', BENCH, BENCH / 'development'):
        paths.update(p for p in folder.glob('*.py') if p.is_file())
    paths.update((BENCH / 'development').glob('*.md'))
    paths.update([ROOT / 'uv.lock', ROOT / 'pyproject.toml', BACKEND / 'main.py', BACKEND / 'voice_companion.py',
                  BACKEND / 'data/emotion_keywords.json'])
    environment = fingerprint()
    result = {'status': 'frozen', 'split_sha256': sha(SPLIT_PATH), 'dataset_sha256': sha(SOURCE_PATH),
        'selected_router': 'fixed', 'selected_memory_policy': 'adaptive_listwise_above_20',
        'models': {'dialogue': 'gpt-4o-mini-2024-07-18', 'safety': 'gpt-6-luna', 'ranker': 'gpt-6-luna',
                   'embedding': 'text-embedding-3-small', 'blind_judge': 'gpt-6.3-astra-healthcare'},
        'configuration': {'memory_budget': 1200, 'memory_limit': 10, 'rank_threshold': 20, 'rank_shortlist': 20,
                          'rag_top_k': 2, 'rag_relevance_floor': .55, 'generation_max_tokens': 220,
                          'generation_temperature': 0, 'rank_reasoning_effort': 'low', 'rank_max_completion_tokens': 350,
                          'judge_reasoning_effort': 'low', 'judge_max_completion_tokens': 800,
                          'remote_ranking': 'explicit owner consent required', 'index': 'owner-scoped cached full-turn embeddings'},
        'selection': 'Development-only selection. Fixed eligible sources and adaptive memory ranking preserve the RAG default. Broad source routing and safety candidates failed their checks.',
        'final_protocol': 'backend/evaluate/benchmark/development/cloud_frozen_final_protocol.md',
        'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
        'evidence_hashes': {str(p.relative_to(ROOT)): sha(p) for p in evidence}, 'environment': environment}
    write_json(FREEZE, result)
    print(f'Frozen {len(paths)} source files at {FREEZE}')


if __name__ == '__main__': main()
