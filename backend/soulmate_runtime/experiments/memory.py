"""Budget-matched Luna B2 development comparison. The final partition is excluded."""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

from ..config import POLICY
from ..runtime import Runtime, make_gateway, usage_scope
from ..safety import LunaSafety
from .common import (BACKEND, BENCH, DEV, OUT, ROOT, append, clean, knowledge, local_memory, manifest,
                     owner_prefix, rows, setup_env, sha, system)
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from run_cloud_evidence_b2 import Control
from run_benchmark_b2_200_revised import prepare_history, score_answer
from longmemeval_selected_case_loader import load_selected_cases

SPLIT = BENCH / 'results/independent_final/b2_longmemeval_s_split_manifest.json'
SOURCE = BACKEND / 'data/LongMemEval/longmemeval_s_cleaned.json'
ARMS = ('recent_matched', 'graph_v1_matched', 'bm25', 'hybrid', 'adaptive')


def select_cases(n):
    split = json.loads(SPLIT.read_text(encoding='utf8'))
    if split['status'] != 'frozen_ids_only_do_not_load_final_questions_or_answers_until_architecture_freeze':
        raise ValueError('Unexpected split status')
    allowed = list(map(str, split['development_case_ids']['additional_150']))
    final = set(map(str, split['independent_final_holdout']['case_ids']))
    if len(set(allowed)) != 150 or set(allowed) & final or sha(SOURCE) != split['source_sha256']:
        raise ValueError('Invalid source or split')
    ids = sorted(allowed, key=lambda x: hashlib.sha256(('luna-b2-dev-1|' + x).encode()).hexdigest())[:n]
    return ids, load_selected_cases(SOURCE, ids)


def seed_history(memory, uid, turns, gateway):
    vectors = []
    for start in range(0, len(turns), 24):
        batch = turns[start:start+24]
        result = gateway.embeddings.create(model=POLICY.embedding_model, input=[t['user_input'] or ' ' for t in batch])
        vectors.extend(r.embedding for r in sorted(result.data, key=lambda x: x.index))
    payload = [{'input': t['user_input'], 'response': t['assistant_response'], 'time': t['timestamp'], 'vector': v}
               for t, v in zip(turns, vectors)]
    with memory.driver.session() as session:
        session.run('MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true', uid=uid).consume()
        return {r['id']: r['time'] for r in session.run('''MATCH (u:User {id:$uid}) UNWIND $turns AS row
            CREATE (u)-[:HAS_TURN]->(t:Turn {user_input:row.input, ai_response:row.response, timestamp:row.time,
            embedding:row.vector, raw_stored:true, risk_level:'low', risk_type:'normal_support'})
            RETURN elementId(t) AS id, t.timestamp AS time''', uid=uid, turns=payload)}


def work(identity, case, gateway, base, memory, prefix):
    uid = prefix + identity; history = prepare_history(case); turns = history['turns']; arms = {}
    try:
        with usage_scope() as shared:
            decision = LunaSafety(gateway).classify(case['question'])
            mapping = seed_history(memory, uid, turns, gateway) if not decision.restricted else {}
        by_time = {float(t['timestamp']): t for t in turns}
        evidence = set(map(str, history['eligible_evidence_session_ids']))
        for arm in ARMS:
            runtime = Runtime(system(base, memory), gateway)
            runtime.engine.audit_selection = True
            if arm in ('recent_matched', 'graph_v1_matched', 'bm25'):
                runtime.engine.memory_selector = Control(arm, 'neutral')
            elif arm == 'hybrid': runtime.engine.memory_selector = None
            tick = time.perf_counter()
            with usage_scope() as usage:
                response, route, _ = asyncio.run(runtime.process_brain_agentic(case['question'], uid, 'neutral',
                    save_ai_response=False, persist_turn=False, precomputed_safety=decision,
                    question_date=case['question_date']))
            selected = [by_time[mapping[x]] for x in route.get('operational_metrics', {}).get('selected_record_ids', [])]
            sessions = {str(t['session_id']) for t in selected}
            arms[arm] = {'response': response, 'correct': bool(score_answer(response, case['answer'])[3]),
                'session_recall': len(sessions & evidence)/max(1, len(evidence)),
                'memory_tokens': route.get('operational_metrics', {}).get('selected_memory_tokens', 0),
                'ranking': route.get('operational_metrics', {}).get('memory_ranking', {}).get('status'),
                'usage': usage, 'elapsed_s': time.perf_counter()-tick}
        return {'case_id': identity, 'question_type': case.get('question_type'), 'risk': decision.risk_type,
                'shared': shared, 'arms': arms}
    finally: clean(memory, uid, prefix)


def run(n, workers):
    setup_env(); ids, cases = select_cases(n); out = OUT / 'b2'; prefix = owner_prefix(out)
    paths = [Path(__file__), SPLIT, ROOT / 'backend/soulmate_runtime/config.py',
             ROOT / 'backend/soulmate_runtime/gateway.py', ROOT / 'backend/soulmate_runtime/safety.py',
             ROOT / 'backend/soulmate_runtime/runtime.py', ROOT / 'backend/core/engine_adaptive_v3.py',
             ROOT / 'backend/agent/adaptive_memory_v3.py', ROOT / 'backend/agent/listwise_memory_v3b.py']
    manifest(out, 'b2_luna_development', paths, {'ids': ids, 'arms': ARMS, 'owner_prefix': prefix,
        'budget': 1200, 'scope': 'additional development allowlist only', 'source_sha256': sha(SOURCE)})
    done = {r['case_id'] for r in rows(out / 'generation.jsonl')}
    gateway, memory = make_gateway(), local_memory()
    base = knowledge(gateway, BACKEND / 'chroma_db_b2_revised')
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(lambda i: work(i, cases[i], gateway, base, memory, prefix), (i for i in ids if i not in done)):
                usage = result['shared'] + [u for a in result['arms'].values() for u in a['usage']]
                if any(u['kind'].endswith('error') for u in usage): raise RuntimeError('Provider failure')
                append(out / 'generation.jsonl', result); done.add(result['case_id'])
                print('B2', len(done), '/', n, flush=True)
    finally: memory.close(); gateway.client.close()
    assert len(done) == n


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=32); p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.n <= 150: raise ValueError('Development size outside allowlist')
    run(args.n, args.workers)
