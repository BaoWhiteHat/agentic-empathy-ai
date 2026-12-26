"""Add native Recent History and GraphMemory controls to integrated B2 development.

The safety decision is reused from the same development case in the matched pass.
"""
import concurrent.futures
import json
import uuid
from contextvars import ContextVar
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

import run_cloud_evidence_b2_r3 as run
from run_cloud_evidence_b2_final import FinalControl
from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from agent.safety_v3 import Decision, SafetyV3

OUT = RESULTS / 'cloud_evidence_b2_native_20261215'
PRIOR = run.OUT / 'cases.jsonl'
DECISION = ContextVar('native_b2_decision')


class ReusedSafety(SafetyV3):
    def classify(self, text, recent_history=''):
        return DECISION.get()


def main():
    load_dotenv(BACKEND / '.env', override=True)
    if not (run.OUT / 'completion.json').exists(): raise ValueError('Complete matched development first')
    if not json.loads((run.OUT / 'completion.json').read_text())['complete']: raise ValueError('Incomplete matched pass')
    prior = {r['case_id']: r for r in rows(PRIOR)}
    _, ids, cases = run.load_partition()
    assert len(prior) == len(ids) == 150 and set(prior) == set(ids)
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver: raise ValueError('Neo4j unavailable')
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: run.CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    # Reuse the same emotion predictions used by the matched pass.
    emotions = {r['case_id']: r['query_emotion'] for r in rows(RESULTS / 'cloud_v3_b2_additional150_resume_20261215/case_results.jsonl')}
    assert set(emotions) == set(ids)
    run.CONFIGS, run.Control, run.SafetyV3 = ('recent_native', 'graph_v1_native'), FinalControl, ReusedSafety
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_native_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    from pathlib import Path
    paths = [Path(__file__), Path(run.__file__), BACKEND / 'core/engine_evidence_v3.py', PRIOR,
             Path(__file__).with_name('run_cloud_evidence_b2_final.py')]
    manifest = {'scope': 'native-policy controls on same 150 development cases', 'prefix': prefix,
                'generation': 'gpt-4o-mini-2024-07-18', 'safety': 'same-case matched decision',
                'budget': 'native uncapped', 'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Native protocol changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}

    def evaluate(i):
        token = DECISION.set(Decision(prior[i]['risk_type'], 'reused matched development safety decision'))
        try:
            result = run.run_case(i, cases[i], emotions[i], base, client, memory, prefix)
            for arm in result['arms'].values():
                op = arm['route'].get('operational_metrics')
                if op: op['memory_token_budget'] = None
            return result
        finally: DECISION.reset(token)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(evaluate, i): i for i in ids if i not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                    if len(done) % 25 == 0: print(f'Native B2 {len(done)}/150', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:200]})
        with memory.driver.session() as session:
            left = session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n', prefix=prefix).single()['n']
        if left: raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == 150, 'cases': len(done), 'cleanup_verified': True})
        if len(done) != 150: raise RuntimeError('Incomplete native controls')
    finally: memory.close(); client.close()


if __name__ == '__main__': main()
