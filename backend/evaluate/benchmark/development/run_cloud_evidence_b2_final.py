"""One-shot, frozen independent B2 evaluation. No tuning follows this run."""
import concurrent.futures
import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

os.environ['HF_HUB_OFFLINE'] = '1'

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI
from cloud_frozen_partition import FREEZE, load
from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
import run_cloud_evidence_b2_r3 as run
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from agent.perception import PerceptionAgent
from agent.evidence_router_v3 import EvidenceContextRouterV3
from core.engine_adaptive_v3 import SoulMateAdaptiveV3
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3

OUT = RESULTS / 'cloud_evidence_b2_final_20261215'
CONFIGS = ('recent_native', 'recent_matched', 'graph_v1_native', 'graph_v1_matched', 'bm25', 'hybrid', 'listwise')
OriginalControl = run.Control


class FinalControl(OriginalControl):
    def select(self, query, records, *, question_date, token_budget, limit):
        if self.method == 'recent_native':
            return list(reversed(sorted(records, key=lambda r: -float(r['time']))[:10])), {'status': 'recent_native'}
        if self.method == 'graph_v1_native':
            turns = [{'record_id': r['record_id'], 'timestamp': r['time'], 'user_input': r['input'],
                      'assistant_response': r['response']} for r in records]
            ids = run.graphmemory_v1_ids(query, turns, self.emotion)
            lookup = {r['record_id']: r for r in records}
            return [lookup[i] for i in ids], {'status': 'graph_v1_native'}
        return super().select(query, records, question_date=question_date, token_budget=token_budget, limit=limit)


def main():
    load_dotenv(BACKEND / '.env', override=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    freeze = json.loads(FREEZE.read_text(encoding='utf8'))
    _, ids, cases = load(True)  # verifies every frozen source before decoding allowlisted payloads
    router = freeze['selected_router']
    if router not in {'fixed', 'evidence'}: raise ValueError('Unknown frozen router')
    if freeze.get('selected_memory_policy') != 'adaptive_listwise_above_20':
        raise ValueError('Unknown frozen memory policy')
    class FrozenEngine(SoulMateAdaptiveV3):
        def __init__(self, *args, **kwargs):
            if router == 'evidence': kwargs['router'] = EvidenceContextRouterV3()
            selector = kwargs.get('memory_selector')
            if selector is not None:
                kwargs['memory_selector'] = AdaptiveMemorySelectorV3(selector.client)
            super().__init__(*args, **kwargs)
    run.CONFIGS, run.Control, run.SoulMateEvidenceV3 = CONFIGS, FinalControl, FrozenEngine
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver: raise ValueError('Neo4j unavailable')
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: run.CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    perception = PerceptionAgent()
    if not perception.use_model: raise ValueError('Frozen emotion model unavailable')
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_final_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    manifest = {'designation': 'independent frozen B2 evaluation', 'freeze_sha256': sha(FREEZE), 'case_count': len(ids),
                'methods': CONFIGS, 'router': router, 'budget': 1200, 'native_uncapped': ['recent_native', 'graph_v1_native'],
                'owner_prefix': prefix, 'final_no_tuning': True,
                'listwise_arm': 'adaptive listwise above 20 candidates, owner consent required'}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Final manifest changed')
    write_json(mp, manifest)
    previous = rows(OUT / 'cases.jsonl'); done = {r['case_id'] for r in previous}
    assert len(done) == len(previous) and done <= set(ids)
    try:
        with memory.driver.session() as session:
            leftovers = [r['id'] for r in session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN u.id AS id', prefix=prefix)]
        for uid in leftovers: run.clean(memory, uid)
        emotions = {i: perception.detect_emotion(str(cases[i]['question']))['emotion'] for i in ids if i not in done}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(run.run_case, i, cases[i], emotions[i], base, client, memory, prefix): i for i in ids if i not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    row = future.result()
                    for method in ('recent_native', 'graph_v1_native'):
                        op = row['arms'][method]['route'].get('operational_metrics')
                        if op: op['memory_token_budget'] = None
                    append(OUT / 'cases.jsonl', row); done.add(jobs[future])
                    if len(done) % 20 == 0: print(f'Frozen B2 {len(done)}/150', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:250]})
        with memory.driver.session() as session:
            count = session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n', prefix=prefix).single()['n']
        if count: raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == 150, 'cases': len(done), 'cleanup_verified': True})
        if len(done) != 150: raise RuntimeError('Incomplete frozen B2; resume unchanged')
    finally:
        memory.close(); client.close()


if __name__ == '__main__': main()
