"""Matched B3 comparison of the integrated listwise and routing candidates."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from run_cloud_v3_b1 import Dialogue, Knowledge, SafePolicy, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter
from run_cloud_v3_b3 import seed, residue
from run_cloud_v3_b3 import DATA
from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from agent.safety_v3 import Decision, SafetyV3
from agent.listwise_memory_v3 import ListwiseMemorySelectorV3
from cloud_rank_cache import CachedListwise
from agent.evidence_router_v3 import EvidenceContextRouterV3
from core.engine_evidence_v3 import SoulMateEvidenceV3

OUT = RESULTS / 'cloud_evidence_b3_240_r3_20261215'
PRIOR = RESULTS / 'cloud_v3_b3_240_20261215/cases.jsonl'
CONFIGS = ('Hybrid fixed', 'Listwise fixed', 'Listwise evidence')


def clean(memory, uid):
    if not uid.startswith('cloudebb3_'):
        raise ValueError('Refusing nonresearch deletion')
    with memory.driver.session() as session:
        session.run('''MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
        WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', uid=uid).consume()


def run_case(case, prior, base, client, memory, prefix):
    start = time.perf_counter()
    meter = CloudMeter(client)
    CURRENT_METER.set(meter)
    decision = Decision(prior['risk_type'], 'reused matched cloud safety decision')
    recent = '\n'.join(f"[{r.get('speaker')}]: {r.get('text')}" for r in case['history'])[-2000:]
    from run_b3_v3_matched_development import history_rows
    pairs = history_rows(case)
    vectors = []
    if not decision.restricted and pairs:
        response = meter.embed(model='text-embedding-3-small', input=[u for u, _ in pairs])
        vectors = [np.asarray(r.embedding, dtype=np.float32) for r in sorted(response.data, key=lambda r: r.index)]
    system = SimpleNamespace(knowledge=Knowledge(base, meter), dialogue=Dialogue(meter), memory=memory,
                             safety=SimpleNamespace(policy=SafePolicy()))
    arms, uid = {}, prefix + case['case_id']
    ranking = CachedListwise(meter)
    try:
        if not decision.restricted:
            seed(memory, uid, case, vectors)
            with memory.driver.session() as session:
                session.run('MATCH (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true', uid=uid).consume()
        async def execute():
            for name in CONFIGS:
                selector = None if name == 'Hybrid fixed' else ranking
                router = EvidenceContextRouterV3() if name == 'Listwise evidence' else None
                engine = SoulMateEvidenceV3(system, safety=SafetyV3(meter), router=router, memory_selector=selector)
                before, tick = len(meter.calls), time.perf_counter()
                response, route, state = await engine.process_brain_agentic(case['current_message'], uid, case['emotion'],
                    save_ai_response=False, recent_history=recent, precomputed_safety=decision, persist_turn=False)
                arms[name] = {'response': response, 'route': route, 'safety': state,
                              'calls': meter.calls[before:], 'elapsed_s': time.perf_counter() - tick}
        asyncio.run(execute())
        if any('error' in c for c in meter.calls):
            raise RuntimeError('Provider failed')
        return {'case_id': case['case_id'], 'risk_type': decision.risk_type, 'arms': arms,
                'all_calls': meter.calls, 'wall_s': time.perf_counter() - start}
    finally:
        clean(memory, uid)


def main():
    load_dotenv(BACKEND / '.env', override=True)
    env = dotenv_values(BACKEND / '.env')
    uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver:
        raise ValueError('Neo4j unavailable')
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    cases = json.loads(DATA.read_text(encoding='utf8'))
    prior = {r['case_id']: r for r in rows(PRIOR)}
    assert len(cases) == len(prior) == 240 and {c['case_id'] for c in cases} == set(prior)
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudebb3_' + uuid.uuid4().hex + '_'
    if not scope.exists():
        write_json(scope, {'prefix': prefix})
    paths = [Path(__file__), Path(__file__).with_name('cloud_rank_cache.py'), DATA, PRIOR, BACKEND / 'core/engine_evidence_v3.py',
             *(BACKEND / ('agent/' + n + '.py') for n in ('context_evidence_v3', 'listwise_memory_v3',
               'dialogue_prompt_evidence_v3', 'evidence_router_v3', 'safety_v3', 'memory', 'knowledge', 'style_profile_v3'))]
    manifest = {'scope': '240 inspected B3 cases', 'configs': CONFIGS, 'generation': 'gpt-4o-mini-2024-07-18',
        'ranker': 'gpt-6-luna', 'safety': 'reused same-case cloud B3 SafetyV3 decision', 'memory_budget': 1200,
        'owner_prefix': prefix, 'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest))
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Source changed after start')
    write_json(mp, manifest)
    saved = rows(OUT / 'cases.jsonl'); done = {r['case_id'] for r in saved}
    assert len(done) == len(saved) and done <= set(prior)
    try:
        for uid in residue(memory, prefix):
            clean(memory, uid)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(run_case, c, prior[c['case_id']], base, client, memory, prefix): c['case_id']
                    for c in cases if c['case_id'] not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                    if len(done) % 20 == 0:
                        print(f'Integrated B3 {len(done)}/240', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:250]})
        if residue(memory, prefix):
            raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == 240, 'cases': len(done), 'cleanup_verified': True})
        if len(done) != 240:
            raise RuntimeError('Incomplete integrated B3')
    finally:
        memory.close(); client.close()


if __name__ == '__main__':
    main()
