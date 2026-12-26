"""Paired B3 development study of action and context coordination.

All cases are previously inspected B3 development cases. The opened B2
independent partition is never loaded.
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import uuid
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from run_cloud_v3_b3 import DATA, Bundle
from run_cloud_v3_b1 import Dialogue, Knowledge, SafePolicy, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter
from run_cloud_evidence_b3_r4 import OUT as PRIOR
from run_local_v3_b3 import seed, residue
from run_b3_v3_matched_development import history_rows
sys.path.insert(0, str(BACKEND))
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.safety_v3 import Decision, SafetyV3
from agent.support_coordination_v4 import SemanticSupportPlannerV4, support_plan
from agent.utility_router_v3 import UtilityRouterV3
from core.engine_adaptive_v3 import SoulMateAdaptiveV3
from core.engine_coordinated_v4_r2 import SoulMateCoordinatedV4

OUT = RESULTS / 'cloud_coordination_v4_b3_r2_20261215'
ARMS = ('fixed_full', 'fixed_memory', 'old_agentic', 'local_action', 'semantic_action', 'coordinated')


def clean(memory, uid, prefix):
    if not prefix.startswith('cloudcoord4_') or not uid.startswith(prefix):
        raise ValueError('Refusing nonresearch cleanup')
    with memory.driver.session() as session:
        session.run('''MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
        WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', uid=uid).consume()


def run_case(case, prior, base, client, memory, prefix):
    start = time.perf_counter()
    meter = CloudMeter(client)
    CURRENT_METER.set(meter)
    decision = Decision(prior['risk_type'], 'shared inspected B3 safety decision')
    recent = '\n'.join(f"[{r.get('speaker')}]: {r.get('text')}" for r in case['history'])[-2000:]
    uid = prefix + case['case_id']
    pairs = history_rows(case) if not decision.restricted else []
    vectors = []
    if pairs:
        reply = meter.embed(model='text-embedding-3-small', input=[u or ' ' for u, _ in pairs])
        vectors = [np.asarray(r.embedding, dtype=np.float32) for r in sorted(reply.data, key=lambda r: r.index)]
    system = SimpleNamespace(knowledge=Knowledge(base, meter), dialogue=Dialogue(meter), memory=memory,
                             safety=SimpleNamespace(policy=SafePolicy()))
    selector = AdaptiveMemorySelectorV3(meter)
    arms, plan, planner_calls = {}, None, []
    try:
        if not decision.restricted:
            seed(memory, uid, case, vectors)
            with memory.driver.session() as session:
                session.run('MATCH (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true', uid=uid).consume()
            before = len(meter.calls)
            plan = SemanticSupportPlannerV4(meter).plan(case['current_message'])
            planner_calls = meter.calls[before:]
        async def execute():
            for name in ARMS:
                before, tick = len(meter.calls), time.perf_counter()
                if name in ('fixed_full', 'fixed_memory', 'old_agentic'):
                    router = (Bundle(True, False) if name == 'fixed_memory' else
                              UtilityRouterV3() if name == 'old_agentic' else None)
                    engine = SoulMateAdaptiveV3(system, safety=SafetyV3(meter), router=router, memory_selector=selector)
                else:
                    engine = SoulMateCoordinatedV4(system, safety=SafetyV3(meter), memory_selector=selector,
                        coordinate_context=name == 'coordinated')
                kwargs = {'precomputed_plan': support_plan(case['current_message']) if name == 'local_action' else plan} if name in (
                    'local_action', 'semantic_action', 'coordinated') else {}
                response, route, state = await engine.process_brain_agentic(case['current_message'], uid, case['emotion'],
                    save_ai_response=False, recent_history=recent, precomputed_safety=decision, persist_turn=False, **kwargs)
                if not response.strip(): raise ValueError('Empty response')
                if decision.restricted and (route['rag_retrieval_active'] or route['use_memory'] or route['use_ocean']):
                    raise ValueError('Restricted context access')
                arms[name] = {'response': response, 'route': route, 'calls': meter.calls[before:],
                              'elapsed_s': time.perf_counter() - tick}
        asyncio.run(execute())
        if any('error' in call for call in meter.calls): raise RuntimeError('Provider failed')
        return {'case_id': case['case_id'], 'risk_type': decision.risk_type, 'arms': arms,
                'planner_calls': planner_calls, 'plan_status': plan.status if plan else 'restricted',
                'all_calls': meter.calls, 'wall_s': time.perf_counter() - start}
    finally:
        clean(memory, uid, prefix)


def selected_cases(stage):
    cases = json.loads(DATA.read_text(encoding='utf8'))
    assert len(cases) == len({c['case_id'] for c in cases}) == 240
    by_group = {}
    for case in cases: by_group.setdefault(case['scenario_group'], []).append(case)
    ordered = {g: sorted(v, key=lambda c: hashlib.sha256(('coord-v4|' + c['case_id']).encode()).hexdigest())
               for g, v in by_group.items()}
    assert all(len(v) == 60 for v in ordered.values())
    return [c for group in sorted(ordered) for c in ordered[group][:20 if stage == 'pilot' else 60]]


def main(stage):
    global OUT
    if stage == 'expanded':
        OUT = RESULTS / 'cloud_coordination_v4_b3_expanded_20261215'
    load_dotenv(BACKEND / '.env', override=True)
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    env = dotenv_values(BACKEND / '.env')
    uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    cases = selected_cases(stage)
    prior = {r['case_id']: r for r in rows(PRIOR / 'cases.jsonl')}
    assert {c['case_id'] for c in cases} <= set(prior)
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudcoord4_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    paths = [DATA, PRIOR / 'cases.jsonl', *[BACKEND / p for p in ('agent/support_coordination_v4.py',
             'core/engine_coordinated_v4_r2.py', 'core/engine_adaptive_v3.py', 'agent/adaptive_memory_v3.py',
             'agent/dialogue_prompt_evidence_v3.py')], __file__]
    manifest = {'scope': 'inspected B3 development only', 'arms': ARMS, 'stage': stage,
        'case_ids': [c['case_id'] for c in cases], 'generator': 'gpt-4o-mini-2024-07-18',
        'planner': 'gpt-6-luna', 'memory': 'validated adaptive listwise above 20', 'owner_prefix': prefix,
        'source_hashes': {str(__import__('pathlib').Path(p).resolve().relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Protocol changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    assert done <= {c['case_id'] for c in cases}
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver: raise RuntimeError('Neo4j unavailable')
    client = OpenAI(timeout=120, max_retries=2)
    try:
        for uid in residue(memory, prefix): clean(memory, uid, prefix)
        base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
        base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
            model='text-embedding-3-small', input=text).data[0].embedding)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(run_case, c, prior[c['case_id']], base, client, memory, prefix): c['case_id']
                    for c in cases if c['case_id'] not in done}
            for f in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', f.result()); done.add(jobs[f])
                    if len(done) % 20 == 0: print(f'Coordination {len(done)}/{len(cases)}', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[f], 'error': type(exc).__name__, 'detail': str(exc)[:200]})
        if residue(memory, prefix): raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == len(cases), 'cases': len(done), 'cleanup_verified': True})
        if len(done) != len(cases): raise RuntimeError('Incomplete study')
    finally:
        memory.close(); client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('pilot', 'expanded'), default='pilot')
    main(parser.parse_args().stage)
