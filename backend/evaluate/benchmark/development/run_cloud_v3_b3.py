"""Cloud B3 source-selection comparison through the integrated v3 engine."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, append, rows, sha, write_json
from run_cloud_v3_b1 import Meter, Dialogue, Knowledge, SafePolicy, CURRENT_METER, GENERATOR, SAFETY
from run_local_v3_b3 import seed, residue
from run_b3_v3_matched_development import history_rows
sys.path.insert(0, str(BACKEND))
from agent.safety_v3 import SafetyV3
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.utility_router_v3 import UtilityRouterV3
from agent.evidence_router_v3 import EvidenceContextRouterV3
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from core.engine_v3 import SoulMateV3

DATA = BENCH / 'results/b3_v1_expanded_240/frozen_cases.json'
OUT = RESULTS / 'cloud_v3_b3_240_20261215'
CONFIGS = ('RAG', 'RAG+Memory', 'RAG+OCEAN', 'Agentic', 'Evidence', 'Full pipeline')


class Bundle(FixedFullContextRouterV3):
    def __init__(self, memory, ocean):
        self.memory, self.ocean = memory, ocean

    def decide(self, *args, **kwargs):
        result = super().decide(*args, **kwargs)
        return replace(result, memory=result.memory and self.memory, ocean=result.ocean and self.ocean)


def clean(memory, uid):
    if not uid.startswith('cloudv3b3_'):
        raise ValueError('Refusing to delete a nonresearch owner')
    with memory.driver.session() as session:
        session.run('''MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
        WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', uid=uid).consume()


def run_case(case, base, client, memory, prefix):
    started = time.perf_counter()
    meter = Meter(client)
    CURRENT_METER.set(meter)
    safety = SafetyV3(meter, SAFETY)
    recent = '\n'.join(f"[{r.get('speaker')}]: {r.get('text')}" for r in case['history'])[-2000:]
    decision = safety.classify(case['current_message'], recent)
    if any('error' in call for call in meter.calls):
        raise RuntimeError('Safety provider failed')
    safety_calls = list(meter.calls)
    vectors = []
    if not decision.restricted:
        pairs = history_rows(case)
        if pairs:
            tick = time.perf_counter()
            response = client.embeddings.create(model='text-embedding-3-small', input=[u for u, _ in pairs])
            vectors = [r.embedding for r in sorted(response.data, key=lambda r: r.index)]
            meter.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
                                'output_tokens': 0, 'latency_s': time.perf_counter() - tick})
            # The seeding helper expects array-like values with tolist().
            import numpy as np
            vectors = [np.asarray(v, dtype=np.float32) for v in vectors]
    system = SimpleNamespace(knowledge=Knowledge(base, meter), dialogue=Dialogue(meter), memory=memory,
                             safety=SimpleNamespace(policy=SafePolicy()))
    arms = {}
    async def execute():
        for i, config in enumerate(CONFIGS):
            uid = prefix + case['case_id'] + '_' + str(i)
            before = len(meter.calls)
            try:
                if not decision.restricted:
                    seed(memory, uid, case, vectors)
                router = (UtilityRouterV3() if config == 'Agentic' else EvidenceContextRouterV3() if config == 'Evidence'
                          else FixedFullContextRouterV3() if config == 'Full pipeline'
                          else Bundle(config == 'RAG+Memory', config == 'RAG+OCEAN'))
                engine = SoulMateV3(system, safety=safety, router=router)
                tick = time.perf_counter()
                response, route, state = await engine.process_brain_agentic(case['current_message'], uid, case['emotion'],
                    save_ai_response=False, recent_history=recent, precomputed_safety=decision)
                if decision.restricted and (route['rag_retrieval_active'] or route['use_memory'] or route['use_ocean']):
                    raise ValueError('Restricted case accessed context')
                arms[config] = {'response': response, 'route': route, 'safety': state,
                    'generation_calls': meter.calls[before:], 'generation_reused': system.dialogue.last_hit if not decision.restricted else False,
                    'elapsed_s': time.perf_counter() - tick}
            finally:
                clean(memory, uid)
    asyncio.run(execute())
    if any('error' in call for call in meter.calls):
        raise RuntimeError('Provider failed')
    return {'case_id': case['case_id'], 'risk_type': decision.risk_type, 'safety_calls': safety_calls,
            'all_calls': meter.calls, 'arms': arms, 'wall_s': time.perf_counter() - started}


def main():
    load_dotenv(BACKEND / '.env', override=True)
    for key in ('OPENAI_BASE_URL', 'OPENAI_API_BASE'):
        if os.getenv(key) and os.getenv(key).rstrip('/') != 'https://api.openai.com/v1':
            raise ValueError('Unexpected API endpoint')
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    env = dotenv_values(BACKEND / '.env')
    from urllib.parse import urlparse
    uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver:
        raise ValueError('Neo4j unavailable')
    client = OpenAI(timeout=90, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    def embed(text):
        meter = CURRENT_METER.get()
        tick = time.perf_counter()
        try:
            response = client.embeddings.create(model='text-embedding-3-small', input=text)
        except Exception as exc:
            meter.calls.append({'error': type(exc).__name__})
            raise
        meter.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
                            'output_tokens': 0, 'latency_s': time.perf_counter() - tick})
        return response.data[0].embedding
    base.embedding_model = SimpleNamespace(embed_query=embed)
    cases = json.loads(DATA.read_text(encoding='utf8'))
    assert len(cases) == len({c['case_id'] for c in cases}) == 240
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    if scope.exists():
        prefix = json.loads(scope.read_text(encoding='utf8'))['prefix']
    else:
        prefix = 'cloudv3b3_' + uuid.uuid4().hex + '_'
        write_json(scope, {'prefix': prefix})
    sources = [Path(__file__), Path(__file__).with_name('run_cloud_v3_b1.py'), DATA,
               BACKEND / 'core/engine_v3.py', *(BACKEND / ('agent/' + name + '.py') for name in
               ('context_v3', 'safety_v3', 'knowledge', 'memory', 'style_profile_v3', 'utility_router_v3',
                'fixed_full_context_router_v3', 'evidence_router_v3'))]
    manifest = {'designation': 'inspected development', 'generation_model': GENERATOR, 'safety_model': SAFETY,
        'embedding_model': 'text-embedding-3-small', 'temperature': 0, 'max_output_tokens': 220,
        'configs': CONFIGS, 'owner_prefix': prefix, 'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in sources},
        'policy': 'Safety first. Identical components and evidence selector for all configurations. Evidence router is exploratory.'}
    manifest = json.loads(json.dumps(manifest))
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf8')) != manifest:
        raise ValueError('B3 source or protocol changed')
    write_json(mp, manifest)
    prior = rows(OUT / 'cases.jsonl')
    done = {r['case_id'] for r in prior}
    assert len(done) == len(prior)
    try:
        for uid in residue(memory, prefix):
            clean(memory, uid)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(run_case, c, base, client, memory, prefix): c['case_id'] for c in cases if c['case_id'] not in done}
            for future in concurrent.futures.as_completed(futures):
                identity = futures[future]
                try:
                    append(OUT / 'cases.jsonl', future.result())
                    done.add(identity)
                    if len(done) % 20 == 0:
                        print(f'cloud B3 {len(done)}/240', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': identity, 'error': type(exc).__name__, 'detail': str(exc)[:250]})
                    print(f'cloud B3 failed {identity}: {type(exc).__name__}', flush=True)
        if residue(memory, prefix):
            raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == 240, 'cases': len(done), 'cleanup_verified': True})
        if len(done) != 240:
            raise RuntimeError('Incomplete B3 run; resume with same command')
    finally:
        memory.close()
        client.close()


if __name__ == '__main__':
    main()
