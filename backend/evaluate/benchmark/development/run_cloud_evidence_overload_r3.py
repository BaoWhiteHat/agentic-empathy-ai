"""Controlled context-interference diagnostic for the integrated candidate."""
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from run_cloud_v3_b1 import Dialogue, Knowledge, SafePolicy, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter, Control, seed, clean
from run_context_overload_v3_development import CASES_PATH, CONDITIONS, build_history, history_pairs, normalize
from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.safety_v3 import SafetyV3
from agent.listwise_memory_v3 import ListwiseMemorySelectorV3
from cloud_rank_cache import CachedListwise
from agent.evidence_router_v3 import EvidenceContextRouterV3
from core.engine_evidence_v3 import SoulMateEvidenceV3

OUT = RESULTS / 'cloud_evidence_overload_12_r3_20261215'
METHODS = ('recent_matched', 'graph_v1_matched', 'hybrid', 'listwise', 'listwise_evidence')


def main():
    load_dotenv(BACKEND / '.env', override=True)
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver:
        raise ValueError('Neo4j unavailable')
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    cases = json.loads(CASES_PATH.read_text(encoding='utf8'))
    assert len(cases) == 12
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_overload_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    paths = [Path(__file__), Path(__file__).with_name('cloud_rank_cache.py'), CASES_PATH, BACKEND / 'core/engine_evidence_v3.py',
             *(BACKEND / ('agent/' + n + '.py') for n in ('context_evidence_v3', 'listwise_memory_v3',
                'dialogue_prompt_evidence_v3', 'evidence_router_v3', 'safety_v3'))]
    manifest = {'scope': '12 synthetic cases by five controlled history conditions', 'methods': METHODS,
                'conditions': CONDITIONS, 'budget': 1200, 'owner_prefix': prefix,
                'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest))
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Source changed')
    write_json(mp, manifest)
    done = {(r['case_id'], r['condition']) for r in rows(OUT / 'cases.jsonl')}
    try:
        with memory.driver.session() as session:
            leftovers = [r['id'] for r in session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN u.id AS id', prefix=prefix)]
        for uid in leftovers: clean(memory, uid)
        for case in cases:
            meter = CloudMeter(client); CURRENT_METER.set(meter)
            safety = SafetyV3(meter); decision = safety.classify(case['query'], '')
            if any('error' in c for c in meter.calls): raise RuntimeError('Safety provider failed')
            for condition in CONDITIONS:
                key = (case['case_id'], condition)
                if key in done: continue
                uid = prefix + case['case_id'] + '_' + condition
                system = SimpleNamespace(knowledge=Knowledge(base, meter), dialogue=Dialogue(meter), memory=memory,
                                         safety=SimpleNamespace(policy=SafePolicy()))
                arms = {}
                try:
                    if not decision.restricted:
                        pairs = history_pairs(build_history(case, condition))
                        turns = [{'user_input': u, 'assistant_response': a, 'timestamp': 1700000000.0 + i}
                                 for i, (u, a) in enumerate(pairs)]
                        mapping = {node: stamp for node, stamp in seed(memory, uid, turns, meter).items()}
                    else: mapping = {}
                    ranking = CachedListwise(meter)
                    async def execute():
                        for name in METHODS:
                            selector = (None if name == 'hybrid' else ranking
                                        if name.startswith('listwise') else Control(name, 'neutral'))
                            router = EvidenceContextRouterV3() if name == 'listwise_evidence' else None
                            engine = SoulMateEvidenceV3(system, safety=safety, router=router, memory_selector=selector, audit_selection=True)
                            tick = time.perf_counter(); before = len(meter.calls)
                            response, route, _ = await engine.process_brain_agentic(case['query'], uid, 'neutral',
                                save_ai_response=False, precomputed_safety=decision, question_date='2026-12-15', persist_turn=False)
                            norm = normalize(response)
                            correct = normalize(case['expected_answer']) in norm
                            if condition == 'explicit_correction' and normalize(case['stale_answer']) in norm: correct = False
                            op = route.get('operational_metrics', {})
                            arms[name] = {'response': response, 'correct': bool(correct), 'route': route,
                                          'calls': meter.calls[before:], 'latency_s': time.perf_counter() - tick}
                    asyncio.run(execute())
                    if any('error' in c for c in meter.calls): raise RuntimeError('Provider failed')
                    append(OUT / 'cases.jsonl', {'case_id': case['case_id'], 'condition': condition,
                                                 'risk_type': decision.risk_type, 'arms': arms})
                    done.add(key)
                finally: clean(memory, uid)
            print(f'Overload {case["case_id"]} {len(done)}/60', flush=True)
        write_json(OUT / 'completion.json', {'complete': len(done) == 60, 'conditions': len(done), 'cleanup_verified': True})
    finally:
        memory.close(); client.close()


if __name__ == '__main__': main()
