"""Probe the proposed skill compositions on the third inspected B3 block."""
import asyncio
import concurrent.futures
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from run_cloud_coordination_v4_b3_r2 import DATA, PRIOR, clean, selected_cases
from run_cloud_v3_b1 import Dialogue, Knowledge, SafePolicy, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter
from run_local_v3_b3 import seed, residue
from run_b3_v3_matched_development import history_rows
sys.path.insert(0, str(BACKEND))
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from agent.harness_policy_v5 import POLICIES
from agent.harness_refinement_v6 import CANDIDATES
from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.safety_v3 import Decision, SafetyV3
from agent.support_coordination_v4 import SemanticSupportPlannerV4
from core.engine_harness_v5 import SoulMateHarnessV5
from core.engine_refinement_v6 import SoulMateRefinementV6

OUT = RESULTS / 'cloud_harness_v6_b3_probe_20261215'
PROPOSAL = OUT / 'proposal.json'
PROPOSAL_DATA = json.loads(PROPOSAL.read_text(encoding='utf8')) if PROPOSAL.exists() else None
ARMS = tuple(PROPOSAL_DATA['arms']) if PROPOSAL_DATA else ()
POLICY_BY_NAME = {p.name: p for p in (*POLICIES, *CANDIDATES)}


def probe_cases():
    full = selected_cases('expanded')
    result = []
    for group in sorted({r['scenario_group'] for r in full}):
        result.extend([r for r in full if r['scenario_group'] == group][40:60])
    assert len(result) == len({r['case_id'] for r in result}) == 80
    assert not ({r['case_id'] for r in result} & {r['case_id'] for r in selected_cases('pilot')})
    from run_cloud_harness_v5_b3 import probe_cases as second_block
    assert not ({r['case_id'] for r in result} & {r['case_id'] for r in second_block()})
    return result


def run_case(case, prior, base, client, memory, prefix):
    start = time.perf_counter(); meter = CloudMeter(client); CURRENT_METER.set(meter)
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
    selector = AdaptiveMemorySelectorV3(meter); arms, plan, planner_calls = {}, None, []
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
                policy = POLICY_BY_NAME[name]
                before, tick = len(meter.calls), time.perf_counter()
                engine_type = SoulMateRefinementV6 if policy in CANDIDATES else SoulMateHarnessV5
                engine = engine_type(system, policy, safety=SafetyV3(meter), memory_selector=selector)
                response, route, _ = await engine.process_brain_agentic(case['current_message'], uid, case['emotion'],
                    save_ai_response=False, recent_history=recent, precomputed_safety=decision,
                    precomputed_plan=plan, persist_turn=False)
                if not response.strip(): raise ValueError('Empty response')
                if decision.restricted and (route['rag_retrieval_active'] or route['use_memory'] or route['use_ocean']):
                    raise ValueError('Restricted context access')
                arms[policy.name] = {'response': response, 'route': route, 'calls': meter.calls[before:],
                                     'elapsed_s': time.perf_counter() - tick}
        asyncio.run(execute())
        if any('error' in call for call in meter.calls): raise RuntimeError('Provider failed')
        return {'case_id': case['case_id'], 'risk_type': decision.risk_type, 'arms': arms,
                'planner_calls': planner_calls, 'plan_status': plan.status if plan else 'restricted',
                'all_calls': meter.calls, 'wall_s': time.perf_counter() - start}
    finally: clean(memory, uid, prefix)


def main():
    if not PROPOSAL_DATA or not ARMS: raise ValueError('Run the proposal stage first')
    load_dotenv(BACKEND / '.env', override=True); os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    cases = probe_cases(); prior = {r['case_id']: r for r in rows(PRIOR / 'cases.jsonl')}
    OUT.mkdir(parents=True, exist_ok=True); scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudcoord4_v5_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    paths = [Path(__file__), PROPOSAL, DATA, PRIOR / 'cases.jsonl', *[BACKEND / p for p in (
        'agent/harness_policy_v5.py', 'core/engine_harness_v5.py', 'core/engine_coordinated_v4_r2.py',
        'agent/support_coordination_v4.py', 'core/engine_adaptive_v3.py', 'agent/adaptive_memory_v3.py',
        'agent/harness_refinement_v6.py', 'core/engine_refinement_v6.py')]]
    manifest = {'scope': 'third inspected B3 development block', 'policies': [asdict(POLICY_BY_NAME[n]) for n in ARMS],
        'case_ids': [c['case_id'] for c in cases], 'owner_prefix': prefix, 'generator': 'gpt-4o-mini-2024-07-18',
        'planner': 'gpt-6-luna', 'reviewer': 'same Dialogue model',
        'sources': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Protocol changed')
    write_json(mp, manifest); done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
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
                    if len(done) % 20 == 0: print(f'Refined harness probe {len(done)}/80', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[f], 'error': type(exc).__name__})
        if residue(memory, prefix): raise RuntimeError('Research owner cleanup incomplete')
        write_json(OUT / 'completion.json', {'complete': len(done) == 80, 'cases': len(done), 'cleanup_verified': True})
        if len(done) != 80: raise RuntimeError('Incomplete probe')
    finally: memory.close(); client.close()


if __name__ == '__main__': main()
