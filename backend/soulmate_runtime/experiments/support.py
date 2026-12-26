"""Matched Luna B1 and B3 development studies. References stay outside agents."""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from ..config import POLICY
from ..gateway import LunaDialogue
from ..runtime import Runtime, make_gateway, usage_scope
from ..safety import LunaSafety
from .common import (BACKEND, BENCH, OUT, ROOT, append, clean, knowledge, local_memory, manifest,
                     owner_prefix, rows, seed, setup_env, sha, system)
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.support_coordination_v4 import SemanticSupportPlannerV4, coordinated_prompt
from agent.harness_policy_v5 import POLICIES
from core.engine_harness_v5 import SoulMateHarnessV5

B1 = BENCH / 'results/phase5_refinement/cloud_empathy_pilot_96_r2_20261215/cases.jsonl'
B1_EMOTIONS = BENCH / 'results/phase5_refinement/cloud_v3_b1_500_20261215/cases.jsonl'
B3 = BENCH / 'results/b3_v1_expanded_240/frozen_cases.json'
ARMS = {'b1': ('base', 'examples', 'planned', 'planned_examples'),
        'b3': ('fixed_full', 'fixed_review', 'coordinated_no_review', 'coordinated_conditional'),
        'b3_extension': ('fixed_full', 'fixed_review', 'coordinated_no_review', 'coordinated_conditional')}


def cases(stage):
    if stage.startswith('b1'):
        if stage == 'b1':
            emotions = {r['case_id']: r['emotion'] for r in rows(B1_EMOTIONS)}
            return [{'case_id': r['case_id'], 'message': r['post'], 'emotion': emotions[r['case_id']]}
                    for r in rows(B1)]
        used = {r['case_id'] for r in rows(B1)}
        extension = [{'case_id': r['case_id'], 'message': r['seeker_post'], 'emotion': r['emotion']}
                     for r in rows(B1_EMOTIONS) if r['case_id'] not in used]
        assert len(extension) == 404
        return extension
    data = json.loads(B3.read_text(encoding='utf8'))
    result = []
    for group in sorted({r['scenario_group'] for r in data}):
        ordered = sorted((r for r in data if r['scenario_group'] == group),
                         key=lambda r: hashlib.sha256(('coord-v4|' + r['case_id']).encode()).hexdigest())
        result.extend(ordered[:20] if stage == 'b3' else ordered[20:])
    assert len(result) == (80 if stage == 'b3' else 160)
    return result


def history_pairs(case):
    result, pending = [], None
    for item in case.get('history', []):
        if item['speaker'] == 'user':
            if pending is not None: result.append((pending, ''))
            pending = item['text']
        elif item['speaker'] == 'assistant' and pending is not None:
            result.append((pending, item['text'])); pending = None
    if pending is not None: result.append((pending, ''))
    return [(u, a) for u, a in result if u.strip()]


def b1_case(case, base, gateway):
    message, emotion = case['message'], case['emotion']
    with usage_scope() as shared:
        decision = LunaSafety(gateway).classify(message)
        if decision.restricted: return {'case_id': case['case_id'], 'risk': decision.risk_type, 'shared': shared, 'arms': {}}
        examples, _, relevance = base.retrieve_examples_with_embedding(message, emotion, 2)
        examples = (examples or '')[:3000] if relevance >= .55 else ''
        plan = SemanticSupportPlannerV4(gateway).plan(message)
    arms, cache = {}, {}
    for name in ARMS['b1']:
        prompt = build_prompt(message, emotion, '', 'none', examples if 'examples' in name else '')
        if name.startswith('planned'): prompt = coordinated_prompt(prompt, plan)
        with usage_scope() as usage:
            if prompt not in cache: cache[prompt] = LunaDialogue(gateway).invoke(prompt).content
            arms[name] = {'response': cache[prompt], 'usage': usage}
    return {'case_id': case['case_id'], 'risk': decision.risk_type, 'injected': bool(examples),
            'plan_status': plan.status, 'shared': shared, 'arms': arms}


def b3_case(case, base, gateway, memory, prefix):
    message = case['current_message']; recent = '\n'.join(
        f"[{r['speaker']}]: {r['text']}" for r in case['history'])[-2000:]
    uid = prefix + case['case_id']; arms = {}; start = time.perf_counter()
    try:
        with usage_scope() as shared:
            decision = LunaSafety(gateway).classify(message, recent)
            if decision.restricted:
                return {'case_id': case['case_id'], 'risk': decision.risk_type, 'shared': shared, 'arms': {}}
            seed(memory, uid, history_pairs(case), gateway, case.get('ocean_profile'))
            plan = SemanticSupportPlannerV4(gateway).plan(message)
        for policy in (p for p in POLICIES if p.name in ARMS['b3']):
            def factory(system_proxy, **kw):
                return SoulMateHarnessV5(system_proxy, policy, planner=SemanticSupportPlannerV4(gateway), **kw)
            runtime = Runtime(system(base, memory), gateway, factory)
            tick = time.perf_counter()
            with usage_scope() as usage:
                response, route, _ = asyncio.run(runtime.process_brain_agentic(message, uid, case['emotion'],
                    save_ai_response=False, persist_turn=False, recent_history=recent,
                    precomputed_safety=decision, precomputed_plan=plan))
            arms[policy.name] = {'response': response, 'route': route, 'usage': usage,
                                 'elapsed_s': time.perf_counter()-tick}
        return {'case_id': case['case_id'], 'risk': decision.risk_type, 'plan_status': plan.status,
                'shared': shared, 'arms': arms, 'elapsed_s': time.perf_counter()-start}
    finally:
        clean(memory, uid, prefix)


def run(stage, workers):
    setup_env(); out = OUT / stage; data = cases(stage); prefix = owner_prefix(out) if stage.startswith('b3') else None
    paths = [Path(__file__), B1, B1_EMOTIONS] if stage == 'b1' else [Path(__file__), B3]
    paths += list((ROOT / 'backend/soulmate_runtime').glob('*.py')) + [ROOT / 'backend/core/engine_adaptive_v3.py',
              ROOT / 'backend/core/engine_harness_v5.py', ROOT / 'backend/agent/support_coordination_v4.py']
    manifest(out, stage, paths, {'case_ids': [c['case_id'] for c in data], 'arms': ARMS[stage],
        'scope': 'previously inspected development; B3 extension uses the remaining 40 cases in each group',
        'owner_prefix': prefix,
        'knowledge_db': 'b1_no_overlap' if stage == 'b1' else 'b2_revised',
        'safety': 'shared Luna screen', 'budget': 1200, 'rank_threshold': 20})
    done = {r['case_id'] for r in rows(out / 'generation.jsonl')}; gateway = make_gateway()
    base = knowledge(gateway, BACKEND / ('chroma_db_b1_no_overlap' if stage == 'b1' else 'chroma_db_b2_revised'))
    memory = local_memory() if stage.startswith('b3') else None
    try:
        def work(c): return b1_case(c, base, gateway) if stage == 'b1' else b3_case(c, base, gateway, memory, prefix)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(work, (c for c in data if c['case_id'] not in done)):
                usage = row.get('shared', []) + [u for a in row['arms'].values() for u in a['usage']]
                if any(u['kind'].endswith('error') for u in usage): raise RuntimeError('Provider failure; resume safely')
                append(out / 'generation.jsonl', row); done.add(row['case_id'])
                if len(done) % 20 == 0: print(stage, len(done), '/', len(data), flush=True)
    finally:
        if memory: memory.close()
        gateway.client.close()
    assert len(done) == len(data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=ARMS); p.add_argument('--workers', type=int, default=4)
    args = p.parse_args(); run(args.stage, args.workers)
