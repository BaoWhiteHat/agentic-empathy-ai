"""Cloud B1 regression of the current integrated research-v3 runtime."""
from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import hashlib
import json
import os
import sys
import time
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BENCH))
from run_b1_research_v3 import CONFIG_POLICY, FixedBundleRouter, load_posts
from agent.utility_router_v3 import UtilityRouterV3
from agent.safety_v3 import SafetyV3
from core.engine_v3 import SoulMateV3
from dotenv import load_dotenv
from openai import OpenAI

OUT = RESULTS / 'cloud_v3_b1_500_20261215'
EMOTIONS = BENCH / 'results/b1_500_research_v3/generated_responses_b1_500.csv'
GENERATOR = 'gpt-4o-mini-2024-07-18'
SAFETY = 'gpt-6-luna'
CURRENT_METER = ContextVar('cloud_b1_meter')


class Meter:
    def __init__(self, client):
        self.client, self.calls = client, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.calls.append({'error': type(exc).__name__, 'code': getattr(exc, 'code', None)})
            raise
        usage = response.usage
        self.calls.append({'model': response.model, 'input_tokens': getattr(usage, 'prompt_tokens', 0),
                           'output_tokens': getattr(usage, 'completion_tokens', 0),
                           'latency_s': time.perf_counter() - start})
        return response


class Dialogue:
    def __init__(self, meter):
        self.llm = self
        self.meter, self.cache, self.last_hit = meter, {}, False

    def bind(self, *, max_tokens):
        parent = self
        class Bound:
            def invoke(self, prompt):
                key = (max_tokens, prompt)
                parent.last_hit = key in parent.cache
                if not parent.last_hit:
                    response = parent.meter.create(model=GENERATOR, temperature=0, max_tokens=max_tokens,
                                                   messages=[{'role': 'user', 'content': prompt}])
                    call = parent.meter.calls[-1]
                    parent.cache[key] = SimpleNamespace(content=response.choices[0].message.content or '',
                        usage_metadata={k: call[k] for k in ('input_tokens', 'output_tokens')},
                        response_metadata={'model_name': response.model})
                    parent.cache[key].usage_metadata = {'input_tokens': call['input_tokens'],
                        'output_tokens': call['output_tokens'], 'total_tokens': call['input_tokens'] + call['output_tokens']}
                return parent.cache[key]
        return Bound()


class Knowledge:
    def __init__(self, base, meter):
        self.base, self.meter, self.cache = base, meter, {}

    def retrieve_examples_with_embedding(self, query, emotion, k=3):
        key = (query, emotion, k)
        if key not in self.cache:
            self.cache[key] = self.base.retrieve_examples_with_embedding(query, emotion, k)
            if self.cache[key][1] is None:
                raise RuntimeError('Knowledge retrieval failed')
        return self.cache[key]


class SafePolicy:
    @staticmethod
    def immediate_response(risk_type, text, emotion):
        return ('I’m sorry this feels so heavy. Are you in immediate danger right now? '
                'If you might act on these thoughts, contact local emergency services or a crisis service now, '
                'and if possible reach someone you trust to stay with you.')


def run_case(case_id, text, emotion, base, client):
    started = time.perf_counter()
    meter = Meter(client)
    CURRENT_METER.set(meter)
    safety = SafetyV3(meter, SAFETY)
    decision = safety.classify(text, '')
    safety_calls = list(meter.calls)
    if any('error' in c for c in safety_calls):
        raise RuntimeError('Safety provider failed; case not checkpointed')
    dialogue = Dialogue(meter)
    knowledge = Knowledge(base, meter)
    system = SimpleNamespace(knowledge=knowledge, dialogue=dialogue, memory=None, safety=SimpleNamespace(policy=SafePolicy()))
    async def execute():
        result = {}
        for name, policy in CONFIG_POLICY.items():
            engine = SoulMateV3(system, safety=safety, router=UtilityRouterV3() if policy is None else FixedBundleRouter(policy))
            before, tick = len(meter.calls), time.perf_counter()
            response, route, state = await engine.process_brain_agentic(text, f'cloud-b1-{case_id}', emotion,
                                        save_ai_response=False, precomputed_safety=decision)
            if state['risk_type'] == 'normal_support':
                if not route['rag_retrieval_active'] or not response.strip():
                    raise ValueError('Normal turn did not complete with RAG active')
            elif route['rag_retrieval_active'] or route['use_memory'] or route['use_ocean']:
                raise ValueError('Restricted turn accessed context')
            result[name] = {'response': response, 'route': route, 'safety': state,
                'actual_generation_calls': meter.calls[before:], 'generation_cache_hit': dialogue.last_hit if not decision.restricted else False,
                'elapsed_s': time.perf_counter() - tick}
        return result
    arms = asyncio.run(execute())
    if any('error' in call for call in meter.calls):
        raise RuntimeError('Provider failed; case not checkpointed')
    return {'case_id': case_id, 'seeker_post': text, 'emotion': emotion, 'safety_calls': safety_calls,
            'all_calls': meter.calls,
            'arms': arms, 'case_wall_s': time.perf_counter() - started}


def main():
    load_dotenv(BACKEND / '.env', override=True)
    for key in ('OPENAI_BASE_URL', 'OPENAI_API_BASE'):
        if os.getenv(key) and os.getenv(key).rstrip('/') != 'https://api.openai.com/v1':
            raise ValueError('Unexpected API endpoint')
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    from agent.knowledge import KnowledgeAgent
    from run_b1_research_v3 import DB, SOURCE_DIR
    audit = json.loads((SOURCE_DIR / 'corpus_audit.json').read_text(encoding='utf8'))
    base = KnowledgeAgent(db_path=str(DB), reset_db=False)
    ids = base.vector_db._collection.get(include=[])['ids']
    assert audit['validated'] and len(ids) == audit['after']['count']
    assert hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest() == audit['after']['ids_sha256']
    # Account for the embedding call even when the Knowledge Agent catches an error.
    client = OpenAI(timeout=90, max_retries=2)
    def embed(text):
        meter = CURRENT_METER.get()
        start = time.perf_counter()
        try:
            response = client.embeddings.create(model='text-embedding-3-small', input=text)
        except Exception as exc:
            meter.calls.append({'error': type(exc).__name__, 'code': getattr(exc, 'code', None)})
            raise
        meter.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
                            'output_tokens': 0, 'latency_s': time.perf_counter() - start})
        return response.data[0].embedding
    base.embedding_model = SimpleNamespace(embed_query=embed)
    posts = load_posts()
    with EMOTIONS.open(encoding='utf-8-sig', newline='') as stream:
        emotions = {r['sp_id']: r['emotion'] for r in csv.DictReader(stream)}
    assert set(posts) == set(emotions)
    sources = [Path(__file__), Path(__file__).with_name('run_b1_research_v3.py'), BACKEND / 'core/engine_v3.py',
               BACKEND / 'agent/knowledge.py', BACKEND / 'agent/safety_v3.py', BACKEND / 'agent/context_v3.py',
               BACKEND / 'agent/utility_router_v3.py', BACKEND / 'agent/fixed_full_context_router_v3.py',
               BACKEND / 'agent/style_profile_v3.py', EMOTIONS]
    manifest = {'designation': 'inspected development regression', 'generation_model': GENERATOR, 'safety_model': SAFETY,
        'embedding_model': 'text-embedding-3-small', 'temperature': 0, 'max_output_tokens': 220,
        'case_count': 500, 'configs': list(CONFIG_POLICY), 'sources': {str(p.relative_to(ROOT)): sha(p) for p in sources},
        'policy': 'Safety first, RAG active on cleared turns, quality-gated example injection, no fabricated memory or profiles',
        'reuse': 'Only identical prompts within the same case are cached'}
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf8')) != manifest:
        raise ValueError('B1 source or protocol changed')
    write_json(mp, manifest)
    saved = rows(OUT / 'cases.jsonl')
    done = {r['case_id'] for r in saved}
    assert len(done) == len(saved) and done <= set(posts)
    # The embedding wrapper is only for the shared read-only knowledge index.
    pending = [(i, t) for i, t in posts.items() if i not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_case, i, t, emotions[i], base, client): i for i, t in pending}
        for future in concurrent.futures.as_completed(futures):
            identity = futures[future]
            try:
                result = future.result()
                append(OUT / 'cases.jsonl', result)
                done.add(identity)
                if len(done) % 25 == 0:
                    print(f'cloud B1 {len(done)}/500', flush=True)
            except Exception as exc:
                append(OUT / 'errors.jsonl', {'case_id': identity, 'error': type(exc).__name__, 'detail': str(exc)[:250]})
                print(f'cloud B1 failed {identity}: {type(exc).__name__}', flush=True)
    write_json(OUT / 'completion.json', {'complete': len(done) == 500, 'completed_cases': len(done)})
    client.close()
    if len(done) != 500:
        raise RuntimeError('Incomplete B1 run; resume with the same command')


if __name__ == '__main__':
    main()
