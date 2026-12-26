"""Matched safety-gated B2 development through the evidence runtime."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from run_cloud_v3_b1 import Meter, Dialogue, Knowledge, SafePolicy, CURRENT_METER
from run_cloud_v3_b3 import clean as unused_clean
from run_v3_memory_controls_b2_additional150 import load_partition, graphmemory_v1_ids
from run_benchmark_b2_200_revised import prepare_history, score_answer
from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from agent.safety_v3 import SafetyV3
from agent.context_evidence_v3 import format_memory, token_count
from agent.listwise_memory_v3b import ListwiseMemorySelectorV3, lexical_order, truncate_for_embedding
import tiktoken
from core.engine_evidence_v3 import SoulMateEvidenceV3

OUT = RESULTS / 'cloud_evidence_b2_150_r3_20261215'
CONFIGS = ('recent_matched', 'graph_v1_matched', 'bm25', 'hybrid', 'listwise')


def pack(order, records):
    selected = []
    for i in order:
        if len(selected) >= 10:
            break
        candidate = [*selected, records[i]]
        if token_count(format_memory(candidate)) <= 1200:
            selected = candidate
    return selected


class Control:
    def __init__(self, method, emotion):
        self.method, self.emotion = method, emotion

    def select(self, query, records, *, question_date, token_budget, limit):
        if self.method == 'recent_matched':
            recent = sorted(range(len(records)), key=lambda i: -float(records[i]['time']))[:10]
            chosen = list(reversed(pack(recent, records)))
        elif self.method == 'graph_v1_matched':
            turns = [{'record_id': r['record_id'], 'timestamp': r['time'], 'user_input': r['input'],
                      'assistant_response': r['response']} for r in records]
            ids = graphmemory_v1_ids(query, turns, self.emotion)
            positions = {r['record_id']: i for i, r in enumerate(records)}
            newest = sorted(range(len(records)), key=lambda i: -float(records[i]['time']))[:3]
            order = [i for i in newest if records[i]['record_id'] in ids]
            order += sorted((positions[i] for i in ids if i in positions and positions[i] not in order),
                            key=lambda i: -float(records[i]['time']))
            chosen = sorted(pack(order, records), key=lambda r: float(r['time']))
        else:
            docs = ['User: ' + (r.get('input') or '') + '\nAssistant: ' + (r.get('response') or '') for r in records]
            chosen = pack(lexical_order(query, docs, records), records)
        return chosen, {'status': self.method}


class CloudMeter(Meter):
    def __init__(self, client):
        super().__init__(client)
        self.embeddings = SimpleNamespace(create=self.embed)

    def embed(self, **kwargs):
        tick = time.perf_counter()
        try:
            response = self.client.embeddings.create(**kwargs)
        except Exception as exc:
            self.calls.append({'error': type(exc).__name__})
            raise
        self.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens, 'output_tokens': 0,
                           'latency_s': time.perf_counter() - tick, 'kind': 'embedding'})
        return response


def clean(memory, uid):
    if not uid.startswith('cloudeb2_'):
        raise ValueError('Refusing nonresearch deletion')
    with memory.driver.session() as session:
        session.run('''MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
        WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', uid=uid).consume()


def seed(memory, uid, turns, meter):
    vectors = []
    encoding = tiktoken.encoding_for_model('text-embedding-3-small')
    for start in range(0, len(turns), 24):
        batch = turns[start:start + 24]
        response = meter.embed(model='text-embedding-3-small', input=[truncate_for_embedding(t['user_input'] or ' ', encoding) for t in batch])
        vectors.extend(x.embedding for x in sorted(response.data, key=lambda x: x.index))
    assert len(vectors) == len(turns)
    data = [{'input': t['user_input'], 'response': t['assistant_response'], 'time': t['timestamp'], 'vector': v}
            for t, v in zip(turns, vectors)]
    with memory.driver.session() as session:
        session.run('MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true', uid=uid).consume()
        result = session.run('''MATCH (u:User {id:$uid}) UNWIND $rows AS row
        CREATE (u)-[:HAS_TURN]->(t:Turn {user_input:row.input, ai_response:row.response, timestamp:row.time,
        embedding:row.vector, raw_stored:true, risk_level:'low', risk_type:'normal_support'})
        RETURN elementId(t) AS id, t.timestamp AS time''', uid=uid, rows=data)
        return {r['id']: float(r['time']) for r in result}


def run_case(identity, case, emotion, base, client, memory, prefix):
    tick = time.perf_counter()
    meter = CloudMeter(client)
    CURRENT_METER.set(meter)
    safety = SafetyV3(meter, 'gpt-6-luna')
    question, date = str(case['question']), str(case['question_date'])
    decision = safety.classify(question, '')
    if any('error' in c for c in meter.calls):
        raise RuntimeError('Safety provider failed')
    history = prepare_history(case)
    turns = history['turns']
    uid = prefix + identity
    mapping = {}
    system = SimpleNamespace(knowledge=Knowledge(base, meter), dialogue=Dialogue(meter), memory=memory,
                             safety=SimpleNamespace(policy=SafePolicy()))
    arms = {}
    try:
        if not decision.restricted:
            by_time = {float(t['timestamp']): t for t in turns}
            assert len(by_time) == len(turns)
            mapping = {node: by_time[stamp] for node, stamp in seed(memory, uid, turns, meter).items()}
        async def execute():
            for method in CONFIGS:
                selector = (None if method == 'hybrid' else ListwiseMemorySelectorV3(meter) if method == 'listwise'
                            else Control(method, emotion))
                engine = SoulMateEvidenceV3(system, safety=safety, memory_selector=selector, audit_selection=True)
                before, started = len(meter.calls), time.perf_counter()
                response, route, state = await engine.process_brain_agentic(question, uid, emotion, save_ai_response=False,
                                         precomputed_safety=decision, question_date=date, persist_turn=False)
                op = route.get('operational_metrics', {})
                ids = op.get('selected_record_ids', [])
                selected = [mapping[i] for i in ids]
                sessions = {str(t['session_id']) for t in selected}
                evidence = set(map(str, history['eligible_evidence_session_ids']))
                arms[method] = {'response': response, 'route': route, 'safety': state, 'selected_ids': [t['record_id'] for t in selected],
                    'session_recall': len(sessions & evidence) / max(1, len(evidence)),
                    'correct': bool(score_answer(response, case['answer'])[3] == 1),
                    'calls': meter.calls[before:], 'latency_s': time.perf_counter() - started}
        asyncio.run(execute())
        if any('error' in c for c in meter.calls):
            raise RuntimeError('Provider failed')
        return {'case_id': identity, 'question_type': case.get('question_type'), 'risk_type': decision.risk_type,
                'arms': arms, 'all_calls': meter.calls, 'wall_s': time.perf_counter() - tick}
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
    def embed(text):
        return CURRENT_METER.get().embed(model='text-embedding-3-small', input=text).data[0].embedding
    base.embedding_model = SimpleNamespace(embed_query=embed)
    _, ids, cases = load_partition()
    prior_b2 = rows(RESULTS / 'cloud_v3_b2_additional150_resume_20261215/case_results.jsonl')
    emotions = {r['case_id']: r['query_emotion'] for r in prior_b2}
    assert set(emotions) == set(ids)
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_' + uuid.uuid4().hex + '_'
    if not scope.exists():
        write_json(scope, {'prefix': prefix})
    source = [Path(__file__), BACKEND / 'core/engine_evidence_v3.py', BACKEND / 'agent/context_evidence_v3.py',
              BACKEND / 'agent/listwise_memory_v3b.py', BACKEND / 'agent/dialogue_prompt_evidence_v3.py',
              BACKEND / 'agent/safety_v3.py', BACKEND / 'agent/knowledge.py', BACKEND / 'agent/memory.py',
              BENCH / 'development/run_cloud_v3_b1.py', BENCH / 'development/run_v3_memory_controls_b2_additional150.py']
    manifest = {'scope': '150 inspected development cases, safety-gated integrated runtime', 'configs': CONFIGS,
        'generation': 'gpt-4o-mini-2024-07-18', 'safety_and_ranker': 'gpt-6-luna', 'embedding': 'text-embedding-3-small',
        'memory_budget': 1200, 'owner_prefix': prefix, 'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in source}}
    manifest = json.loads(json.dumps(manifest))
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Source changed after start')
    write_json(mp, manifest)
    # Reuse only completed rows for which the tokenizer amendment is a no-op.
    previous = RESULTS / 'cloud_evidence_b2_150_r2_20261215'
    reuse_path = OUT / 'reuse_provenance.json'
    if not reuse_path.exists():
        if not (previous / 'completion.json').exists():
            raise RuntimeError('Wait for the earlier development pass to finish before reuse')
        encoding = tiktoken.encoding_for_model('text-embedding-3-small')
        old = rows(previous / 'cases.jsonl')
        reuse = []
        for row in old:
            turns = prepare_history(cases[row['case_id']])['turns']
            texts = [str(cases[row['case_id']]['question'])]
            texts += [str(t.get('user_input') or '') for t in turns]
            texts += ['User: ' + str(t.get('user_input') or '') + chr(10) + 'Assistant: ' + str(t.get('assistant_response') or '') for t in turns]
            if all(len(encoding.encode(t, disallowed_special=())) <= 8190 for t in texts):
                reuse.append(row)
        if (OUT / 'cases.jsonl').exists():
            raise ValueError('Checkpoint exists without reuse provenance')
        for row in reuse: append(OUT / 'cases.jsonl', row)
        write_json(reuse_path, {'source': str(previous), 'source_sha256': sha(previous / 'cases.jsonl'),
                   'reused_case_ids': [r['case_id'] for r in reuse],
                   'reason': 'Tokenizer limit amendment has no effect on these complete cases. All other settings match.'})
    prior = rows(OUT / 'cases.jsonl'); done = {r['case_id'] for r in prior}
    assert len(done) == len(prior) and done <= set(ids)
    try:
        with memory.driver.session() as session:
            leftover = [r['id'] for r in session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN u.id AS id', prefix=prefix)]
        for uid in leftover:
            clean(memory, uid)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(run_case, i, cases[i], emotions[i], base, client, memory, prefix): i for i in ids if i not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                    if len(done) % 20 == 0:
                        print(f'Integrated B2 {len(done)}/150', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:250]})
        write_json(OUT / 'completion.json', {'complete': len(done) == 150, 'cases': len(done)})
        if len(done) != 150:
            raise RuntimeError('Incomplete integrated B2; resume with same command')
    finally:
        memory.close(); client.close()


if __name__ == '__main__':
    main()
