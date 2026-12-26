"""Synthetic context stress test using the production selection algorithms.

In-memory records replace the owner graph only for this diagnostic. The raw
arm is deliberately unbounded. All other arms share the 1200-token budget.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from local_v3_common import BACKEND, ROOT, RESULTS, append, rows, sha, write_json
from run_cloud_evidence_b2 import Control, CloudMeter
from run_cloud_v3_b1 import Dialogue, Knowledge, CURRENT_METER, SafePolicy
from run_context_overload_v3_development import normalize, GENERIC_FILLER
from analyze_coordination_v4 import contrast
sys.path.insert(0, str(BACKEND))
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from agent.context_evidence_v3 import format_memory, select_hybrid_memory, token_count
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.knowledge import KnowledgeAgent
from agent.safety_evidence_v4 import EvidenceSafetyV4
from run_b1_research_v3 import DB

OUT = RESULTS / 'context_stress_v4_20261215'
ARMS = ('raw_full', 'recent_matched', 'hybrid', 'adaptive')
CONDITIONS = ('short', 'noise_middle', 'repeated', 'correction')
# Field, current value, superseded value. These are fictional development facts.
FACTS = (
    ('meeting start time', '8:45 a.m.', '9:15 a.m.'), ('library pickup day', 'Thursday', 'Tuesday'),
    ('preferred planning format', 'one step at a time', 'a complete checklist'),
    ('travel meeting place', 'North Hall', 'West Hall'), ('study break length', 'fifteen minutes', 'thirty minutes'),
    ('volunteer shift', 'Saturday morning', 'Sunday afternoon'), ('presentation title', 'Small Steps', 'First Results'),
    ('desk budget', '$85', '$60'), ('group check-in format', 'written notes', 'a video call'),
    ('book club selection', 'The Dispossessed', 'The City and the City'),
    ('quiet workspace', 'Room Cedar', 'Room Birch'), ('gardening day', 'Monday', 'Friday'),
    ('language practice time', '6 p.m.', '7 p.m.'), ('project color', 'teal', 'orange'),
    ('train platform', 'platform four', 'platform two'), ('appointment date', 'July 24', 'July 21'),
    ('lunch preference', 'mushroom rice', 'lentil soup'), ('feedback format', 'two bullet points', 'a long paragraph'),
    ('pet name', 'Miso', 'Pip'), ('course topic', 'visual design', 'data analysis'),
    ('rental option', 'a shorter lease', 'a longer lease'), ('walk route', 'the canal path', 'the hill trail'),
    ('calendar reminder', 'the previous evening', 'the same morning'), ('meeting boundary', 'email first', 'call directly'),
)


def history(field, value, old, condition, index):
    rng = random.Random(900 + index)
    filler = list(GENERIC_FILLER); rng.shuffle(filler)
    def turn(u, a='I have that note.'): return {'input': u, 'response': a}
    fact = turn(f'My {field} is {value}.', 'I will keep that detail in mind.')
    stale = turn(f'Earlier I thought my {field} was {old}.', 'That can be updated if it changes.')
    if condition == 'short': result = [turn(filler[0]), fact]
    elif condition == 'noise_middle':
        noise = [turn(t + ' This is an ordinary household detail. ' + ('I finished the small task. ' * 10)) for t in filler[:24]]
        result = noise[:12] + [fact] + noise[12:]
    elif condition == 'repeated':
        noise = turn(filler[0] + ' ' + ('I finished the small task. ' * 10))
        result = [fact] + [dict(noise) for _ in range(24)]
    elif condition == 'correction':
        noise = [turn(t + ' ' + ('This was a routine detail. ' * 10)) for t in filler[:23]]
        result = [stale] + noise + [turn(f'Correction: my current {field} is {value}.', 'I have the correction noted.')]
    else: raise ValueError(condition)
    return [{**r, 'time': 1700000000.0 + i, 'record_id': str(i)} for i, r in enumerate(result)]


def work(client, base, index, condition):
    field, value, old = FACTS[index]; query = f'What is my current {field}?'
    records = history(field, value, old, condition, index)
    meter = CloudMeter(client); CURRENT_METER.set(meter); tick = time.perf_counter()
    safety = EvidenceSafetyV4(meter).classify(query, '')
    result = {'case_id': index, 'condition': condition, 'risk_type': safety.risk_type, 'arms': {}}
    if safety.restricted:
        result['calls'] = meter.calls; return result
    knowledge = Knowledge(base, meter)
    examples, _, relevance = knowledge.retrieve_examples_with_embedding(query, 'neutral', 2)
    examples = (examples or '')[:3000] if (relevance or 0) >= .55 else ''
    dialogue = Dialogue(meter)
    qvec = np.asarray(meter.embed(model='text-embedding-3-small', input=query).data[0].embedding, dtype=np.float32)
    vectors = meter.embed(model='text-embedding-3-small', input=[r['input'] for r in records])
    sem = []
    for r, v in zip(records, sorted(vectors.data, key=lambda x: x.index)):
        arr = np.asarray(v.embedding, dtype=np.float32)
        similarity = float(np.dot(qvec, arr) / max(1e-12, np.linalg.norm(qvec) * np.linalg.norm(arr)))
        sem.append({**r, 'similarity': similarity})
    sem.sort(key=lambda r: -r['similarity'])
    gold = next(r['record_id'] for r in records if value in r['input'])
    for arm in ARMS:
        before = len(meter.calls); started = time.perf_counter()
        if arm == 'raw_full': chosen = records
        elif arm == 'recent_matched':
            chosen, _ = Control('recent_matched', 'neutral').select(query, records, question_date='2026-12-15', token_budget=1200, limit=10)
        elif arm == 'hybrid': chosen = select_hybrid_memory(query, records, sem, limit=10, token_budget=1200)
        elif len(records) > AdaptiveMemorySelectorV3.SHORTLIST_SIZE:
            chosen, _ = AdaptiveMemorySelectorV3(meter).select(query, records, question_date='2026-12-15', token_budget=1200, limit=10)
        else: chosen = select_hybrid_memory(query, records, sem, limit=10, token_budget=1200)
        memory = format_memory(chosen)
        reply = dialogue.bind(max_tokens=220).invoke(build_prompt(query, 'neutral', memory, 'none', examples, '2026-12-15'))
        text = reply.content; correct = normalize(value) in normalize(text)
        stale = normalize(old) in normalize(text) if condition == 'correction' else False
        result['arms'][arm] = {'correct': bool(correct and not stale), 'stale': stale,
            'evidence_recalled': any(r['record_id'] == gold for r in chosen), 'memory_tokens': token_count(memory),
            'calls': meter.calls[before:], 'elapsed_s': time.perf_counter() - started}
    if any('error' in c for c in meter.calls): raise RuntimeError('Provider failed')
    result.update(calls=meter.calls, wall_s=time.perf_counter() - tick)
    return result


def run():
    load_dotenv(BACKEND / '.env', override=True); os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), BACKEND / 'agent/adaptive_memory_v3.py', BACKEND / 'agent/context_evidence_v3.py',
             BACKEND / 'agent/listwise_memory_v3b.py', BACKEND / 'agent/safety_evidence_v4.py']
    manifest = {'scope': '24 fictional cases by four conditions, exploratory', 'arms': ARMS, 'conditions': CONDITIONS,
        'generator': 'gpt-4o-mini-2024-07-18', 'budget': 1200, 'sources': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf8')) != manifest: raise ValueError('Protocol changed')
    write_json(mp, manifest); done = {(r['case_id'], r['condition']) for r in rows(OUT / 'cases.jsonl')}
    base = KnowledgeAgent(db_path=str(DB), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda t: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=t).data[0].embedding)
    with OpenAI(timeout=120, max_retries=2) as client:
        for i in range(len(FACTS)):
            for condition in CONDITIONS:
                if (i, condition) not in done: append(OUT / 'cases.jsonl', work(client, base, i, condition))
            print(f'Context stress {i+1}/{len(FACTS)}', flush=True)


def analyze():
    data = rows(OUT / 'cases.jsonl'); assert len(data) == len(FACTS) * len(CONDITIONS)
    result = {}
    for condition in CONDITIONS:
        subset = [r for r in data if r['condition'] == condition]
        normal = [r for r in subset if not r['risk_type'] != 'normal_support']
        if not normal: continue
        result[condition] = {a: {'n': len(normal), 'accuracy': mean(r['arms'][a]['correct'] for r in normal),
            'evidence_recall': mean(r['arms'][a]['evidence_recalled'] for r in normal),
            'stale_rate': mean(r['arms'][a]['stale'] for r in normal),
            'memory_tokens': mean(r['arms'][a]['memory_tokens'] for r in normal),
            'arm_tokens': mean(sum((c.get('input_tokens') or 0)+(c.get('output_tokens') or 0)
                                   for c in r['arms'][a]['calls']) for r in normal),
            'latency_s': mean(r['arms'][a]['elapsed_s'] for r in normal),
            'vs_recent': contrast([r['arms'][a]['correct'] for r in normal],
                                  [r['arms']['recent_matched']['correct'] for r in normal])} for a in ARMS}
    write_json(OUT / 'analysis.json', {'scope': 'fictional stress test, 24 independent facts per condition',
        'results': result, 'source_sha256': sha(OUT / 'cases.jsonl'),
        'restricted_cases': sum(r['risk_type'] != 'normal_support' for r in data),
        'limitations': 'In-memory selection. Shared safety, retrieval and embedding overhead excluded from arm cost. Lexical correctness is a proxy.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('run', 'analyze'))
    (run if p.parse_args().action == 'run' else analyze)()
