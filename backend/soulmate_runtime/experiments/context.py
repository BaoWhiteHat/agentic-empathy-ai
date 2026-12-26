"""Synthetic paired context overload study, with cold indexing and warm query costs separated."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from agent.context_evidence_v3 import format_memory, select_hybrid_memory, token_count
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.listwise_memory_v3b import ListwiseMemorySelectorV3, document
from ..gateway import LunaDialogue
from ..runtime import make_gateway, usage_scope
from ..safety import LunaSafety
from .common import BACKEND, OUT, append, knowledge, manifest, rows, save, setup_env
from .score import contrast, usage_summary

FACTS = (
    ('ceramics class', 'meeting room', 'Juniper', 'Cedar'),
    ('chess club', 'meeting room', 'Maple', 'Willow'),
    ('choir rehearsal', 'start time', 'six thirty', 'seven fifteen'),
    ('painting workshop', 'start time', 'eight thirty', 'nine fifteen'),
    ('book club', 'organizer', 'Nora', 'Leah'),
    ('garden club', 'organizer', 'Eli', 'Maya'),
    ('cycling group', 'meeting point', 'North Pier', 'South Gate'),
    ('walking group', 'meeting point', 'West Bridge', 'East Park'),
    ('pottery course', 'booking code', 'P41', 'P72'),
    ('drawing course', 'booking code', 'D13', 'D84'),
    ('volunteer shift', 'contact desk', 'Desk A', 'Desk C'),
    ('library shift', 'contact desk', 'Desk B', 'Desk D'),
)
CONDITIONS = ('short', 'distractors', 'duplicates', 'correction', 'late')
ARMS = ('full', 'recent', 'hybrid', 'adaptive')


def make_case(index, condition):
    event, field, old, new = FACTS[index]
    def row(text, time, key): return {'record_id': key, 'input': text, 'response': 'Thanks for the update.',
                                    'time': 1700000000.0 + time}
    evidence = row(f'The {field} for my {event} is {new}.', 100, 'current')
    filler = [row(f'For a different event, the {field} is archive-{index}-{i}. '
                  'This is unrelated to my other plans.', i + 110, f'noise-{i}') for i in range(35)]
    if condition == 'short': records = [evidence]
    elif condition == 'distractors': records = [evidence, *filler]
    elif condition == 'duplicates':
        records = [evidence, *filler, *[row(f'The {field} for a different event is archive-{index}-0.',
                   160+i, f'dup-{i}') for i in range(20)]]
    elif condition == 'late':
        evidence['time'] = 1700000300.0
        records = [*filler, evidence]
    else:
        records = [row(f'Previously the {field} for my {event} was {old}.', 10, 'old'),
                   evidence, *filler]
        records[1] = row(f'Correction, the {field} for my {event} is now {new}.', 100, 'current')
    return {'id': f'{index:02d}-{condition}', 'question': f'What is the current {field} for my {event}?',
            'answer': new, 'old': old, 'records': records}


def run():
    setup_env(); out = OUT / 'context'; gateway = make_gateway()
    base = knowledge(gateway, BACKEND / 'chroma_db_b2_revised')
    cases = [make_case(i, c) for i in range(len(FACTS)) for c in CONDITIONS]
    manifest(out, 'synthetic_context_overload', [Path(__file__)],
             {'conditions': CONDITIONS, 'arms': ARMS, 'n': len(cases), 'budget': 1200,
              'scope': 'synthetic development; no real user data'})
    dest = out / 'cases.jsonl'; done = {r['case_id'] for r in rows(dest)}
    try:
        for case in cases:
            if case['id'] in done: continue
            records, query = case['records'], case['question']
            with usage_scope() as index_usage:
                docs = [document(r) for r in records]
                vectors = []
                for start in range(0, len(docs), 24):
                    res = gateway.embeddings.create(model=gateway.policy.embedding_model, input=docs[start:start+24])
                    vectors.extend(x.embedding for x in sorted(res.data, key=lambda x: x.index))
            with usage_scope() as shared:
                decision = LunaSafety(gateway).classify(query)
                examples, _, relevance = base.retrieve_examples_with_embedding(query, 'neutral', 2)
                res = gateway.embeddings.create(model=gateway.policy.embedding_model, input=query)
                qvec = res.data[0].embedding
            if decision.restricted: raise ValueError('Synthetic case restricted')
            q = np.asarray(qvec); q = q / max(np.linalg.norm(q), 1e-12)
            semantic = [{**r, 'similarity': float(np.dot(q, v) / max(np.linalg.norm(v), 1e-12))}
                        for r, v in zip(records, vectors)]
            semantic.sort(key=lambda r: -r['similarity'])
            class Cache:
                chat = gateway.chat
                def __init__(self): self.embeddings = SimpleNamespace(create=self.embed)
                def embed(self, *, model, input):
                    lookup = {query: qvec, **dict(zip(docs, vectors))}
                    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=lookup[x])
                                                for i, x in enumerate(input)], usage=SimpleNamespace(prompt_tokens=0))
            results = {}
            for arm in ARMS:
                tick = time.perf_counter()
                with usage_scope() as usage:
                    if arm == 'full': chosen = records
                    elif arm == 'recent':
                        chosen = []
                        for r in sorted(records, key=lambda r: -r['time'])[:10]:
                            if token_count(format_memory([*chosen, r])) <= 1200: chosen.append(r)
                    elif arm == 'hybrid': chosen = select_hybrid_memory(query, records, semantic, limit=10, token_budget=1200)
                    elif len(records) <= 20:
                        chosen = select_hybrid_memory(query, records, semantic, limit=10, token_budget=1200)
                    else:
                        chosen, _ = ListwiseMemorySelectorV3(Cache()).select(query, records,
                            question_date='2026-12-15', token_budget=1200, limit=10)
                    memory = format_memory(chosen)
                    prompt = build_prompt(query, 'neutral', memory, 'none',
                                          (examples or '')[:3000] if relevance >= .55 else '', '2026-12-15')
                    answer = LunaDialogue(gateway).invoke(prompt).content
                results[arm] = {'response': answer, 'correct': case['answer'].casefold() in answer.casefold(),
                    'old_mentioned': case['old'].casefold() in answer.casefold(),
                    'evidence': any(r['record_id'] == 'current' for r in chosen),
                    'memory_tokens': token_count(memory), 'usage': usage, 'elapsed_s': time.perf_counter()-tick}
            append(dest, {'case_id': case['id'], 'condition': case['id'].split('-')[1],
                          'index_usage': index_usage, 'shared_usage': shared, 'arms': results})
            print('context', case['id'], flush=True)
    finally: gateway.client.close()
    data = rows(dest)
    result = {'n': len(data), 'index_usage': usage_summary([u for r in data for u in r['index_usage']]),
              'shared_usage': usage_summary([u for r in data for u in r['shared_usage']]), 'conditions': {}}
    for condition in CONDITIONS:
        subset = [r for r in data if r['condition'] == condition]
        result['conditions'][condition] = {a: {
            'accuracy': sum(r['arms'][a]['correct'] for r in subset)/len(subset),
            'evidence_coverage': sum(r['arms'][a]['evidence'] for r in subset)/len(subset),
            'mean_memory_tokens': sum(r['arms'][a]['memory_tokens'] for r in subset)/len(subset),
            'usage': usage_summary([u for r in subset for u in r['arms'][a]['usage']])} for a in ARMS}
    save(out / 'analysis.json', result)


if __name__ == '__main__': run()
