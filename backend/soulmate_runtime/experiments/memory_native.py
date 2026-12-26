"""Native Recent History and GraphMemory v1 controls on the same B2 cases."""
import asyncio
import concurrent.futures
from collections import Counter
from pathlib import Path
from statistics import mean

from .common import BACKEND, OUT, append, clean, knowledge, local_memory, manifest, owner_prefix, rows, save, setup_env, sha, system
from agent.safety_v3 import Decision
from run_cloud_evidence_b2 import graphmemory_v1_ids
from run_benchmark_b2_200_revised import prepare_history, score_answer
from ..runtime import Runtime, make_gateway, usage_scope
from .memory import select_cases, seed_history
from .score import contrast, usage_summary


class Native:
    def __init__(self, method): self.method = method
    def select(self, query, records, **kwargs):
        if self.method == 'recent_native':
            chosen = sorted(records, key=lambda r: -float(r['time']))[:10]
            return list(reversed(chosen)), {'status': self.method}
        turns = [{'record_id': r['record_id'], 'timestamp': r['time'], 'user_input': r['input'],
                  'assistant_response': r['response']} for r in records]
        ids = graphmemory_v1_ids(query, turns, 'neutral')
        by_id = {r['record_id']: r for r in records}
        return [by_id[i] for i in ids if i in by_id], {'status': self.method}


def run():
    setup_env(); out = OUT / 'b2_native'; prefix = owner_prefix(out)
    ids, cases = select_cases(32)
    original = {r['case_id']: r for r in rows(OUT / 'b2/generation.jsonl')}
    assert set(ids) == set(original)
    manifest(out, 'native_b2_controls', [Path(__file__), OUT / 'b2/generation.jsonl'],
             {'ids': ids, 'arms': ['recent_native', 'graph_native'], 'owner_prefix': prefix,
              'emotion': 'neutral for all arms, as in matched study', 'budget': 'original 10-turn policy'})
    done = {r['case_id'] for r in rows(out / 'generation.jsonl')}; gateway, memory = make_gateway(), local_memory()
    base = knowledge(gateway, BACKEND / 'chroma_db_b2_revised')
    def work(identity):
        case = cases[identity]; history = prepare_history(case); turns = history['turns']
        uid = prefix + identity; decision = Decision(original[identity]['risk'], 'reused shared screen')
        try:
            with usage_scope() as shared: mapping = seed_history(memory, uid, turns, gateway) if not decision.restricted else {}
            by_time = {float(t['timestamp']): t for t in turns}
            evidence = set(map(str, history['eligible_evidence_session_ids'])); arms = {}
            for arm in ('recent_native', 'graph_native'):
                runtime = Runtime(system(base, memory), gateway); runtime.engine.audit_selection = True
                runtime.engine.memory_selector = Native(arm)
                import time
                tick = time.perf_counter()
                with usage_scope() as usage:
                    response, route, _ = asyncio.run(runtime.process_brain_agentic(case['question'], uid, 'neutral',
                        save_ai_response=False, persist_turn=False, precomputed_safety=decision,
                        question_date=case['question_date']))
                op = route.get('operational_metrics', {})
                selected = [by_time[mapping[x]] for x in op.get('selected_record_ids', [])]
                sessions = {str(t['session_id']) for t in selected}
                arms[arm] = {'response': response, 'correct': bool(score_answer(response, case['answer'])[3]),
                    'session_recall': len(sessions & evidence)/max(1, len(evidence)),
                    'memory_tokens': op.get('selected_memory_tokens', 0), 'usage': usage,
                    'elapsed_s': time.perf_counter()-tick}
            return {'case_id': identity, 'shared': shared, 'arms': arms}
        finally: clean(memory, uid, prefix)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for f in concurrent.futures.as_completed([pool.submit(work, i) for i in ids if i not in done]):
                r = f.result()
                if any(u['kind'].endswith('error') for u in r['shared'] + [u for a in r['arms'].values() for u in a['usage']]):
                    raise RuntimeError('Provider error')
                append(out / 'generation.jsonl', r); done.add(r['case_id'])
    finally: memory.close(); gateway.client.close()
    assert set(done) == set(ids)


def analyze():
    matched = {r['case_id']: r for r in rows(OUT / 'b2/generation.jsonl')}
    native = {r['case_id']: r for r in rows(OUT / 'b2_native/generation.jsonl')}
    if set(matched) != set(native): raise ValueError('Incomplete native control')
    ids = sorted(matched)
    data = {i: {**matched[i]['arms'], **native[i]['arms']} for i in ids}
    arms = tuple(data[ids[0]])
    def vals(a, metric): return [data[i][a][metric] for i in ids]
    result = {'n': len(ids), 'means': {a: {'accuracy': mean(vals(a, 'correct')),
        'session_recall': mean(vals(a, 'session_recall')), 'memory_tokens': mean(vals(a, 'memory_tokens')),
        'elapsed_s': mean(vals(a, 'elapsed_s')), 'ranking': dict(Counter(data[i][a].get('ranking') or 'restricted' for i in ids)),
        'usage': usage_summary([u for i in ids for u in data[i][a]['usage']])} for a in arms},
        'paired': {a + ' vs ' + b: {m: contrast(vals(a, m), vals(b, m)) for m in ('correct', 'session_recall', 'memory_tokens', 'elapsed_s')}
                   for j, a in enumerate(arms) for b in arms[:j]},
        'shared_usage': usage_summary([u for i in ids for r in (matched[i], native[i]) for u in r['shared']]),
        'limitations': ['32 inspected development cases', 'one safety-restricted case included',
            'answer matching uses normalized phrase containment', 'native policies can use a different token count',
            'index seeding is repeated for the native control run and included in shared usage']}
    save(OUT / 'b2/analysis.json', result)


if __name__ == '__main__':
    import sys
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
