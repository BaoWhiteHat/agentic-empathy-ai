"""Test owner-scoped embedding reuse on a fixed development-only sample.

Warm and uncached replay use the cold ranker's exact response. No final case is read.
"""
import concurrent.futures
import hashlib
import json
import sys
import time
import uuid
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from run_cloud_evidence_b2_r3 import CloudMeter, seed, clean
from run_v3_memory_controls_b2_additional150 import load_partition
from run_benchmark_b2_200_revised import prepare_history
sys.path.insert(0, str(BACKEND))
from agent.memory import GraphMemory
from agent.context_evidence_v3 import graph_candidates
from agent.cached_listwise_memory_v3 import CachedOwnerListwiseV3
from agent.listwise_memory_v3b import ListwiseMemorySelectorV3

OUT = RESULTS / 'cloud_embedding_cache_pilot_18_20261215'


class Recorder:
    def __init__(self, meter):
        self.meter, self.vectors, self.rank = meter, {}, None
        self.embeddings = SimpleNamespace(create=self.embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.complete))

    def embed(self, *, model, input):
        response = self.meter.embed(model=model, input=input)
        for item in response.data: self.vectors[input[item.index]] = item.embedding
        return response

    def complete(self, **kwargs):
        self.rank = (kwargs, self.meter.create(**kwargs))
        return self.rank[1]


class Replay:
    def __init__(self, recorder, embeddings):
        self.recorder = recorder
        self.embeddings = SimpleNamespace(create=embeddings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.complete))

    def complete(self, **kwargs):
        if kwargs != self.recorder.rank[0]: raise ValueError('Ranker input changed')
        return self.recorder.rank[1]

    def embed(self, *, model, input):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=self.recorder.vectors[t]) for i, t in enumerate(input)],
                               usage=SimpleNamespace(prompt_tokens=0))


def main():
    load_dotenv(BACKEND / '.env', override=True)
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver: raise ValueError('Neo4j unavailable')
    _, ids, cases = load_partition()
    histories = {i: prepare_history(cases[i])['turns'] for i in ids}
    ordered = sorted(ids, key=lambda i: (len(histories[i]), i))
    thirds = [ordered[:50], ordered[50:100], ordered[100:]]
    chosen = [i for group in thirds for i in sorted(group, key=lambda x: hashlib.sha256(('cache-pilot-v1|' + x).encode()).hexdigest())[:6]]
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_cache_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    paths = [__file__, BACKEND / 'agent/cached_listwise_memory_v3.py', BACKEND / 'agent/listwise_memory_v3b.py']
    from pathlib import Path
    manifest = {'case_ids': chosen, 'selection': 'six hash-selected cases per history-length third',
                'source_hashes': {str(Path(p).relative_to(ROOT)): sha(p) for p in paths},
                'scope': 'retrieval equivalence and embedding reuse, same ranking response', 'prefix': prefix}
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Pilot source changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)

    def evaluate(i):
        uid, meter = prefix + i, CloudMeter(client)
        try:
            seed(memory, uid, histories[i], meter)
            records = graph_candidates(memory, uid)
            rec = Recorder(meter)
            opts = {'question_date': str(cases[i]['question_date']), 'token_budget': 1200, 'limit': 10}
            query = str(cases[i]['question'])
            n, tick = len(meter.calls), time.perf_counter()
            cold, cm = CachedOwnerListwiseV3(rec).for_user(memory, uid).select(query, records, **opts)
            cold_s, cold_calls = time.perf_counter() - tick, meter.calls[n:]
            replay = Replay(rec, meter.embed)
            n, tick = len(meter.calls), time.perf_counter()
            warm, wm = CachedOwnerListwiseV3(replay).for_user(memory, uid).select(query, records, **opts)
            warm_s, warm_calls = time.perf_counter() - tick, meter.calls[n:]
            raw, _ = ListwiseMemorySelectorV3(Replay(rec, replay.embed)).select(query, records, **opts)
            same = [r['record_id'] for r in cold] == [r['record_id'] for r in warm] == [r['record_id'] for r in raw]
            if not same: raise ValueError('Cached ranking differs')
            return {'case_id': i, 'history_turns': len(records), 'same_selected_ids': same, 'cold_s': cold_s,
                    'warm_s_excluding_replayed_rerank': warm_s, 'cold_metrics': cm, 'warm_metrics': wm,
                    'cold_calls': cold_calls, 'warm_calls': warm_calls}
        finally: clean(memory, uid)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(evaluate, i): i for i in chosen if i not in done}
            for future in concurrent.futures.as_completed(futures):
                try: append(OUT / 'cases.jsonl', future.result()); done.add(futures[future])
                except Exception as exc: append(OUT / 'errors.jsonl', {'case_id': futures[future], 'error': type(exc).__name__, 'detail': str(exc)[:200]})
        write_json(OUT / 'completion.json', {'complete': len(done) == 18, 'cases': len(done)})
        if len(done) != 18: raise RuntimeError('Incomplete cache pilot')
    finally: memory.close(); client.close()


if __name__ == '__main__': main()
