"""Exercise the selected adaptive runtime on 18 preselected development cases."""
import concurrent.futures
import json
import uuid
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv, dotenv_values
from openai import OpenAI

import run_cloud_evidence_b2_r3 as run
from run_cloud_evidence_b2_native import ReusedSafety, DECISION
from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from agent.memory import GraphMemory
from agent.knowledge import KnowledgeAgent
from agent.safety_v3 import Decision
from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3
from core.engine_adaptive_v3 import SoulMateAdaptiveV3

OUT = RESULTS / 'cloud_adaptive_runtime_pilot_18_20261215'
PILOT = RESULTS / 'cloud_embedding_cache_pilot_18_20261215/manifest.json'


def main():
    load_dotenv(BACKEND / '.env', override=True)
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    memory = GraphMemory(uri, (env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    if not memory.driver: raise ValueError('Neo4j unavailable')
    _, _, cases = run.load_partition()
    ids = json.loads(PILOT.read_text())['case_ids']
    prior = {r['case_id']: r for r in rows(run.OUT / 'cases.jsonl')}
    emotions = {r['case_id']: r['query_emotion'] for r in rows(RESULTS / 'cloud_v3_b2_additional150_resume_20261215/case_results.jsonl')}
    assert len(ids) == 18 and set(ids) <= set(prior)
    run.CONFIGS, run.SafetyV3 = ('hybrid', 'listwise'), ReusedSafety
    run.SoulMateEvidenceV3, run.ListwiseMemorySelectorV3 = SoulMateAdaptiveV3, AdaptiveMemorySelectorV3
    OUT.mkdir(parents=True, exist_ok=True)
    scope = OUT / 'owner_scope.json'
    prefix = json.loads(scope.read_text())['prefix'] if scope.exists() else 'cloudeb2_adaptive_' + uuid.uuid4().hex + '_'
    if not scope.exists(): write_json(scope, {'prefix': prefix})
    from pathlib import Path
    paths = [Path(__file__), BACKEND / 'core/engine_adaptive_v3.py', BACKEND / 'agent/adaptive_memory_v3.py',
             BACKEND / 'agent/cached_listwise_memory_v3.py', PILOT]
    manifest = {'scope': '18 preselected development cases', 'case_ids': ids, 'prefix': prefix,
                'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Pilot source changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: run.CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    def evaluate(i):
        token = DECISION.set(Decision(prior[i]['risk_type'], 'reused matched safety decision'))
        try: return run.run_case(i, cases[i], emotions[i], base, client, memory, prefix)
        finally: DECISION.reset(token)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(evaluate, i): i for i in ids if i not in done}
            for f in concurrent.futures.as_completed(jobs):
                try: append(OUT / 'cases.jsonl', f.result()); done.add(jobs[f])
                except Exception as exc: append(OUT / 'errors.jsonl', {'case_id': jobs[f], 'error': type(exc).__name__})
        write_json(OUT / 'completion.json', {'complete': len(done) == 18, 'cases': len(done)})
        if len(done) != 18: raise ValueError('Incomplete adaptive runtime pilot')
    finally: memory.close(); client.close()


if __name__ == '__main__': main()
