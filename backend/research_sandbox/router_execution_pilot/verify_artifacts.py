"""Read-only final verification; no provider generation or dataset mutation."""
import csv
import hashlib
import importlib.metadata
import json
import os
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'docs/revision/router_execution_pilot';RAW=OUT/'raw'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
manifest=read(OUT/'candidate_source_manifest.json')
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in manifest['sources'].items())
generations=[read(p) for p in RAW.glob('dev??_?.json')]
scores=[read(p) for p in RAW.glob('dev??_?_score.json')]
assert len(generations)==len(scores)==72
assert len({(r['case_id'],r['arm']) for r in generations})==72
assert Counter((r['arm'],r['execution_position']) for r in generations)==Counter({(a,i):8 for a in 'ABC' for i in (1,2,3)})
assert not list(RAW.glob('*_failure.json'))
for r in generations:
    if r['shared_safety_restricted']:
        assert not any(e.get('event') in ('primary_plan','preactivation','supplement_plan') for e in r['route']['runtime_trace'])
        assert r['route']['activated_agents']==['safety']
    assert not r['route']['errors_and_fallbacks']
raw_calls=[json.loads(x) for x in (RAW/'provider_ledger.jsonl').read_text().splitlines()]
assert len(raw_calls)==341 and len({r['event_id'] for r in raw_calls})==341
assert all(r['status']==200 and r['usage_available'] for r in raw_calls)
assert all((r.get('cached_input_tokens') or 0)+(r.get('cache_write_tokens') or 0)<=(r.get('input_tokens') or 0) for r in raw_calls)
assert Counter(r['model'] for r in raw_calls)==Counter({'gpt-6-luna':177,'text-embedding-3-small':164})
rank_inputs=defaultdict(dict)
for r in raw_calls:
    if r['scope']=='runtime' and r['operation']=='memory_rank':rank_inputs[r['case_id']][r['arm']]=r['input_sha256']
rank_hash_matches=sum(len(set(v.values()))==1 for v in rank_inputs.values())
hash_differences={k:v for k,v in rank_inputs.items() if len(set(v.values()))!=1}
for cid in hash_differences:
    inputs={a:[r['input_sha256'] for r in raw_calls if r['scope']=='runtime' and r['case_id']==cid and r['arm']==a and r['operation']=='embedding'] for a in 'ABC'}
    assert inputs['A']==inputs['B']==inputs['C']
prefix=read(RAW/'owner_run.json')['prefix']
assert prefix.startswith('lunaexp_routerpilot_')
from dotenv import load_dotenv
load_dotenv(ROOT/'backend/.env',override=False)
from neo4j import GraphDatabase
driver=GraphDatabase.driver(os.environ.get('NEO4J_URI','bolt://localhost:7687'),auth=(os.environ.get('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD']))
with driver.session() as session:
    leftover=session.run('MATCH (u:User) WHERE u.id STARTS WITH $prefix RETURN count(u) AS n',prefix=prefix).single()['n']
driver.close();assert leftover==0
result={'source_hashes_unchanged':True,'assigned_generations':72,'score_checkpoints':72,'successful_blind_scores':sum(s.get('status')=='ok' for s in scores),
    'safety_restricted_base_cases':sum(read(p)['restricted'] for p in RAW.glob('dev??_safety.json')),
    'balanced_positions':True,'failures':0,'physical_pilot_requests':341,'priceable_requests':341,
    'model_counts':dict(Counter(r['model'] for r in raw_calls)),'cache_write_tokens':'reported where available; null otherwise',
    'ranker_input_hash_matches':rank_hash_matches,'ranker_input_case_count':len(rank_inputs),
    'ranker_input_hash_differences':hash_differences,
    'ranker_input_difference_note':'dev04 A pool input hash differs despite identical embedding request inputs in all arms. Shared policy/data does not imply byte-identical ranking pools. Cause not isolated; no reruns.',
    'remaining_exact_pilot_owner_nodes':leftover,'protected_holdouts_opened':False,
    'packages':{name:importlib.metadata.version(name) for name in ('openai','langgraph','neo4j','chromadb','tiktoken','transformers','torch')},
    'analysis_only_corrections':['evidence_eligibility.json','telemetry_correction.json']}
(OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
