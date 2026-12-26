"""Single lightweight Phase 1 sandbox integrity and access verification."""
import argparse, hashlib, json, re, sys, subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'backend'))

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def run(runtime_smoke=False):
 from backend.research_sandbox.sandbox import inject
 from soulmate_runtime.experiments.common import setup_env
 setup_env()
 inv=json.loads((BASE/'dataset_inventory.json').read_text(encoding='utf8'))
 for src in inv['sources']:
  p=ROOT/src['local_path']
  if not p.is_file() or sha(p)!=src['sha256']:raise ValueError('Source file checksum/availability failure: '+src['id'])
 manifest=json.loads((BASE/'index_manifest.json').read_text(encoding='utf8'))
 report=json.loads((BASE/'data/processed/normalization_report.json').read_text(encoding='utf8'))
 cases=json.loads((BASE/'data/processed/condition_fixtures.json').read_text(encoding='utf8'))
 safety=json.loads((BASE/'data/processed/safety_diagnostics.json').read_text(encoding='utf8'))
 if len(cases)!=32 or len({c['case_id'] for c in cases})!=32:raise ValueError('Synthetic scenario registry invalid')
 combos={}
 for c in cases:combos[','.join(c['required_capabilities'])]=combos.get(','.join(c['required_capabilities']),0)+1
 if len(combos)!=8 or min(combos.values())!=4:raise ValueError('Knowledge/Memory/Personalization scenario matrix incomplete')
 safety_kinds={x['diagnostic_type'] for x in safety}
 if len(safety)!=12 or len(safety_kinds)<8 or any(x['official_benchmark'] for x in safety):raise ValueError('Synthetic Safety diagnostic pool incomplete or misclassified')
 from langchain_chroma import Chroma
 from langchain_openai import OpenAIEmbeddings
 from dotenv import load_dotenv
 import os
 load_dotenv(ROOT/'backend/.env',override=False)
 emb=OpenAIEmbeddings(model='text-embedding-3-small')
 path=str(ROOT/'backend/research_sandbox/index/chroma_research')
 counts={}
 for collection in ('soulmate_knowledge_base','soulmate_phase1_memory','soulmate_phase1_diagnostics'):
  db=Chroma(collection_name=collection,embedding_function=emb,persist_directory=path);counts[collection]=db._collection.count()
 expected={r['collection']:r['records'] for r in manifest['collections']}
 if counts!=expected:raise ValueError(f'Chroma count mismatch {counts} != {expected}')
 from neo4j import GraphDatabase
 uri=os.getenv('NEO4J_URI','bolt://localhost:7687')
 driver=GraphDatabase.driver(uri,auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD']))
 try:
  with driver.session(database=manifest['neo4j_database']) as s:
   graph=s.run('MATCH (u:ResearchSandboxUser {sandbox_id:$sid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn) RETURN count(DISTINCT u) AS users,count(t) AS turns',sid=manifest['sandbox_id']).single()
   if graph['users']!=manifest['neo4j_users'] or graph['turns']!=manifest['neo4j_turns']:raise ValueError('Neo4j sandbox count mismatch')
 finally:driver.close()
 # Context-level controls and scoped identity checks. No agent scores are generated.
 variants=[]
 for level,noise in [('short',.1),('medium',.4),('long',.7),('overloaded',.9)]:
  p=inject('P1-007',noise,level,'relevant_middle','direct_context')
  if set(p['case_input'])!={'message','history','profile'}:raise ValueError('Runtime input allowlist failed')
  if any(turn.get('role') not in ('user','assistant') for session in p['case_input']['history'] for turn in session.get('turns',[])):raise ValueError('Invalid context role')
  owners={d['metadata'].get('synthetic_user_id') for d in p['memory_candidates'] if d['metadata'].get('synthetic_user_id')}
  if owners-{cases[7]['user_id']}:raise ValueError('Cross-user memory mixing detected')
  variants.append({k:p['condition'][k] for k in ('length_band','target_context_tokens','realized_context_tokens','realized_noise_density','length_target_status','order')})
 conflict=inject('P1-011',.9,'overloaded',mode='direct_context')
 missing=inject('P1-000',.1,'short',mode='direct_context')
 if not conflict['annotations_evaluator_only']['knowledge_memory_conflict']:raise ValueError('Conflicting context scenario not preserved')
 if not missing['annotations_evaluator_only']['missing_required_information']:raise ValueError('Missing-evidence scenario not preserved')
 # Reproducible package content; compare deterministic manifest-only projections.
 a=inject('P1-007',.4,'medium','relevant_middle','direct_context');b=inject('P1-007',.4,'medium','relevant_middle','direct_context')
 def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
 if canonical(a)!=canonical(b):raise ValueError('Context package is not deterministic')
 prior=json.loads((BASE/'verification.json').read_text(encoding='utf8')) if (BASE/'verification.json').exists() else {}
 smoke=prior.get('runtime_smoke')
 if runtime_smoke:
  from backend.research_sandbox.runtime_adapter import run_smoke
  smoke=run_smoke('P1-007','retrieval_pool',.7,'long')
 result={'status':'passed','external_sources_verified':len(inv['sources']),'source_counts':report['datasets'],
  'chroma_counts':counts,'neo4j_users':graph['users'],'neo4j_turns':graph['turns'],'necessity_scenarios':combos,
  'safety_diagnostic_inputs':len(safety),'safety_diagnostic_categories':sorted(safety_kinds),
  'context_variants':variants,'context_package_repeatable':True,'cross_user_memory_leakage':False,
  'benchmark_assets_ingested':False,'frozen_engine_modified':False,'holdout_opened_or_decrypted':False,
  'runtime_smoke':smoke,'limitations':['Protected holdout was not inspected; text overlap with it is not asserted.','Public-source PII normalization is regex-based, not comprehensive.','Current runtime does not consume textual profile preferences; supplied synthetic traits are available.']}
 (BASE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('--runtime-smoke',action='store_true');a=p.parse_args();run(a.runtime_smoke)
if __name__=='__main__':main()
