from pathlib import Path
import json,hashlib,os,sys,csv,collections,platform,importlib.metadata as md
from dotenv import dotenv_values
b=Path('backend/evaluate/benchmark')
r=b/'results/b1_500_no_overlap'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def data(n):return json.loads((r/n).read_text(encoding='utf8'))
keys=[v.encode() for k,v in dotenv_values('backend/.env').items() if v and len(v)>=8 and any(t in k for t in ('KEY','PASSWORD','SECRET','TOKEN'))]
assert data('corpus_audit.json')['validated']
assert all(sha(Path(p))==v for p,v in data('original_hashes.json').items())
assert sha(r/'test_seekers_b1_500.csv')==data('corpus_audit.json')['test_sha256']
assert all(v==sha(b/n) for n,v in data('evaluator.json')['freeze']['files'].items() if n.endswith('.py'))
for f in r.rglob('*'):
 if f.is_file() and f.suffix in ['.csv','.json','.jsonl','.py']:
  content=f.read_bytes()
  assert not any(v in content for v in keys)
manifest=dict(project='SoulMate BME11 154',experiment='b1_500_no_overlap',mode='clean',seed=42,N=500,model='gpt-4o-mini',temperature=0,embedding='text-embedding-3-small',perception='SamLowe/roberta-base-go_emotions@d75048347613a25d77de8cf6412eaae9fa7b26be',python=platform.python_version(),versions={n:md.version(n) for n in ('chromadb','neo4j','scipy','openai','numpy','pandas','langchain-openai','torch','transformers')},evaluator=data('evaluator.json')['freeze'],assignment=data('dimension_assignment.json'),originals_verified=True,corpus='corpus_audit.json',source_hashes={f.name:sha(f) for f in [*b.glob('b1*.py'),*Path('backend/data/epitome').glob('*.csv')]}, stages={})
data_removed=set(data('corpus_audit.json')['removed_ids'])
for folder in (r/'smoke',r):
 events=folder/'events.jsonl'
 if not events.exists():continue
 logs=[json.loads(line) for line in events.open(encoding='utf8')]
 unique={(e['sp_id'],e['benchmark_mode'],e['config']) for e in logs}
 assert len(logs)==len(unique)==len({e['user_id'] for e in logs})
 assert all(e['clean_start'] and not set(e['retrieved_ids']).intersection(data_removed) for e in logs)
 calls=[c for e in logs for c in e['calls']]
 assert all(c['messages'] and c['prompt_hash'] and c['temperature']==0 for c in calls if c['kind']!='embedding')
 scored=folder/'scored_responses_b1_500.csv'
 counts=collections.Counter(e['config'] for e in logs)
 if scored.exists():
  rows=read(scored)
  assert len(rows)==len(logs)==(30 if folder!=r else 3000)
  assert unique=={(e['sp_id'],e['benchmark_mode'],e['config']) for e in rows}
  assert all(all(e[d+'_score'] in ('0','1','2') for d in ['ER','IP','EX']) and sum(int(e[d+'_score']) for d in ['ER','IP','EX'])==int(e['total_score']) for e in rows)
 manifest['stages'][folder.name]=dict(counts=counts,calls=collections.Counter(c['kind'] for c in calls),scored=scored.exists(),retrieval=sum(bool(e['retrieved_ids']) for e in logs))
for mode,folder in [('historical',r),('smoke',r/'smoke'),('full',r)]:
 dest=folder/('historical_rescored.csv' if mode=='historical' else 'scored_responses_b1_500.csv')
 if not dest.exists():continue
 for d,suffix in manifest['assignment']['dimension_to_filename_suffix'].items():
  saved=json.loads((folder/f'{mode}_{suffix}.json').read_text())
  src=(b/'results/b1_500' if mode=='historical' else folder)/'generated_responses_b1_500.csv'
  assert saved['signature']==[sha(src),sha(r/'evaluator.json')]
  for row in read(dest):
   key=json.dumps([row[c] for c in ('sp_id','benchmark_mode','config')])
   assert int(row[d+'_score'])==saved['scores'][key]
print(manifest['stages'])
manifest['outputs_sha256']={f.relative_to(r).as_posix():sha(f) for f in r.rglob('*') if f.is_file() and f.name!='experiment_manifest.json'}
(r/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2))
