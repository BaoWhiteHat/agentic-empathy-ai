"""Reconstruct historical P9B optimized-arm costs from saved call records only."""
from collections import Counter
from pathlib import Path
import csv, json

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'backend/evaluate/benchmark/results/phase9b/final'
DOC=ROOT/'docs/revision/p9b_dynamic_verification'
ledger={}; details=[]
for bench in ('B1','B2','B3'):
 for rep in (1,2,3):
  path=BASE/bench/f'p9b_final_r{rep}_20261219/run/responses'
  for file in path.glob('*.json'):
   row=json.loads(file.read_text(encoding='utf-8'));arm=row['configuration']
   if arm not in ('p9b_optimized_full','p9b_optimized_dynamic'):continue
   for key in ('calls','indexing_calls'):
    for c in row.get(key,[]):
     scope='runtime' if key=='calls' else 'index'
     group=(arm,bench,rep,scope,c.get('stage'),c.get('model'))
     v=ledger.setdefault(group,Counter());v['calls']+=1
     for field in ('input_tokens','cached_input_tokens','output_tokens','reasoning_tokens','embedding_tokens'):
      v[field]+=int(c.get(field,0) or 0)
     if 'cache_write_tokens' not in c:v['cache_write_missing']+=1
for group,v in sorted(ledger.items()):
 arm,bench,rep,scope,stage,model=group
 cost=((v['input_tokens']-v['cached_input_tokens'])*.1+v['cached_input_tokens']*.01+v['output_tokens']*.5+v['embedding_tokens']*.02)/1e6
 details.append({'arm':arm,'benchmark':bench,'repetition':rep,'scope':scope,'stage':stage,'model':model,**v,
                 'cost_assuming_missing_writes_zero_usd':cost})
DOC.mkdir(parents=True,exist_ok=True)
(DOC/'historical_stage_costs.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
fields=['arm','benchmark','repetition','scope','stage','model','calls','input_tokens','cached_input_tokens','output_tokens',
        'reasoning_tokens','embedding_tokens','cache_write_missing','cost_assuming_missing_writes_zero_usd']
with (DOC/'historical_stage_costs.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(details)
print('Saved historical stage groups:',len(details))
