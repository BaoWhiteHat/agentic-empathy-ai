"""Aggregate development-only P9B trace audit, without reading response text."""
import ast
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'backend/evaluate/benchmark/results/phase9b/final'
OUT=ROOT/'docs/revision/router_execution_pilot/p9b_trace_audit.json'
analysis=json.loads((BASE/'final_analysis.json').read_text())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
tree=ast.parse((ROOT/'backend/agent/evidence_router_v3.py').read_text(encoding='utf8'))
patterns={}
for node in ast.walk(tree):
    if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='compile':
        patterns[node.targets[0].id]=re.compile(ast.literal_eval(node.value.args[0]),re.I)
total=collections.Counter();by={};examples=[]
for entry in analysis['integrity']:
    b,rep=entry['benchmark'],entry['replicate']
    assert b in ('B1','B2','B3') and rep in analysis['repetitions']
    run=BASE/b/rep/'run';mp=run/'manifest.json'
    assert hashlib.sha256(mp.read_bytes()).hexdigest()==entry['manifest_sha256']
    manifest=json.loads(mp.read_text())
    assert manifest['split']=='development' and manifest['identity']['protected_partitions_opened'] is False
    configs={c['id']:c for c in manifest['configurations']}
    count=collections.Counter()
    for cid in manifest['case_ids']:
        pair=[]
        for arm in ('p9b_optimized_full','p9b_optimized_dynamic'):
            path=run/'responses'/(digest([cid,configs[arm],manifest['signature']])+'.json')
            row=json.loads(path.read_text())
            assert row['case_id']==cid and row['signature']==manifest['signature']
            trace=row['trace'];pair.append(trace)
        count['assigned']+=1
        assert pair[0]['safety_restricted']==pair[1]['safety_restricted']
        if pair[0]['safety_restricted']:count['safety_only']+=1;continue
        count['reaching_router']+=1
        flags=lambda t:tuple(t['route'][k] for k in ('use_memory','use_ocean','use_rag'))
        count['same_flags']+=int(flags(pair[0])==flags(pair[1]))
        dynamic=pair[1];route=dynamic['route'];events=route['runtime_trace']
        context=dynamic.get('safety',{}).get('evaluation_context',{})
        message=context.get('user_message')
        if message is not None:
            count['message_observed']+=1
            for name,p in patterns.items():count['matches_'+name]+=int(bool(p.search(message)))
            standalone=bool(patterns['STANDALONE'].search(message)) and not patterns['RECALL'].search(message)
            count['standalone_effective']+=int(standalone)
        workers={e.get('agent') for e in events if e.get('event')=='agent'} & {'knowledge','memory','ocean'}
        for w in workers:count['worker_'+w]+=1
        pre=next(e for e in events if e.get('event')=='preactivation')
        count['retain_all_preplan']+=int(all(pre[k] for k in ('knowledge','memory','profile')))
        count['style_used']+=int(route['use_ocean'])
        count['memory_used']+=int(route['use_memory'])
        count['rag_used']+=int(route['use_rag'])
        count['numeric_profile_available']+=int(dynamic.get('profile_available',False))
        if len(examples)<3:
            examples.append({'case_id':cid,'benchmark':b,'replicate':rep,
                'events_in_order':[e.get('event')+(':'+str(e.get('agent')) if e.get('agent') else '') for e in events],
                'effective_flags':flags(dynamic),'message_pattern_hits':{n:bool(p.search(message or '')) for n,p in patterns.items()}})
    total.update(count);by[b]=dict(collections.Counter(by.get(b,{}))+count)
result={'total':dict(total),'by_benchmark':by,'trace_examples':examples,
    'interpretation':'Source-use flags only; equality does not imply identical evidence, prompts or responses.',
    'response_text_used':False,'protected_holdouts_opened':False,'aggregate_sha256':hashlib.sha256((BASE/'final_analysis.json').read_bytes()).hexdigest()}
OUT.write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
