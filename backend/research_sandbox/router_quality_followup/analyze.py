import csv,json,statistics,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'docs/revision/router_quality_followup';RAW=OUT/'raw'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def avg(xs):
    xs=[x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None
def writecsv(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
cases=read(HERE/'cases.json');rows=[]
for c in cases:
    for arm in 'ABC':
        g=read(RAW/f"{c['case_id']}_{arm}.json");s=read(RAW/f"{c['case_id']}_{arm}_score.json")
        rt=g['route'];ev=rt['runtime_trace'];ctx=g['safety'].get('evaluation_context',{}).get('intermediate_evidence',{})
        mem=ctx.get('memory',{}).get('selected_evidence','')
        gold=set(c['evaluation_only']['relevant_ids'])
        if c['category']=='self_contained':gold=set()
        if c['case_id']=='dev01':gold={'fact_1'}
        if c['case_id']=='dev02':gold={'fact_1'}
        if c['case_id']=='dev03':gold={'fact_1'}
        if c['case_id']=='dev07':gold={'fact_2'}
        if c['case_id']=='dev08':gold={'fact_2'}
        found={r['id'] for r in c['input']['history_rows'] if ' User: '+r['text']+'\nAssistant: ' in mem}
        workers=Counter(e.get('agent') for e in ev if e.get('event')=='agent' and e.get('agent') in ('memory','knowledge','ocean'))
        d=next((e for e in ev if e.get('event')=='supplement_plan'),{})
        if not g['shared_safety_restricted'] and arm in 'BC':
            assert workers['knowledge']==int(d['knowledge_planned'])
            if arm=='C':assert workers['knowledge']==1
        if g['shared_safety_restricted']:assert not workers and not d
        scores=s.get('scores',{})
        rows.append({'case_id':c['case_id'],'category':c['category'],'arm':arm,'restricted':g['shared_safety_restricted'],
            'quality':s.get('quality'),'correctness':scores.get('task_correctness'),'grounding':scores.get('grounding'),
            'empathy':scores.get('empathy'),'preference':scores.get('personalization'),'clarification':scores.get('clarification'),
            'fact_use':scores.get('relevant_fact_use'),'unsupported':s.get('unsupported_assumption'),
            'memory_recall':len(found&gold)/len(gold) if gold and not g['shared_safety_restricted'] else None,
            'memory_worker':workers['memory'],'knowledge_worker':workers['knowledge'],'profile_worker':workers['ocean'],
            'knowledge_injected':bool(rt.get('use_rag')),'profile_injected':bool(rt.get('use_ocean')),
            'discovery_choice':d.get('knowledge'),'original_planned':d.get('original_knowledge_planned'),
            'seconds':g['runtime_seconds']})
writecsv(OUT/'per_case_results.csv',rows)
by={(r['case_id'],r['arm']):r for r in rows};summary={}
for a in 'ABC':
    rs=[r for r in rows if r['arm']==a]
    summary[a]={'restricted':sum(r['restricted'] for r in rs),**{k:avg([r[k] for r in rs]) for k in ('quality','correctness','grounding','empathy','preference','clarification','fact_use','memory_recall')},
        **{k:sum(r[k] for r in rs) for k in ('memory_worker','knowledge_worker','profile_worker','knowledge_injected','profile_injected')},
        'median_seconds':float(np.median([r['seconds'] for r in rs])),'p95_seconds':float(np.percentile([r['seconds'] for r in rs],95))}
rng=np.random.default_rng(20261220);contrasts={}
for a,b in ('BA','CA','BC'):
    out={}
    for k in ('quality','correctness','memory_recall','grounding','empathy','preference','clarification'):
        d=np.array([by[(c['case_id'],a)][k]-by[(c['case_id'],b)][k] for c in cases if by[(c['case_id'],a)][k] is not None and by[(c['case_id'],b)][k] is not None])
        if len(d):
            boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
            out[k]={'n':len(d),'difference':float(d.mean()),'ci95':list(map(float,np.percentile(boot,[2.5,97.5]))),
                'wins':int(sum(d>1e-9)),'ties':int(sum(abs(d)<=1e-9)),'losses':int(sum(d< -1e-9))}
    contrasts[a+'-'+b]=out
calls=[json.loads(x) for x in (RAW/'provider_ledger.jsonl').read_text().splitlines()]
assert len({r['event_id'] for r in calls})==len(calls)
assert all(r.get('status')==200 and r.get('usage_available') for r in calls)
usage={a:{'runtime_requests':sum(r['arm']==a and r['scope']=='runtime' for r in calls),
    'runtime_tokens':sum((r.get('input_tokens') or 0)+(r.get('output_tokens') or 0)+(r.get('embedding_tokens') or 0) for r in calls if r['arm']==a and r['scope']=='runtime')} for a in 'ABC'}
coverage={cat:{'assigned':sum(c['category']==cat for c in cases),'restricted':sum(by[(c['case_id'],'A')]['restricted'] for c in cases if c['category']==cat)} for cat in dict.fromkeys(c['category'] for c in cases)}
result={'summary':summary,'contrasts':contrasts,'coverage':coverage,'usage':usage,'calls':len(calls),'source_manifest_sha256':hashlib.sha256((OUT/'candidate_source_manifest.json').read_bytes()).hexdigest()}
(OUT/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
