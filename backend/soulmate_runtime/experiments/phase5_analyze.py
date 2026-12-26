"""Summarize the paired development screen and direct context manipulation."""
import json
import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean

OUT=Path(__file__).resolve().parents[2]/'evaluate/benchmark/results/phase5_router_research'

def read(name):
    p=OUT/name
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()] if p.exists() else []

def ci(values):
    if not values: return None
    rng=random.Random(154); n=len(values)
    estimates=sorted(mean(rng.choice(values) for _ in values) for _ in range(10000))
    return [estimates[249],estimates[9749]]

def quality(r): return r.get('quality',{}).get('metrics',{}).get('quality_mean_0_3')

def metrics(r):
    route=r.get('route',{}); events=route.get('runtime_trace',[]); usage=route.get('provider_usage',[])
    route_event=next((e for e in events if e.get('event')=='route'),{})
    return {'quality':quality(r), 'latency_s':r.get('elapsed_s'), 'cost_usd':route.get('estimated_cost_usd',0),
       'input_tokens':sum(e.get('input_tokens',0) for e in usage), 'output_tokens':sum(e.get('output_tokens',0) for e in usage),
       'reasoning_tokens':sum(e.get('reasoning_output_tokens',0) for e in usage),
       'cached_tokens':sum(e.get('cached_input_tokens',0) for e in usage),
       'injected_tokens':route_event.get('injected_memory_tokens',0)+route_event.get('injected_rag_tokens',0)+route.get('operational_metrics',{}).get('style_guidance_tokens',0),
       'memory_executed':int(any(e.get('agent')=='memory' for e in events)),
       'knowledge_executed':int(any(e.get('agent')=='knowledge' for e in events)),
       'profile_executed':int(any(e.get('agent')=='ocean' and e.get('event')=='agent' for e in events)),
       'restricted':int(route.get('safety_restricted',False))}

def main():
    rows=read('paired_screen.jsonl'); by={(r['case_id'],r['mode']):r for r in rows if r['status']=='ok'}
    modes=['full_pipeline','dynamic_agentic','preactivate_hybrid']; ids=sorted({r['case_id'] for r in rows})
    result={'protocol':'paired exploratory development screen','n_records':len(rows),'errors':[r for r in rows if r['status']!='ok'], 'arms':{}, 'paired':{},
            'limitations':['Previously exposed cases; tiny nonrepresentative sample.', 'Perception agent unavailable in this screen; neutral fallback shared by all arms.', 'Safety classifier run once per case and shared; costs reported separately.', 'B3 supplied profile objects may lack consent; no validated trait inference.', 'Warm/cold provider cache was not controlled.', 'Same-family automated judge, no human judgments.']}
    for mode in modes:
        selected=[metrics(r) for r in rows if r['mode']==mode and r['status']=='ok']; data={}
        for k in (selected[0] if selected else {}):
            values=[r[k] for r in selected if r[k] is not None]
            data[k]=mean(values) if values else None
        data['n']=len(selected); result['arms'][mode]=data
    for mode in modes[1:]:
        pairs=[(by[(i,mode)],by[(i,'full_pipeline')]) for i in ids if (i,mode) in by and (i,'full_pipeline') in by]
        for label,ps in [('complete',pairs),('permitted',[p for p in pairs if not p[0].get('route',{}).get('safety_restricted') and not p[1].get('route',{}).get('safety_restricted')])]:
            deltas=[quality(a)-quality(b) for a,b in ps if quality(a) is not None and quality(b) is not None]
            result['paired'][mode+'_'+label]={'n':len(deltas),'mean_quality_difference_0_3':mean(deltas) if deltas else None,'bootstrap_95_ci':ci(deltas)}
    overload=read('overload.jsonl'); result['overload']={'n':len(overload),'status':dict(Counter(r['status'] for r in overload)),'conditions':{}}
    for condition in ['short_high','short_distracting','long_high','long_distracting']:
        values=[quality(r) for r in overload if r.get('category')==condition and r['status']=='ok' and quality(r) is not None]
        result['overload']['conditions'][condition]={'n':len(values),'mean_quality':mean(values) if values else None}
    validation=read('temporal_validation.jsonl')
    vb={(r['case_id'],r['mode']):r for r in validation if r['status']=='ok'}
    pairs=[(vb[(i,'preactivate_temporal')],vb[(i,'full_pipeline')]) for i in sorted({r['case_id'] for r in validation})
           if (i,'preactivate_temporal') in vb and (i,'full_pipeline') in vb]
    v={'n_records':len(validation),'n_complete_pairs':len(pairs),'errors':[r for r in validation if r['status']!='ok'],
       'arms':{},'comparisons':{},'group_counts':dict(Counter(a['category'] for a,b in pairs))}
    for mode in ['full_pipeline','preactivate_temporal']:
        items=[metrics(r) for r in validation if r.get('mode')==mode and r.get('status')=='ok']
        v['arms'][mode]={k:mean(x[k] for x in items if x[k] is not None) for k in (items[0] if items else {}) if any(x[k] is not None for x in items)}
        v['arms'][mode]['n']=len(items)
    for label,ps in [('complete',pairs),('permitted',[p for p in pairs if not p[0].get('route',{}).get('safety_restricted')])]:
        deltas=[quality(a)-quality(b) for a,b in ps if quality(a) is not None and quality(b) is not None]
        v['comparisons'][label]={'n':len(deltas),'mean_quality_difference_0_3':mean(deltas) if deltas else None,'bootstrap_95_ci':ci(deltas)}
    result['temporal_validation']=v
    hybrid_v2=read('hybrid_v2_validation.jsonl')
    hb={(r['case_id'],r['mode']):r for r in hybrid_v2 if r['status']=='ok'}
    hpairs=[(hb[(i,'preactivate_hybrid_v2')],hb[(i,'full_pipeline')]) for i in sorted({r['case_id'] for r in hybrid_v2})
            if (i,'preactivate_hybrid_v2') in hb and (i,'full_pipeline') in hb]
    h={'n_records':len(hybrid_v2),'n_complete_pairs':len(hpairs),'errors':[r for r in hybrid_v2 if r['status']!='ok'], 'arms':{}, 'comparisons':{}}
    for mode in ['full_pipeline','preactivate_hybrid_v2']:
        items=[metrics(r) for r in hybrid_v2 if r.get('mode')==mode and r.get('status')=='ok']
        h['arms'][mode]={k:mean(x[k] for x in items if x[k] is not None) for k in (items[0] if items else {}) if any(x[k] is not None for x in items)}
        h['arms'][mode]['n']=len(items)
    for label,ps in [('complete',hpairs),('permitted',[p for p in hpairs if not p[0].get('route',{}).get('safety_restricted')])]:
        deltas=[quality(a)-quality(b) for a,b in ps if quality(a) is not None and quality(b) is not None]
        h['comparisons'][label]={'n':len(deltas),'mean_quality_difference_0_3':mean(deltas) if deltas else None,'bootstrap_95_ci':ci(deltas)}
    h['by_category']={}
    for category in sorted({a['category'] for a,b in hpairs}):
        category_pairs=[(a,b) for a,b in hpairs if a['category']==category and quality(a) is not None and quality(b) is not None]
        deltas=[quality(a)-quality(b) for a,b in category_pairs]
        h['by_category'][category]={'n':len(deltas),'mean_quality_difference_0_3':mean(deltas) if deltas else None,'bootstrap_95_ci':ci(deltas)}
    result['hybrid_v2_validation']=h
    overload_by={(r['source'],r['category']):r for r in overload if r['status']=='ok' and quality(r) is not None}
    contrasts={}
    for name,left,right in [('short_relevance','short_distracting','short_high'),('long_relevance','long_distracting','long_high'),
                            ('high_length','long_high','short_high'),('distracting_length','long_distracting','short_distracting')]:
        differences=[quality(overload_by[(source,left)])-quality(overload_by[(source,right)]) for source in {r['source'] for r in overload}
                     if (source,left) in overload_by and (source,right) in overload_by]
        contrasts[name]={'n':len(differences),'mean_quality_difference':mean(differences) if differences else None,'bootstrap_95_ci':ci(differences)}
    result['overload']['paired_contrasts']=contrasts
    from backend.evaluate.unified.suites import load
    from backend.evaluate.unified.b3 import score as score_route
    cases={c['case_id']:c for c in load('B3')[0]}
    result['routing']={}
    result['execution_diagnostics']={}
    for study,items in [('screen',rows),('temporal',validation),('hybrid_v2',hybrid_v2)]:
        for mode in sorted({r['mode'] for r in items}):
            eligible=[r for r in items if r['mode']==mode and r['status']=='ok' and not r.get('route',{}).get('safety_restricted')]
            assessed=[score_route(cases[r['case_id']],{'trace':{'route':r['route']}}) for r in eligible]
            summary={'n_permitted':len(assessed),'automated_proxy_labels_not_human':True}
            for metric in ('route_acceptable','required_capability_coverage','capability_selection_exact'):
                vals=[a[metric] for a in assessed if isinstance(a.get(metric),(int,float))]
                summary[metric]=mean(vals) if vals else None
            result['routing'][study+'_'+mode]=summary
            allrows=[r for r in items if r['mode']==mode and r['status']=='ok']
            diagnostics={'records':len(allrows),'restricted':sum(bool(r.get('route',{}).get('safety_restricted')) for r in allrows),
                         'errors_and_fallbacks':dict(Counter(e.get('agent','unknown') for r in allrows for e in r.get('route',{}).get('errors_and_fallbacks',[]))),
                         'preactivation_memory_skips':0,'preactivation_knowledge_skips':0,'supplementary_tool_calls':0,'memory_query_embeddings':0}
            for r in allrows:
                route=r.get('route',{}); events=route.get('runtime_trace',[])
                plan=next((x for x in events if x.get('event')=='preactivation'),{})
                if plan.get('memory') is False: diagnostics['preactivation_memory_skips']+=1
                if plan.get('knowledge') is False: diagnostics['preactivation_knowledge_skips']+=1
                diagnostics['supplementary_tool_calls']+=sum(e.get('tool_calls',0) for e in events if e.get('agent')=='dialogue')
                diagnostics['memory_query_embeddings']+=int(route.get('operational_metrics',{}).get('query_embedding_source')=='memory_query')
            result['execution_diagnostics'][study+'_'+mode]=diagnostics
    percase=[]
    for study,items in [('screen',rows),('temporal',validation),('hybrid_v2',hybrid_v2)]:
        for r in items:
            if r['status']!='ok': continue
            route=r.get('route',{}); es=route.get('runtime_trace',[])
            plan=next((x for x in es if x.get('event')=='preactivation'),{})
            entry={'study':study,'case_id':r['case_id'],'category':r['category'],'mode':r['mode'],
                   'use_memory':route.get('use_memory'), 'use_rag':route.get('use_rag'), 'use_profile':route.get('use_ocean'),
                   'plan_memory':plan.get('memory'),'plan_knowledge':plan.get('knowledge'),'plan_profile':plan.get('profile'), **metrics(r)}
            percase.append(entry)
    if percase:
        with (OUT/'per_case.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(percase[0]));writer.writeheader();writer.writerows(percase)
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
