"""Paired base-case analysis; no generator, route, fixture or judge changes."""
import csv
import hashlib
import importlib.util
import json
import math
import statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
OUT=ROOT/'docs/revision/router_execution_pilot';RAW=OUT/'raw'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})

spec=importlib.util.spec_from_file_location('accounting',ROOT/'docs/revision/p9b_phase_a_readiness/accounting.py')
ledger=importlib.util.module_from_spec(spec);spec.loader.exec_module(ledger)
calls=[ledger.priced(json.loads(line)) for line in (RAW/'provider_ledger.jsonl').read_text(encoding='utf8').splitlines()]
preflight_calls=[ledger.priced(json.loads(line)) for line in (RAW/'preflight_provider_ledger.jsonl').read_text(encoding='utf8').splitlines()]
assert len({r['event_id'] for r in calls})==len(calls)
assert all(r.get('usage_available') and isinstance(r['status'],int) and r['status']<400 for r in calls)
for r in calls:
    assert (r.get('cached_input_tokens') or 0)<=(r.get('input_tokens') or 0)
    assert (r.get('reasoning_tokens') or 0)<=(r.get('output_tokens') or 0)
    if r.get('model')=='gpt-6-luna':
        assert r['request_options']['model']=='gpt-6-luna'
        assert r['request_options']['reasoning']=={'effort':'medium'}
        assert r['request_options']['max_output_tokens'] in (3000,4000)
write_csv(OUT/'per_call_usage.csv',calls+preflight_calls)
by_call=defaultdict(list)
for r in calls:by_call[(r['case_id'],r['arm'],r['scope'])].append(r)
def amount(rs,key):return sum(r.get(key) or 0 for r in rs)
def mean(vals):
    vals=[v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None
def percentile(vals,p):return float(np.percentile(vals,p)) if vals else None

cases=read(HERE/'cases.json');elig=read(OUT/'evidence_eligibility.json')
rows=[];raws={}
for c in cases:
    cid=c['case_id']
    for a in 'ABC':
        g=read(RAW/f'{cid}_{a}.json');s=read(RAW/f'{cid}_{a}_score.json');raws[(cid,a)]=g
        rt=g['route'];events=rt['runtime_trace'];op=rt.get('operational_metrics',{})
        workers=Counter(e.get('agent') for e in events if e.get('event')=='agent' and e.get('agent') in ('knowledge','memory','ocean'))
        initial=next((e for e in events if e.get('event') in ('primary_plan','preactivation')), {})
        supplement=next((e for e in events if e.get('event')=='supplement_plan'),{})
        gold=set(c['evaluation_only']['relevant_ids'])-set(elig['exclude_irrelevant_fact_ids'].get(cid,[]))
        # The legacy operational selected_record_ids field is not emitted by this graph.
        # Recover actual injected full turns from the retained evidence rendering, never from responses.
        injected=g.get('safety',{}).get('evaluation_context',{}).get('intermediate_evidence',{}).get('memory',{}).get('selected_evidence','')
        recovered=[item['id'] for item in c['input']['history_rows'] if (' User: '+item['text']+'\nAssistant: ') in injected]
        if gold and not g['shared_safety_restricted']:
            assert rt.get('use_memory'), 'Cannot equate selected/injected recall on a suppressed eligible route'
        recall=len(gold & set(recovered))/len(gold) if gold and not g['shared_safety_restricted'] else None
        runtime=by_call[(cid,a,'runtime')];indexing=by_call[(cid,a,'indexing')];safety=by_call[(cid,'shared','safety')]
        ranks=sum(r.get('operation')=='memory_rank' for r in runtime)
        expected_k=bool(supplement.get('knowledge_planned')) if a=='C' else bool(initial.get('knowledge'))
        if not g['shared_safety_restricted']:
            assert int(expected_k)==workers['knowledge']
            assert int(bool(initial.get('memory')))==workers['memory']
            assert int(bool(initial.get('profile')))==workers['ocean']
        else:assert sum(workers.values())==0 and not initial and not supplement
        r={'case_id':cid,'category':c['category'],'arm':a,'execution_position':g['execution_position'],
            'safety_restricted':g['shared_safety_restricted'],'quality_0_3':s.get('quality'),
            **{k+'_0_3':v for k,v in s.get('scores',{}).items()},
            'unsupported_assumption':s.get('unsupported_assumption'),
            'eligible_evidence_count':len(gold),'selected_evidence_recall':recall,
            'selected_fixture_ids':recovered,'selection_recovery':'exact complete user-turn match in saved injected Memory; eligible routes assert Memory active',
            'initial_memory_planned':initial.get('memory'),'initial_knowledge_planned':initial.get('knowledge'),
            'initial_profile_planned':initial.get('profile'),'supplement_decision':supplement.get('knowledge'),
            'supplement_knowledge_planned':supplement.get('knowledge_planned'),
            'memory_worker_executed':workers['memory'],'knowledge_worker_executed':workers['knowledge'],
            'profile_worker_executed':workers['ocean'],'sources_executed':sum(workers.values()),
            'ranker_calls':ranks,'ranker_escalated':op.get('memory_ranking',{}).get('ranker_escalated',False),
            'ranker_status':op.get('memory_ranking',{}).get('status'),
            'memory_tool_calls':sum(e.get('tool_calls',0) for e in events if e.get('agent')=='dialogue'),
            'use_memory':rt.get('use_memory'),'use_profile':rt.get('use_ocean'),'use_knowledge':rt.get('use_rag'),
            'knowledge_relevance':op.get('rag_top_relevance'),
            'supplement_steps':workers['knowledge'] if a=='C' else 0,
            'supplement_reason':supplement.get('reason'),
            'router_overhead_seconds':(amount([e for e in events if e.get('event') in ('primary_plan','supplement_plan')],'latency_ms')/1000 if a=='C' else 0),
            'runtime_seconds':g['runtime_seconds'],'cold_end_to_end_seconds':g['cold_end_to_end_seconds'],
            'indexing_seconds':g['indexing_seconds'],'runtime_provider_requests':len(runtime),
            'runtime_input_tokens':amount(runtime,'input_tokens'),'runtime_cached_input_tokens':amount(runtime,'cached_input_tokens'),
            'runtime_output_tokens':amount(runtime,'output_tokens'),'runtime_reasoning_tokens':amount(runtime,'reasoning_tokens'),
            'runtime_embedding_tokens':amount(runtime,'embedding_tokens'),
            'runtime_total_tokens':amount(runtime,'input_tokens')+amount(runtime,'output_tokens')+amount(runtime,'embedding_tokens'),
            'runtime_cost_usd':amount(runtime,'estimated_cost_usd'),'indexing_cost_usd':amount(indexing,'estimated_cost_usd'),
            'shared_safety_cost_usd_do_not_sum_across_arms':amount(safety,'estimated_cost_usd'),
            'evaluation_cost_usd':amount(by_call[(cid,a,'evaluation')],'estimated_cost_usd'),
            'errors':rt.get('errors_and_fallbacks',[]),'judge_rationale':s.get('rationale'),
            'response_path':str((RAW/f'{cid}_{a}.json').relative_to(ROOT))}
        rows.append(r)
write_csv(OUT/'per_case_results.csv',rows)

summaries={}
for a in 'ABC':
    rs=[r for r in rows if r['arm']==a]
    sm={'assigned':len(rs),'safety_restricted':sum(r['safety_restricted'] for r in rs)}
    for k in ('quality_0_3','task_correctness_0_3','relevant_fact_use_0_3','clarification_0_3','grounding_0_3','empathy_0_3','personalization_0_3','selected_evidence_recall'):
        sm[k]=mean([r.get(k) for r in rs]);sm[k+'_n']=sum(r.get(k) is not None for r in rs)
    for k in ('sources_executed','memory_worker_executed','knowledge_worker_executed','profile_worker_executed','ranker_calls','memory_tool_calls',
              'runtime_provider_requests','runtime_input_tokens','runtime_cached_input_tokens','runtime_output_tokens','runtime_reasoning_tokens',
              'runtime_embedding_tokens','runtime_total_tokens','runtime_cost_usd','indexing_cost_usd','evaluation_cost_usd'):
        sm[k]=sum(r[k] for r in rs)
    sm['unsupported_assumptions']=sum(r['unsupported_assumption'] is True for r in rs)
    sm['use_memory']=sum(bool(r['use_memory']) for r in rs)
    sm['use_profile']=sum(bool(r['use_profile']) for r in rs)
    sm['use_knowledge']=sum(bool(r['use_knowledge']) for r in rs)
    sm['ranker_fallbacks']=dict(Counter(r['ranker_status'] for r in rs))
    sm['errors']=sum(len(r['errors']) for r in rs)
    for key in ('runtime_seconds','cold_end_to_end_seconds','router_overhead_seconds'):
        sm[key]={'median':statistics.median(r[key] for r in rs),'p95':percentile([r[key] for r in rs],95),'mean':mean([r[key] for r in rs])}
    summaries[a]=sm

contrasts={}
rowmap={(r['case_id'],r['arm']):r for r in rows}
rng=np.random.default_rng(20261220)
for a in ('B','C'):
    cc={}
    for k in ('quality_0_3','task_correctness_0_3','selected_evidence_recall','relevant_fact_use_0_3','clarification_0_3','runtime_cost_usd','runtime_total_tokens','runtime_seconds','sources_executed','ranker_calls'):
        pairs=[(rowmap[(c['case_id'],a)].get(k),rowmap[(c['case_id'],'A')].get(k)) for c in cases]
        dif=np.array([x-y for x,y in pairs if x is not None and y is not None],dtype=float)
        boot=dif[rng.integers(0,len(dif),size=(10000,len(dif)))].mean(axis=1)
        cc[k]={'n_base_cases':len(dif),'mean_paired_difference':float(dif.mean()),'bootstrap_95':list(map(float,np.percentile(boot,[2.5,97.5]))),
            'positive':int(sum(dif>1e-9)),'tie':int(sum(abs(dif)<=1e-9)),'negative':int(sum(dif< -1e-9))}
    contrasts[a+'-A']=cc

category={}
for cat in dict.fromkeys(c['category'] for c in cases):
    category[cat]={a:{'quality':mean([r['quality_0_3'] for r in rows if r['arm']==a and r['category']==cat]),
        'correctness':mean([r.get('task_correctness_0_3') for r in rows if r['arm']==a and r['category']==cat]),
        'recall':mean([r.get('selected_evidence_recall') for r in rows if r['arm']==a and r['category']==cat]),
        'knowledge_workers':sum(r['knowledge_worker_executed'] for r in rows if r['arm']==a and r['category']==cat)} for a in 'ABC'}
scope_totals={}
for scope in dict.fromkeys(r['scope'] for r in calls):
    rs=[r for r in calls if r['scope']==scope]
    scope_totals[scope]={'requests':len(rs),'cost_usd':amount(rs,'estimated_cost_usd'),
        'input_tokens':amount(rs,'input_tokens'),'cached_input_tokens':amount(rs,'cached_input_tokens'),
        'output_tokens':amount(rs,'output_tokens'),'reasoning_tokens':amount(rs,'reasoning_tokens'),'embedding_tokens':amount(rs,'embedding_tokens')}
ops={a:{k:{'requests':len(v),'cost_usd':amount(v,'estimated_cost_usd'),
    'tokens':amount(v,'input_tokens')+amount(v,'output_tokens')+amount(v,'embedding_tokens')} for k,v in
    ((op,[r for r in calls if r['arm']==a and r['scope']=='runtime' and r['operation']==op])
     for op in ('embedding','memory_rank','supplement_decision','dialogue'))} for a in 'ABC'}

screen={
 'quality':contrasts['C-A']['quality_0_3']['mean_paired_difference']>=-.1,
 'correctness':contrasts['C-A']['task_correctness_0_3']['mean_paired_difference']>=-.1,
 'recall':contrasts['C-A']['selected_evidence_recall']['mean_paired_difference']>=-.05,
 'cost':summaries['C']['runtime_cost_usd']<=.9*summaries['A']['runtime_cost_usd'],
 'median_latency':summaries['C']['runtime_seconds']['median']<=1.1*summaries['A']['runtime_seconds']['median'],
 'safety_ownership_consent':'see separate local/live preflights; no source execution on restricted fixtures'}
report={'arms':summaries,'contrasts':contrasts,'category':category,'scope_totals':scope_totals,'runtime_operations':ops,
    'descriptive_screen':screen,'all_numeric_screen_criteria_pass':all(v for v in screen.values() if isinstance(v,bool)),
    'uncertainty':'Paired base-case bootstrap, 10000 resamples, seed 20261220; exploratory intervals, not superiority or noninferiority tests',
    'ledger_complete':True,'requests':len(calls),'preflight_requests':len(preflight_calls),
    'preflight_cost_usd':amount(preflight_calls,'estimated_cost_usd'),
    'unpriced_environment_smoke_requests':1,'price_snapshot':ledger.PRICE,
    'source_manifest_verified':all(sha==hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path,sha in read(OUT/'candidate_source_manifest.json')['sources'].items())}
save(OUT/'analysis.json',report)
save(OUT/'analysis_source_manifest.json',{'analyzer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'per_case_csv_sha256':hashlib.sha256((OUT/'per_case_results.csv').read_bytes()).hexdigest(),
    'per_call_csv_sha256':hashlib.sha256((OUT/'per_call_usage.csv').read_bytes()).hexdigest(),
    'evidence_eligibility_sha256':hashlib.sha256((OUT/'evidence_eligibility.json').read_bytes()).hexdigest()})
print(json.dumps({'arms':summaries,'contrasts':contrasts,'screen':screen,'scopes':scope_totals},indent=2))
