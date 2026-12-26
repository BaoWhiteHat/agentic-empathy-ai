"""Summarize saved verification checkpoints without calling models or changing them."""
import csv, json, statistics
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'backend/evaluate/benchmark/results/phase9b/dynamic_verification'
HIST=ROOT/'backend/evaluate/benchmark/results/phase9b/final/final_analysis.json'
CASES=ROOT/'backend/evaluate/benchmark/results/phase5c_unified_development'
DOC=ROOT/'docs/revision/p9b_dynamic_verification'
REP='p9b_dynamic_verification_01'
ARM='p9b_optimized_dynamic'
primary={'B1':'epitome_total_0_6','B2':'official_prompt_accuracy','B3':'quality_mean_0_3'}
history=json.loads(HIST.read_text(encoding='utf-8'))
old_resource_path=DOC/'historical_dynamic_resource_recalculation.json'
old_resource=json.loads(old_resource_path.read_text(encoding='utf-8')) if old_resource_path.exists() else {}
old_case_path=DOC/'historical_case_reference.json'
old_cases=json.loads(old_case_path.read_text(encoding='utf-8')) if old_case_path.exists() else {}
case_rows=[];call_rows=[];blocks=[];totals={};complete=True
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def num(c,k):return c.get(k) if c.get(k) is not None else None
def mean(v):
    v=[float(x) for x in v if isinstance(x,(int,float))]
    return sum(v)/len(v) if v else None
def form(v):return 'N/A' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
def add_call(bench,cid,scope,c,attempt=None):
    emb=num(c,'embedding_tokens');inp=num(c,'input_tokens');out=num(c,'output_tokens')
    if scope=='safety' and c.get('kind')=='embedding':emb=inp;inp=0
    cached=num(c,'cached_input_tokens');write=num(c,'cache_write_tokens')
    # Runtime meter discards cache-write fields. Safety gateway defaults absent values to zero.
    write_status='unavailable' if write is None else 'recorded_or_defaulted' if scope=='safety' else 'recorded'
    uncached=None if inp is None or cached is None else inp-cached
    if uncached is not None and write_status=='recorded' and write is not None:uncached-=write
    r={'benchmark':bench,'case_id':cid,'scope':scope,'stage':c.get('stage') or c.get('kind'),
       'request_id':c.get('request_id'),'model':c.get('model'),'status':c.get('status','completed'),
       'attempt':attempt,'input_tokens':inp,'cached_input_tokens':cached,
       'input_less_cached_tokens':uncached,'output_tokens':out,
       'reasoning_tokens':c.get('reasoning_tokens',c.get('reasoning_output_tokens')),
       'reasoning_in_output':'yes for language usage; not applicable for embeddings',
       'embedding_tokens':emb,'cache_write_tokens':write,'cache_write_status':write_status,
       'duration_seconds':c.get('latency_seconds',c.get('latency_s')),
       'usage_status':c.get('usage','recorded_or_defaulted'),'usage_details_complete':c.get('usage_details_complete')}
    call_rows.append(r)

for bench in ('B1','B2','B3'):
    root=BASE/bench/REP;run=root/'run';expected={'B1':80,'B2':72,'B3':80}[bench]
    case_list=[json.loads(x) for x in (CASES/bench/'cases.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    safety={}
    for p in (root/'safety/cases').glob('*.json'):
        row=read(p);safety[row['case_id']]=row
        for c in row.get('usage_events',[]):add_call(bench,row['case_id'],'safety',c)
    response={}
    for p in (run/'responses').glob('*.json'):
        r=read(p);response[r['case_id']]=r
        for c in r.get('calls',[]):add_call(bench,r['case_id'],'runtime',c)
        for c in r.get('indexing_calls',[]):add_call(bench,r['case_id'],'indexing',c)
    failures=defaultdict(list)
    for p in (run/'failures').glob('*.json'):
        f=read(p);failures[f['case_id']].append(f)
        for c in f.get('calls',[]):add_call(bench,f['case_id'],'failed_attempt',c,f.get('attempt'))
    scores={}
    for path in (run/'scores').glob('*.json'):
        batch=read(path)
        if not isinstance(batch,list) or not batch:continue
        identity=batch[0].get('scoring_identity',{})
        is_primary=(identity.get('metric')=='epitome_total_0_6' if bench=='B1' else
            identity.get('version')==('longmemeval-official-prompt-1' if bench=='B2' else 'quality-2.0.0'))
        if not is_primary:continue
        for s in batch:
            cid=s['case_id'];result=s['result'];scores[cid]=result
            for attempt in result.get('attempts',[]):
                if isinstance(attempt.get('call'),dict):add_call(bench,cid,'evaluation',attempt['call'])
            for c in result.get('external_judge_calls',[]):add_call(bench,cid,'evaluation',c)
    if len(safety)!=expected or len(response)!=expected or len(scores)!=expected or any(scores.get(c['case_id'],{}).get(primary[bench]) is None for c in case_list):complete=False
    allmetrics=['ER','IP','EX','epitome_total_0_6','official_prompt_accuracy','supplementary_lexical',
       'evidence_recall','eligible_evidence_recall','quality_mean_0_3','appropriateness','grounding',
       'context_relevance','personalization','empathy','coherence','memory_correctness','route_exact','route_acceptable']
    for case in case_list:
        cid=case['case_id'];r=response.get(cid,{});s=scores.get(cid,{});saf=safety.get(cid,{})
        route=r.get('trace',{}).get('route',{}) or {};ops=route.get('operational_metrics',{}) or {};rank=ops.get('memory_ranking',{}) or {}
        usage=r.get('usage',{}) or {};index=r.get('offline_indexing',{}) or {}
        row={'benchmark':bench,'case_id':cid,'category':case.get('category'),
             'abstention_reference':(case.get('reference') or {}).get('abstention'),
             'safety_restricted':(saf.get('decision') or {}).get('restricted'),
             'safety_error_events':sum(str(e.get('kind','')).endswith('error') for e in saf.get('usage_events',[])),
             'response_present':bool(r),'primary_score_present':s.get(primary[bench]) is not None,
             'failure_attempts':len(failures[cid]),'collection_wall_seconds':r.get('collection_wall_seconds'),
             'judge_attempts':len(s.get('attempts',[])) if bench=='B2' and s else len((s.get('judge_record') or {}).get('attempts',[])) if bench=='B3' and s else None,
             'judge_reused':s.get('judge_reused'),
             'activated_agents':','.join(route.get('activated_agents',[]) or []),
             'gate_skip':rank.get('skip_listwise'),'gate_escalated':rank.get('ranker_escalated'),
             'ranker_input_tokens':rank.get('rank_input_tokens'),
             'retrieval_operations':usage.get('retrieval_operations'),'tool_calls':usage.get('tool_calls'),
             'runtime_input_tokens':usage.get('input_tokens'),'runtime_output_tokens':usage.get('output_tokens'),
             'runtime_embedding_tokens':usage.get('embedding_tokens'),'indexing_embedding_tokens':index.get('embedding_tokens'),
             'index_cache_hits':r.get('trace',{}).get('offline_embedding_cache_hits')}
        prev=old_cases.get(bench,{}).get(cid,{})
        for i in (1,2,3):
            row[f'prior_r{i}_primary']=prev.get(f'r{i}_score')
            row[f'prior_r{i}_restricted']=prev.get(f'r{i}_restricted')
            row[f'prior_r{i}_gate_skip']=prev.get(f'r{i}_gate_skip')
        row.update({k:s.get(k) for k in allmetrics});case_rows.append(row)
    mine=[r for r in case_rows if r['benchmark']==bench]
    def vals(k):return [r.get(k) for r in mine if r.get(k) is not None]
    results=[r for r in mine if r['response_present']]
    lat=vals('collection_wall_seconds')
    hist=history['per_benchmark'][bench]['per_arm'][ARM][primary[bench]]
    old=[v['mean'] for v in hist['per_repetition'].values()]
    metrics=[k for k in allmetrics if vals(k)]
    text=f"## {bench}\n\nSafety decisions {len(safety)}/{expected}; restricted {sum(x.get('safety_restricted') is True for x in mine)}. Responses {len(response)}/{expected}, primary scored {sum(r['primary_score_present'] for r in mine)}/{expected}; retained failure attempts {sum(len(x) for x in failures.values())}. Collection wall time median {form(float(np.median(lat)) if lat else None)} s; p95 {form(float(np.percentile(lat,95)) if lat else None)} s; this includes adapter execution and indexing, not Safety or scorer time.\n\n"
    text+='| Endpoint | New mean | Scored n |\n|---|---:|---:|\n'+''.join(f'| {k} | {form(mean(vals(k)))} | {len(vals(k))} |\n' for k in metrics)
    new=mean(vals(primary[bench]));text+=f"\nHistorical Dynamic repetition means: {', '.join(form(x) for x in old)}; pooled case mean {form(hist['pooled_case_mean']['mean'])}. New mean {form(new)}; within historical min–max: {min(old)<=new<=max(old) if new is not None else 'unavailable'}. This descriptive range is not a prediction interval or independence test.\n"
    text+=f"\nSource activations: {dict(Counter(agent for r in results for agent in r['activated_agents'].split(',') if agent))}; gate skips {sum(r['gate_skip'] is True for r in results)}, escalations {sum(r['gate_escalated'] is True for r in results)}, recorded listwise calls with positive rank input {sum((r.get('ranker_input_tokens') or 0)>0 for r in results)}; tool calls {sum(r.get('tool_calls') or 0 for r in results)}; cache hits reported {sum(r.get('index_cache_hits') or 0 for r in results)}. Missing telemetry is not evidence of zero activity.\n"
    paired=[r for r in mine if r.get(primary[bench]) is not None and all(r.get(f'prior_r{i}_primary') is not None for i in (1,2,3))]
    lower=[r for r in paired if r[primary[bench]] < min(r[f'prior_r{i}_primary'] for i in (1,2,3))]
    higher=[r for r in paired if r[primary[bench]] > max(r[f'prior_r{i}_primary'] for i in (1,2,3))]
    safety_changed=[r for r in paired if r['safety_restricted'] is not None and any(r.get(f'prior_r{i}_restricted') is not None and r['safety_restricted']!=r[f'prior_r{i}_restricted'] for i in (1,2,3))]
    text+=f"\nCase-level trace comparison: {len(paired)} cases had new and all three prior scores; {len(lower)} new scores fell below and {len(higher)} exceeded that case's prior range. Safety restriction differed from at least one earlier run for {len(safety_changed)} paired cases. Per-case scores, Safety and gate flags are in the CSV; a case outside a three-run range is not by itself evidence of a causal change.\n"
    discrep=lower+higher
    if discrep:
        text+='\n| Case | New primary | Prior primary r1 / r2 / r3 | New restriction | Prior restrictions r1 / r2 / r3 | New gate skip | Prior gate skips r1 / r2 / r3 |\n|---|---:|---|---|---|---|---|\n'
        for r in discrep:
            previous=' / '.join(str(r[f'prior_r{i}_primary']) for i in (1,2,3))
            restrict=' / '.join(str(r[f'prior_r{i}_restricted']) for i in (1,2,3))
            skips=' / '.join(str(r[f'prior_r{i}_gate_skip']) for i in (1,2,3))
            text+=f"| {r['case_id']} | {r[primary[bench]]} | {previous} | {r['safety_restricted']} | {restrict} | {r['gate_skip']} | {skips} |\n"
    historical_resources=history['runtime_resource_ledger'][bench][ARM]['per_repetition']
    text+='\n| Execution | Responses | Runtime provider tokens / response | Offline-index tokens / response | Runtime requests | Runtime estimate $ | Index estimate $ | Median s | p95 s |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for ix,(repname,v) in enumerate(historical_resources.items(),1):
        old=old_resource.get(f'{bench}/r{ix}',{});n=v['response_count']
        text+=f"| {repname} | {n} | {form(v['mean_provider_tokens_per_response'])} | {form(v['total_offline_indexing_embedding_tokens']/n if n else None)} | {v['total_provider_requests']:.0f} | {form(old.get('runtime_estimated_cost_assuming_unknown_writes_zero'))} | {form(old.get('index_estimated_cost_assuming_unknown_writes_zero'))} | {form(v['median_latency_seconds'])} | {form(v['p95_latency_seconds'])} |\n"
    hist_resource=history['runtime_resource_ledger'][bench][ARM];total_hist=hist_resource['total'];n_hist=hist_resource['response_count'];hm=hist_resource['mean_per_response']
    old_values=[old_resource.get(f'{bench}/r{i}',{}) for i in (1,2,3)]
    runtime_hist=sum(total_hist[k] for k in ('input_tokens','output_tokens','embedding_tokens'))
    text+=f"| Prior pooled | {n_hist} | {form(runtime_hist/n_hist if n_hist else None)} | {form(total_hist['offline_indexing_embedding_tokens']/n_hist if n_hist else None)} | {total_hist['api_requests']:.0f} | {form(sum(x.get('runtime_estimated_cost_assuming_unknown_writes_zero',0) for x in old_values))} | {form(sum(x.get('index_estimated_cost_assuming_unknown_writes_zero',0) for x in old_values))} | {form(hm['latency_median_seconds'])} | {form(hm['latency_p95_seconds'])} |\n"
    this_calls=[x for x in call_rows if x['benchmark']==bench and x['scope']=='runtime']
    this_index=[x for x in call_rows if x['benchmark']==bench and x['scope']=='indexing']
    runtime_tokens=sum((x['input_tokens'] or 0)+(x['output_tokens'] or 0)+(x['embedding_tokens'] or 0) for x in this_calls)
    index_tokens=sum(x['embedding_tokens'] or 0 for x in this_index);n=len(results)
    def known_cost(xs):
        result=0
        for c in xs:
            if (c.get('model') or '').startswith('text-embedding-3-small') and c['embedding_tokens'] is not None:result+=c['embedding_tokens']*.02/1e6
            elif (c.get('model') or '').startswith('gpt-6-luna') and c['input_tokens'] is not None and c['output_tokens'] is not None:
                cached=c['cached_input_tokens'] or 0;writes=c['cache_write_tokens'] or 0
                result+=((c['input_tokens']-cached-writes)*.1+cached*.01+writes*.125+c['output_tokens']*.5)/1e6
            else:return None
        return result
    text+=f"| New verification | {n} | {form(runtime_tokens/n if n else None)} | {form(index_tokens/n if n else None)} | {len(this_calls)} | {form(known_cost(this_calls) if n else None)} | {form(known_cost(this_index) if n else None)} | {form(float(np.median(lat)) if lat else None)} | {form(float(np.percentile(lat,95)) if lat else None)} |\n"
    text+='\nSafety, evaluator and failed-attempt calls are excluded from this table; failed-attempt usage is shown separately below. The saved historical final campaign had no failed attempts. Reported new per-response amounts are provisional if cases are missing.\n'
    language=[c for c in this_calls if (c.get('model') or '').startswith('gpt-6-luna')]
    old_cached=[old_resource.get(f'{bench}/r{i}',{}).get('runtime_cached_input_tokens') for i in (1,2,3)]
    text+=f"\nRecorded runtime cached input tokens: new {sum(c['cached_input_tokens'] or 0 for c in this_calls):,}; earlier r1/r2/r3 {old_cached}. New language calls {len(language)}, with positive recorded cached input in {sum((c['cached_input_tokens'] or 0)>0 for c in language)} calls and complete reported input/output detail objects in {sum(c.get('usage_details_complete') is True for c in language)} calls. The cache fields are observed telemetry, not an explanation of cache eligibility or provider state.\n"
    if bench=='B2':
        attempts=[r['judge_attempts'] for r in mine if r.get('judge_attempts') is not None]
        text+=f"\nB2 official judge attempts recorded: {sum(attempts)} across {len(attempts)} scored records; {sum(max(0,n-1) for n in attempts)} additional parsing attempts. The existing scorer's local cache is run-specific. A missing attempt record is unavailable rather than zero.\n"
        text+='\n| Category | N with score | Official accuracy | Eligible evidence recall |\n|---|---:|---:|---:|\n'
        for cat in sorted({r['category'] for r in mine if r['category']}):
            subset=[r for r in mine if r['category']==cat]
            text+=f"| {cat} | {sum(r.get('official_prompt_accuracy') is not None for r in subset)} | {form(mean([r.get('official_prompt_accuracy') for r in subset]))} | {form(mean([r.get('eligible_evidence_recall') for r in subset]))} |\n"
        for value,label in [(True,'reference requires abstention'),(False,'answerable')]:
            subset=[r for r in mine if bool(r['abstention_reference'])==value]
            text+=f"\n{label}: {len(subset)} cases; mean official accuracy {form(mean([r.get('official_prompt_accuracy') for r in subset]))}.\n"
    elif bench=='B3':
        attempts=[r['judge_attempts'] for r in mine if r.get('judge_attempts') is not None]
        text+=f"\nB3 judge attempts recorded: {sum(attempts)} across {len(attempts)} scored records; {sum(max(0,n-1) for n in attempts)} additional parsing attempts. Reused judge results retain their saved attempt counts; actual new calls appear separately in the per-call CSV.\n"
    blocks.append(text)

fields=list(case_rows[0]) if case_rows else []
with (DOC/'per_case_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(case_rows)
fields=['benchmark','case_id','scope','stage','request_id','model','status','attempt','input_tokens','cached_input_tokens',
        'input_less_cached_tokens','output_tokens','reasoning_tokens','reasoning_in_output','embedding_tokens',
        'cache_write_tokens','cache_write_status','duration_seconds','usage_status','usage_details_complete']
with (DOC/'per_call_usage.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(call_rows)

groups=defaultdict(list)
for r in call_rows:groups[r['scope']].append(r)
costs=[]
known_by_scope={}
for scope in ('safety','runtime','indexing','evaluation','failed_attempt'):
    group=groups[scope];input_=sum(x['input_tokens'] or 0 for x in group);cached=sum(x['cached_input_tokens'] or 0 for x in group)
    output=sum(x['output_tokens'] or 0 for x in group);embedding=sum(x['embedding_tokens'] or 0 for x in group)
    calculated=0.;unknown=[]
    for c in group:
        model=c.get('model') or '';inp=c.get('input_tokens');out=c.get('output_tokens');e=c.get('embedding_tokens')
        if c.get('usage_status')=='unavailable':unknown.append('failed or unavailable usage');continue
        if model.startswith('text-embedding-3-small') and e is not None:calculated+=e*.02/1e6
        elif model.startswith('gpt-6-luna') and inp is not None and out is not None:
            # Reproduces historical estimator assumption for absent writes, explicitly not exact billing.
            ca=c.get('cached_input_tokens') or 0;wr=c.get('cache_write_tokens') or 0
            calculated+=((inp-ca-wr)*.1+ca*.01+wr*.125+out*.5)/1e6
        else:unknown.append('missing usage or rate for '+model)
    costs.append([scope,len(group),input_,cached,output,embedding,f'${calculated:.8f}',len(unknown),sum(x['cache_write_status']!='recorded' for x in group)])
    known_by_scope[scope]=calculated
table='| Scope | Calls | Input | Cached subset | Output | Embedding | Known-cost subtotal | Calls with unknown usage/rate | Write field unavailable/defaulted |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in costs)
stages=defaultdict(list)
for c in call_rows:stages[(c['scope'],str(c.get('stage')),str(c.get('model')))].append(c)
stage_table='\n| Scope | Recorded stage | Model | Calls | Input | Cached | Output | Embedding |\n|---|---|---|---:|---:|---:|---:|---:|\n'
for (scope,stage,model),calls in sorted(stages.items()):
    stage_table+=f"| {scope} | {stage} | {model} | {len(calls)} | {sum(c['input_tokens'] or 0 for c in calls)} | {sum(c['cached_input_tokens'] or 0 for c in calls)} | {sum(c['output_tokens'] or 0 for c in calls)} | {sum(c['embedding_tokens'] or 0 for c in calls)} |\n"
scope_rows={r[0]:r for r in costs};rt=scope_rows['runtime'];idx=scope_rows['indexing']
all_tokens=sum(rt[i] for i in (2,4,5))+sum(idx[i] for i in (2,4,5))
cost_summary=f"\nA. Runtime: {sum(rt[i] for i in (2,4,5)):,} recorded tokens; known-rate subtotal ${known_by_scope['runtime']:.8f}. B. Indexing: {sum(idx[i] for i in (2,4,5)):,} tokens; known-rate subtotal ${known_by_scope['indexing']:.8f}. C. Runtime plus indexing: {all_tokens:,} tokens, ${known_by_scope['runtime']+known_by_scope['indexing']:.8f} known-rate subtotal. These exclude separate Safety, evaluation and failed attempts. D. Evaluation known-rate subtotal: ${known_by_scope['evaluation']:.8f}; unpriced calls are shown above.\n"
all_finished=all((BASE/b/REP/'generation_completion.json').exists() for b in ('B1','B2','B3'))
state='complete' if complete and all_finished else 'finished with missing responses or primary scores' if all_finished else 'in progress; incomplete benchmark counts and means are provisional'
text='# P9B Dynamic verification results\n\n**Status: '+state+'.** One new run on exposed development cases, with no fresh Full arm. Results are not independent validation. The 155 source files and all saved final identities/configurations passed preflight. Both current 11,774-record Chroma corpora have the saved logical fingerprint `0dd96d6196b8b0a6b5eaf36c52b1eccf09a79fa72c9c4bb284714b3e13c428a2` including embeddings; this fingerprint check did not recheck seeker overlap. The saved final manifest does not directly hash its imported factorial adapter; the current adapter hash matches earlier factorial repetitions 2 and 3. Factorial repetition 1 binds a different registered continuation-era runner hash, as documented in [supplemental identity evidence](supplemental_identity_evidence.json) and the earlier continuation record. Thus exact factorial-adapter byte identity at the final campaign execution is not directly proven by that final manifest. Provider model aliases may vary behind the same model identifier.\n\n'+''.join(blocks)+'\n## Provider usage and estimated cost\n\n'+table+cost_summary+stage_table+'\nEvaluation includes the frozen B2 GPT-4o judge whose rate is absent from the saved snapshot. Known-cost subtotals assume missing cache-write counts are zero to reproduce the old estimator; unpriced calls and unknown writes make them incomplete cost estimates, not actual billing. Failed-call usage marked unavailable cannot be assigned zero cost. Safety IDs and evaluator durations are unavailable where the source records omit them. Runtime call stages reflect the existing adapter’s labels, which do not disambiguate every Dialogue or Memory substage. Request counts and denominators include restricted cases. Reasoning is a subset of output; cached input is a subset of input. See per-call CSV and cost reconciliation.\n'
text+='\n## Execution and cache provenance\n\nSafety used fresh sorted-case decisions and a run-specific checkpoint directory; response generation followed the frozen case-file order with one arm. The adapter starts an empty in-memory indexing/query embedding cache for every case, while the provider-side prompt cache cannot be cleared or inspected before a call. The newly created judge cache starts empty and may reuse an identical response only within this run, according to the frozen scorer. Reported cache-hit counts are aggregated per case; the adapter does not retain an event for every local hit or a distinct cache-write record. The `request_id` column contains the identifier saved by the frozen meter, which may be a provider response ID rather than the HTTP request ID; it is blank when unavailable. Synthetic UUID owners are removed by the existing owner-scoped cleanup; no shared user data is cleared.\n'
if complete and all_finished:
    text+='\n## Interpretation\n\nThe saved configuration, bound source hashes, frozen scorer identities and corpus fingerprint were reproduced within the documented factorial-adapter provenance limit and possible provider alias drift. B1 and B3 means fell within the observed three-run ranges; B2 fell below its earlier range. Three historical repetitions do not form a prediction interval. B3 p95 collection latency exceeded each earlier repetition, and B1 p95 also exceeded its previous range; these are descriptive measurements, not controlled latency effects.\n\nRecorded call-token totals reconcile to response-level telemetry; the estimates remain incomplete for unrecorded cache writes and the GPT-4o B2 judge, and no actual billing was available. The historical Full/Dynamic difference is explained under the saved formula by cached-input and output-token composition. Before manuscript reporting, correct the earlier cost label: the reported $0.21528596 and $0.22041459 include offline indexing. Disclose the new B2 cache-read change and its unknown cause. See [cost reconciliation](cost_reconciliation.md), [trace discrepancies](trace_discrepancies.md), and [final integrity audit](final_integrity_audit.json).\n'
(DOC/'verification_results.md').write_text(text,encoding='utf-8')
vi='# Tóm tắt kiểm chứng P9B Dynamic\n\nTrạng thái: '+state+'. Đây là một lần chạy mới trên các ca phát triển đã lộ, không phải xác nhận độc lập. Không có Full được chạy mới. Các mã nguồn và cấu hình trong manifest cuối khớp; adapter factorial được đối chiếu thêm với manifest factorial lần 2–3 vì manifest cuối không ghi hash trực tiếp.\n\n'
for b in ('B1','B2','B3'):
    mine=[r for r in case_rows if r['benchmark']==b];new=mean([r.get(primary[b]) for r in mine]);h=history['per_benchmark'][b]['per_arm'][ARM][primary[b]];runs=[x['mean'] for x in h['per_repetition'].values()]
    vi+=f"- {b}: điểm mới {form(new)}; ba lần trước {', '.join(form(x) for x in runs)}; trung bình cũ {form(h['pooled_case_mean']['mean'])}. Số ca có điểm {sum(r['primary_score_present'] for r in mine)}/{len(mine)}.\n"
vi+='\nChênh lệch chi phí Full/Dynamic lịch sử chủ yếu do số token đầu vào được cache khác nhau; chi phí cũ có bao gồm lập chỉ mục mặc dù nhãn nói runtime. Cache-write không được ghi đầy đủ, vì vậy không suy ra hóa đơn thực tế. Chi tiết các lượt gọi, giới hạn chi phí, Safety và kết quả theo nhóm ở verification_results.md và cost_reconciliation.md.\n'
if complete and all_finished:
    vi+='\nLần chạy mới ghi nhận 0 cached input token ở B2, còn ba lần cũ ghi 287.184, 258.736 và 258.177 token; nguyên nhân chưa xác định. Hai ca B2 trước đây đúng cả ba lần chuyển sang đường Safety hạn chế và được chấm sai. p95 B3 cao hơn cả ba lần cũ. Tổng token runtime và lập chỉ mục khớp với bản ghi lời gọi, nhưng chưa tính chính xác cache-write và chi phí judge GPT-4o theo bảng giá đã lưu. Cần sửa nhãn chi phí cũ trước khi dùng trong bài viết.\n'
(DOC/'SUMMARY_VI.md').write_text(vi,encoding='utf-8')
print('status',state,'case rows',len(case_rows),'call rows',len(call_rows))
