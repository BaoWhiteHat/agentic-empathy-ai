"""Exploratory paired factorial contrasts and optimism-biased oracle headroom."""
import json
import random
from pathlib import Path
from statistics import mean
OUT=Path(__file__).resolve().parents[2]/'evaluate/benchmark/results/phase5_router_research'
MODES=['factorial_none','factorial_k','factorial_m','factorial_km']
def q(r): return r.get('quality',{}).get('metrics',{}).get('quality_mean_0_3')
def ci(v):
    if not v: return None
    rng=random.Random(154); b=sorted(mean(rng.choice(v) for _ in v) for _ in range(10000))
    return [b[249],b[9749]]
def main():
    path=OUT/'contribution.jsonl'; rows=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
    data={(r['case_id'],r['mode']):r for r in rows if r['status']=='ok' and q(r) is not None}
    ids=sorted({r['case_id'] for r in rows}); complete=[i for i in ids if all((i,m) in data for m in MODES)]
    clear=[i for i in complete if not data[(i,'factorial_none')].get('route',{}).get('safety_restricted')]
    def calc(i):
        n,k,m,km=[q(data[(i,x)]) for x in MODES]
        return {'k_at_m0':k-n,'k_at_m1':km-m,'m_at_k0':m-n,'m_at_k1':km-k,
                'interaction':km-k-m+n, 'k_average':((k-n)+(km-m))/2, 'm_average':((m-n)+(km-k))/2,
                'oracle_minus_km':max(n,k,m,km)-km}
    cases=[{'case_id':i,'category':data[(i,'factorial_none')]['category'],**calc(i),
            'scores':{m:q(data[(i,m)]) for m in MODES}} for i in clear]
    contrasts={}
    for key in ('k_at_m0','k_at_m1','m_at_k0','m_at_k1','interaction','k_average','m_average','oracle_minus_km'):
        vals=[r[key] for r in cases]; contrasts[key]={'n':len(vals),'mean':mean(vals) if vals else None,'bootstrap_95_ci':ci(vals)}
    means={mode:mean(q(data[(i,mode)]) for i in clear) if clear else None for mode in MODES}
    means_best=max((v for v in means.values() if v is not None),default=None)
    oracle=mean(max(q(data[(i,m)]) for m in MODES) for i in clear) if clear else None
    full_path=OUT/'hybrid_v2_validation.jsonl'
    full_rows=[json.loads(x) for x in full_path.read_text(encoding='utf8').splitlines()] if full_path.exists() else []
    full={r['case_id']:r for r in full_rows if r['mode']=='full_pipeline' and r['status']=='ok' and q(r) is not None}
    full_diffs=[max(q(data[(i,m)]) for m in MODES)-q(full[i]) for i in clear if i in full]
    repeat_path=OUT/'contribution_repeat.jsonl'
    repeat_rows=[json.loads(x) for x in repeat_path.read_text(encoding='utf8').splitlines()] if repeat_path.exists() else []
    repeats={(r['case_id'],r['mode']):r for r in repeat_rows if r['status']=='ok' and q(r) is not None}
    repeat_diffs=[q(r)-q(data[key]) for key,r in repeats.items() if key in data and not data[key].get('route',{}).get('safety_restricted')]
    from soulmate_runtime.experiments.phase5_analyze import metrics
    resource_means={}
    for mode in MODES:
        items=[metrics(data[(i,mode)]) for i in clear]
        resource_means[mode]={key:mean(x[key] for x in items if x[key] is not None)
            for key in (items[0] if items else {}) if any(x[key] is not None for x in items)}
    by_group={g:{mode:mean(q(data[(i,mode)]) for i in clear if data[(i,mode)]['category']==g)
        for mode in MODES} for g in sorted({data[(i,MODES[0])]['category'] for i in clear})}
    knowledge_injected={mode:sum(bool(data[(i,mode)].get('route',{}).get('rag_examples_injected')) for i in clear) for mode in MODES}
    distinct_oracle=mean(max(q(data[(i,'factorial_none')]),q(data[(i,'factorial_m')])) for i in clear) if clear else None
    distinct_best=max((means[m] for m in ('factorial_none','factorial_m') if means[m] is not None),default=None)
    degenerate=knowledge_injected['factorial_k']==0 and knowledge_injected['factorial_km']==0
    if degenerate:
        for key in ('k_at_m0','k_at_m1','interaction','k_average'):
            contrasts[key]['interpretation']='Not an identifiable Knowledge evidence effect: no Knowledge examples were injected.'
    result={'records':len(rows),'complete_cases':len(complete),'permitted_complete_cases':len(clear),
            'errors':[r for r in rows if r['status']!='ok'],'mean_quality_by_fixed_arm':means,
            'observed_oracle_mean':oracle,'oracle_minus_best_fixed':oracle-means_best if oracle is not None else None,
            'contrasts':contrasts,'knowledge_injection_counts':knowledge_injected,
            'knowledge_treatment_degenerate':degenerate,
            'two_treatment_observed_oracle_mean':distinct_oracle,
            'two_treatment_oracle_minus_best_fixed':distinct_oracle-distinct_best if distinct_oracle is not None else None,
            'per_case':cases,'resource_means_permitted':resource_means,'quality_by_group':by_group,
            'oracle_minus_full_pipeline':{'n':len(full_diffs),'mean':mean(full_diffs) if full_diffs else None,'bootstrap_95_ci':ci(full_diffs)},
            'repeat_variability':{'n_arm_pairs':len(repeat_diffs),'mean_absolute_score_difference':mean(abs(x) for x in repeat_diffs) if repeat_diffs else None, 'differences':repeat_diffs},
            'caveats':['Each case-arm has one stochastic generation and one same-family automated judgment; observed maximum is upward biased.',
                'Cases are previously exposed and not independent training/validation data.',
                'Consent-eligible personalization held off; its effect and interactions are unidentified.',
                'If Knowledge examples were never injected, apparent Knowledge and interaction contrasts primarily measure stochastic generation, perception, or judging, not an intervention on Dialogue evidence.',
                'Results are diagnostic effects under these source-selection implementations, not a trained router.']}
    (OUT/'contribution_analysis.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
