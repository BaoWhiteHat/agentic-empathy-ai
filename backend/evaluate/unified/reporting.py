"""Matched metric reports; absent cases remain explicitly missing."""
from .core import summary, paired, holm


def consolidated(benchmark_reports,safety_privacy,efficiency):
    if set(benchmark_reports)-{'B1','B2','B3'}:
        raise ValueError('Consolidated reporting has exactly three principal benchmarks')
    return {'principal_benchmarks':{key:benchmark_reports.get(key) for key in ('B1','B2','B3')},
            'supporting_analyses':{'safety_and_privacy':safety_privacy,'computational_efficiency':efficiency},
            'b3_subanalyses':['personalization','controlled_context_overload']}


def report(cases, configurations, scores, metric):
    ids={c['case_id'] for c in cases}
    values={config:{key:None for key in ids} for config in configurations}
    seen=set()
    for row in scores:
        key=(row['configuration'],row['case_id'])
        if key in seen:
            raise ValueError('Duplicate score row')
        seen.add(key)
        values[key[0]][key[1]]=row['result'].get(metric)
    aggregates={c:summary(list(v.values()),len(ids)) for c,v in values.items()}
    categories={}
    for category in sorted({c.get('category','uncategorized') for c in cases}):
        selected=[c['case_id'] for c in cases if c.get('category','uncategorized')==category]
        categories[category]={config:summary([v[k] for k in selected],len(selected)) for config,v in values.items()}
    comparisons=[]
    configs=list(configurations)
    for i,left in enumerate(configs):
        for right in configs[i+1:]:
            try:
                comparisons.append({'left':left,'right':right,**paired(values[left],values[right])})
            except ValueError:
                comparisons.append({'left':left,'right':right,'paired_n':0})
    tests=[c for c in comparisons if 'paired_sign_flip_p' in c or 'mcnemar_exact_p' in c]
    for c,p in zip(tests,holm([c.get('mcnemar_exact_p',c.get('paired_sign_flip_p')) for c in tests])):
        c['holm_p']=p
    return {'metric':metric,'configurations':aggregates,'categories':categories,'comparisons':comparisons,
            'interpretation':'Complete-pair estimates; missing cases are disclosed. Nonsignificance does not establish equivalence.'}
