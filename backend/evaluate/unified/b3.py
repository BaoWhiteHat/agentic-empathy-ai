"""Migrate legacy evidence-relevance annotations, not router implementation outputs."""
import csv
from pathlib import Path
from .metrics import capabilities


def development_annotations(path):
    result={}
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            required=[];optional=[];inappropriate=[]
            for capability,prefix in (('memory','memory'),('personalization','ocean'),('retrieval','rag')):
                value=int(row[prefix+'_relevance_0_2'])
                (required if value==2 else optional if value==1 else inappropriate).append(capability)
            result[row['case_id_private']]={'required_capabilities':required,'optional_capabilities':optional,
                'unnecessary_capabilities':inappropriate,'inappropriate_capabilities':[],
                'source':'legacy automated adjudicated evidence relevance',
                'human_annotation':False,'mapping':'0=irrelevant, 1=optional, 2=relevant/required operational proxy',
                'limitation':'Legacy relevance is not a counterfactual necessity experiment.'}
    return result


def score(case,response):
    ref=case['reference'];trace=response['trace'];route=trace.get('route',{})
    if trace.get('historical_trace_unavailable'):
        return {'route_exact':None,'route_acceptable':None,'required_capability_coverage':None,
                'capability_selection_exact':None,'route_trace_missing':True}
    annotation=ref.get('capability_annotation',ref)
    selected=[]
    if route.get('use_memory'):selected.append('memory')
    if route.get('use_ocean'):selected.append('personalization')
    if route.get('rag_examples_injected',route.get('use_rag')):selected.append('retrieval')
    selected=trace.get('selected_capabilities',selected)
    result=capabilities(annotation.get('required_capabilities',[]),annotation.get('optional_capabilities',[]),
                        annotation.get('inappropriate_capabilities',[]),selected)
    alternatives=annotation.get('acceptable_routes')
    result['routing_appropriateness']=int(any(set(r)==set(selected) for r in alternatives)) if alternatives else result['capability_selection_exact']
    predicted='both' if 'memory' in selected and 'personalization' in selected else 'memory' if 'memory' in selected else 'ocean' if 'personalization' in selected else 'rag_only'
    if 'provisional_expected_route' in ref:
        from .core import route_accuracy
        result.update(route_accuracy(ref['provisional_expected_route'],ref['provisional_acceptable_routes'],predicted))
    result['predicted_route']=predicted
    return result
