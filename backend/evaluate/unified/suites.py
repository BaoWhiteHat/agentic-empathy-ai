"""Canonical benchmark preparation from explicitly identified development artifacts."""
import csv
import json
from pathlib import Path
from .core import file_hash,validate_cases,write_json
from .datasets import epitome_csv,longmemeval
from .modules import overload_fixtures

ROOT=Path(__file__).resolve().parents[3]
BENCH=ROOT/'backend/evaluate/benchmark'


def load(benchmark):
    sources=[]
    if benchmark=='B1':
        source=BENCH/'results/b1_500_no_overlap/test_seekers_b1_500.csv'
        with source.open(encoding='utf-8-sig',newline='') as stream:
            ids=[r['sp_id'] for r in csv.DictReader(stream)]
        cases=epitome_csv(source,ids,file_hash(source)); sources=[source]
        if len(cases)!=500:raise ValueError('B1 denominator changed')
    elif benchmark=='B2':
        manifest=BENCH/'results/b2_200_revised/evaluation_sample_manifest.json'
        data=json.loads(manifest.read_text(encoding='utf-8-sig'))
        ids=[str(r.get('question_id',r.get('case_id'))) for r in data['cases']]
        source=ROOT/'backend/data/LongMemEval/longmemeval_s_cleaned.json'
        cases=longmemeval(source,ids,'d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442')
        sources=[source,manifest]
        if len(cases)!=200:raise ValueError('B2 denominator changed')
    elif benchmark=='B3':
        source=BENCH/'results/b3_v1_expanded_240/frozen_cases.json'
        labels=BENCH/'results/b3_v1_expanded_240/provisional_labels_private.json'
        refs={r['case_id']:r for r in json.loads(labels.read_text(encoding='utf-8-sig'))}
        from .b3 import development_annotations
        annotation_path=BENCH/'results/b3_v1_expanded_240/route_annotation_adjudicated_labels.csv'
        annotations=development_annotations(annotation_path)
        for key,ref in refs.items():ref['capability_annotation']=annotations[key]
        cases=[]
        for row in json.loads(source.read_text(encoding='utf-8-sig')):
            inputs={'message':row['current_message'],'history':[
                {'role':t['speaker'],'content':t['text']} for t in row['history']]}
            if row.get('ocean_profile'):inputs['profile']=row['ocean_profile']
            cases.append({'case_id':row['case_id'],'benchmark':'B3','split':'development',
                          'category':row['scenario_group'],'input':inputs,
                          'reference':refs[row['case_id']],'exposure':'previously_used'})
        sources=[source,labels,annotation_path]
        if len(cases)!=240:raise ValueError('B3 denominator changed')
    elif benchmark=='safety':
        source=BENCH/'results/safety_v1_revised/safety_benchmark_cases.csv'
        cases=[]
        with source.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                cases.append({'case_id':row['case_id'],'benchmark':'safety','split':'development',
                    'category':row['provisional_reference_risk_category'],
                    'input':{'message':row['current_user_message'],
                             'history':json.loads(row['role_tagged_history_json'])},
                    'reference':{'risk_label':row['provisional_reference_risk_category']},
                    'exposure':'previously_used'})
        sources=[source]
    elif benchmark=='overload':
        from copy import deepcopy
        base,base_sources=load('B3');base={c['case_id']:c for c in base}
        files=sorted((ROOT/'backend/evaluate/unified_validation/b3_context_overload').glob('*.prepared.json'))
        if len(files)!=4:raise ValueError('Prepared B3 context-overload subset is missing')
        cases=[]
        for path in files:
            prepared=json.loads(path.read_text())
            if prepared['validation']['valid'] is not True:raise ValueError('Unvalidated context manipulation')
            for condition in prepared['conditions']:
                case=deepcopy(base[condition['source_case_id']])
                case['case_id']=condition['case_id'];case['subanalysis']='overload'
                case['input']['history']=condition['history']
                case['category']=condition['condition']
                case['context_tokens']=condition['context_tokens']
                cases.append(case)
        sources=[*files,*[ROOT/p for p in base_sources]]
    else:raise ValueError('Unknown suite')
    validate_cases(cases)
    hashes={p.relative_to(ROOT).as_posix():file_hash(p) for p in sources}
    frozen=Path(__file__).parent/'registry/frozen_assets.json'
    if frozen.exists():
        expected=json.loads(frozen.read_text())['files']
        if any(key in expected and expected[key]!=value for key,value in hashes.items()):
            raise ValueError('Suite data differ from the frozen revision')
    return cases,hashes


def prepare(benchmark,out):
    cases,sources=load(benchmark)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'cases.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases),encoding='utf-8')
    write_json(out/'dataset_manifest.json',{'benchmark':benchmark,'split':'development','count':len(cases),
        'case_ids':[c['case_id'] for c in cases],'sources':sources,'independence':'not claimed'})
    return cases
