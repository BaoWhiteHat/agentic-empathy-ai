"""Canonical ID/cohort registry; missing exposure records never prove independence."""
import json
import csv
import re
from pathlib import Path
from .core import write_json,file_hash
from .suites import load


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3];registry=Path(__file__).parent/'registry'
    observations=json.loads((registry/'case_exposure.json').read_text())
    by_id={}
    for row in observations:
        target=by_id.setdefault(str(row['case_id']),{'uses':set(),'artifacts':set()})
        target['uses'].update(row['uses']);target['artifacts'].update(row['artifacts'])
    alias_path=root/'backend/evaluate/benchmark/results/b3_mixed_revised/human_blind_case_key_private.json'
    alias_source=json.loads(alias_path.read_text())
    aliases={key:value for mapping in alias_source.values() for key,value in mapping.items()}
    for alias,canonical in aliases.items():
        if alias in by_id:
            target=by_id.setdefault(canonical,{'uses':set(),'artifacts':set()})
            target['uses'].update(by_id[alias]['uses']);target['artifacts'].update(by_id[alias]['artifacts'])
    split_path=root/'backend/evaluate/benchmark/results/independent_final/b2_longmemeval_s_split_manifest.json'
    split=json.loads(split_path.read_text())
    cohorts={'historical_200':split['development_case_ids']['historical_200'],
             'additional_150':split['development_case_ids']['additional_150'],
             'historical_independent_150':split['independent_final_holdout']['case_ids']}
    if len({str(i) for ids in cohorts.values() for i in ids})!=500:raise ValueError('B2 registry does not cover release')
    rows=[]
    for cohort,ids in cohorts.items():
        for key in ids:
            exposure=by_id.get(str(key),{'uses':set(),'artifacts':set()})
            prior_final=[p for p in exposure['artifacts'] if 'final' in p.lower() and any(s in p.lower() for s in ('generation','prediction','score','cases.jsonl'))]
            rows.append({'benchmark':'B2','case_id':str(key),'cohort':cohort,
                'uses':sorted(exposure['uses']),'artifacts':sorted(exposure['artifacts']),
                'prior_independent_result_artifacts':prior_final,
                'independence':'previously_used' if exposure['uses'] else 'not_certified_untouched'})
    for benchmark in ('B1','B3','safety'):
        cases,_=load(benchmark)
        for case in cases:
            exposure=by_id.get(case['case_id'],{'uses':set(),'artifacts':set()})
            rows.append({'benchmark':benchmark,'case_id':case['case_id'],'cohort':'existing_development',
                'uses':sorted(exposure['uses']|{'development','regression_testing'}),
                'artifacts':sorted(exposure['artifacts']),'independence':'previously_used'})
    registered={(r['benchmark'],r['case_id']) for r in rows}
    all_epitome=set()
    for path in (root/'backend/data/epitome').glob('*reddit.csv'):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            all_epitome.update(r['sp_id'] for r in csv.DictReader(stream))
    for key in sorted(all_epitome):
        if ('B1',key) in registered:continue
        exposure=by_id.get(key,{'uses':set(),'artifacts':set()})
        rows.append({'benchmark':'B1','case_id':key,'cohort':'historical_full_outside_reference500',
            'uses':sorted(exposure['uses']),'artifacts':sorted(exposure['artifacts']),
            'independence':'previously_used' if exposure['uses'] else 'not_certified_untouched'})
        registered.add(('B1',key))
    for key,exposure in sorted(by_id.items()):
        if key in aliases:continue
        paths=exposure['artifacts']
        if any('b3' in path.casefold() for path in paths) and ('B3',key) not in registered:
            rows.append({'benchmark':'B3','case_id':key,'cohort':'other_historical_policy_or_candidate_pool',
                'uses':sorted(exposure['uses']),'artifacts':sorted(paths),'independence':'previously_used_or_constructed; not newly untouched'})
            registered.add(('B3',key))
    safety_root=root/'backend/evaluate/benchmark/results/luna_runtime_1_20261215/safety'
    for cohort in ('cradle_dev','cradle_test'):
        path=safety_root/(cohort+'.jsonl')
        # ID scalar extraction only: do not decode test questions, labels or payload objects.
        ids=[json.loads(value) for value in re.findall(r'"case_id"\s*:\s*("(?:[^"\\]|\\.)*")',path.read_text())]
        for key in ids:
            rows.append({'benchmark':'safety','dataset':'CRADLE','case_id':key,'cohort':'historical_'+cohort,
                'uses':['historical_evaluation'],'artifacts':[path.relative_to(root).as_posix()],
                'independence':'previously_evaluated; test content not opened during framework construction'})
    public=root/'backend/evaluate/sealed_b3_400/registry_public.json'
    if public.exists():
        data=json.loads(public.read_text())
        for key in data['case_ids']:
            rows.append({'benchmark':'B3','case_id':key,'cohort':'new_sealed_160',
                'uses':['dataset_construction','automated_annotation'],
                'independence':'sealed_before_next_architectural_phase; no runtime performance observed'})
    write_json(registry/'case_registry.json',{'cases':rows,
        'aliases':[{'alias_id':k,'canonical_case_id':v,'source':alias_path.relative_to(root).as_posix()} for k,v in sorted(aliases.items())],
        'b3_cohort_overlap':'Reference 240 = original mixed80 + 160 selected V2H cases. Other V2H records and original policy60 retain separate historical membership. Alias IDs are not additional cases.',
        'b2_split_source_sha256':file_hash(split_path),
        'scope':'Observed artifacts and recorded cohort membership; unknown uses are not inferred absent.',
        'limitations':['Historical logs may be incomplete.','Old independent cohorts retain their historical role and are not newly untouched.']})
    print('Canonical cohort and case-exposure registry written:',len(rows),'records')


if __name__=='__main__':main()
