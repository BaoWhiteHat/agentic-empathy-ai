"""Development cohort audits; holdout registry metadata only."""
from collections import Counter
from pathlib import Path
import json
import statistics
from .suites import load
from .core import write_json,file_hash


def main():
    from .release import assert_editable
    assert_editable()
    import tiktoken
    tokenizer=tiktoken.get_encoding('cl100k_base')
    root=Path(__file__).resolve().parents[3]
    report={}
    for name in ('B1','B2','B3','safety'):
        cases,sources=load(name)
        lengths=sorted(len(tokenizer.encode(c['input']['message'])) for c in cases)
        record={'count':len(cases),'unique_ids':len({c['case_id'] for c in cases}),
                'case_ids':[c['case_id'] for c in cases],'sources':sources,
                'categories':dict(Counter(c.get('category','not_annotated') for c in cases)),
                'input_tokens_cl100k':{'min':min(lengths),'median':statistics.median(lengths),
                                       'p95':lengths[int(len(lengths)*.95)],'max':max(lengths)},
                'independence':'previously used development; no untouched claim'}
        if name=='B1':
            record['diversity']='Historical posts retained; token diversity audited. No new emotion/theme labels invented.'
        if name=='B2':
            from .adapters import history_records
            counts=[len(history_records(c['input']['history'])) for c in cases]
            record['native_graph_replay_records']={'min':min(counts),'max':max(counts),'runtime_candidate_cap':2000,
                                                   'cap_binds_in_reference_cohort':any(n>2000 for n in counts)}
            record['abstention_cases']=sum(c['reference']['abstention'] for c in cases)
            record['evidence_unavailable_after_cutoff']=sum(not(set(c['reference']['evidence_ids'])&
                    {s['session_id'] for s in c['input']['history']}) for c in cases)
        report[name]=record
    holdout=root/'backend/evaluate/sealed_b3_400/registry_public.json'
    if holdout.exists():
        public=json.loads(holdout.read_text())
        report['B3']['holdout_registry_sha256']=file_hash(holdout)
        report['B3']['holdout_count']=public['count']
        report['B3']['holdout_validated']=public['validated']
    write_json(root/'backend/evaluate/unified_validation/dataset_audit.json',report)
    print('Development dataset audit completed')


if __name__=='__main__':main()
