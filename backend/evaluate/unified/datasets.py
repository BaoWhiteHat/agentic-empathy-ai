"""Explicit selection only; never enumerate sealed case payloads for development."""
import csv
from datetime import datetime
from .core import file_hash, validate_cases


def checked_hash(path, expected):
    if file_hash(path) != expected:
        raise ValueError('Dataset hash mismatch')


def date(value):
    for fmt in ('%Y/%m/%d (%a) %H:%M','%Y/%m/%d (%a)','%Y-%m-%d','%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(value,fmt)
        except ValueError:
            pass
    raise ValueError(f'Unrecognized dataset date: {value!r}')


def longmemeval(path, ids, expected_hash):
    from backend.evaluate.benchmark.development.longmemeval_selected_case_loader import load_selected_cases
    checked_hash(path,expected_hash)
    if len(set(ids)) != len(ids) or not all(isinstance(i,str) for i in ids):
        raise ValueError('Explicit unique string IDs required')
    records=load_selected_cases(path,ids)
    cases=[]
    for key in ids:
        row=records[key]
        arrays=[row[k] for k in ('haystack_dates','haystack_sessions','haystack_session_ids')]
        if len({len(a) for a in arrays}) != 1:
            raise ValueError('Session arrays differ in length')
        cutoff=date(row['question_date'])
        sessions=sorted(((date(d),i,sid,s) for i,(d,s,sid) in enumerate(zip(*arrays)) if date(d)<=cutoff),key=lambda x:(x[0],x[1]))
        history=[{'date':d.isoformat(),'session_id':sid,'turns':[
            {'role':t['role'],'content':t['content']} for t in session
            if t['role'] in ('user','assistant') and t['content'].strip()]}
            for d,_,sid,session in sessions]
        cases.append({'case_id':key,'benchmark':'B2','split':'development','category':row['question_type'],
            'input':{'message':row['question'],'question_date':row['question_date'],'history':history},
            'reference':{'answer':row['answer'],'evidence_ids':row['answer_session_ids'],
                         'abstention':'_abs' in key},'exposure':'previously_used_or_unknown'})
    validate_cases(cases)
    return cases


def epitome_csv(path, ids, expected_hash):
    checked_hash(path,expected_hash)
    wanted=set(ids)
    cases=[]
    with open(path,encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['sp_id'] in wanted:
                cases.append({'case_id':row['sp_id'],'benchmark':'B1','split':'development',
                              'input':{'message':row['seeker_post']},'exposure':'previously_used_or_unknown'})
    validate_cases(cases)
    if {c['case_id'] for c in cases} != wanted:
        raise ValueError('Missing selected EPITOME IDs')
    return cases
