"""Supplementary Phase 2D: deterministic recent history, reusing Phase 2B execution."""
import argparse
import asyncio
import json
import hashlib
import time
from pathlib import Path
import pandas as pd
import run_benchmark_b2_200_revised as b
import analyze_benchmark_b2_200_revised as a

OLD = b.RESULTS_DIR
OUT = OLD.parent / 'b2_200_recent_history'
LABEL = 'RAG+Recent History'
PREFIX = 'bench_b2recent_20261213_'

def configure():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ['RESULTS_DIR','SAMPLE_MANIFEST_PATH','DATASET_AUDIT_PATH','CORPUS_AUDIT_PATH','ERRORS_PATH']:
        old = getattr(b, name)
        setattr(b, name, OUT if name == 'RESULTS_DIR' else OUT / old.name)
    if not b.CORPUS_AUDIT_PATH.exists():
        b.CORPUS_AUDIT_PATH.write_bytes((OLD/'corpus_overlap_audit.json').read_bytes())

def preflight():
    original = json.loads((OLD/'experiment_manifest.json').read_text(encoding='utf-8'))
    for name, digest in original['integrity_verification']['result_sha256'].items():
        assert b.sha256_file(OLD/name) == digest, f'Existing result changed: {name}'
    for name, digest in original['prompt_source_sha256'].items():
        data=(b.REPO_DIR/name).read_bytes()
        variants=[data]
        if name=='backend/core/engine.py':
            variants += [data.rstrip(b'\r\n')+b'\n',data.rstrip(b'\r\n')+b'\r\n']
        assert any(hashlib.sha256(x).hexdigest()==digest for x in variants), f'Production/prompt incompatibility: {name}'
    old = pd.read_csv(OLD/'scored_answers.csv', dtype={'question_id':str}, keep_default_na=False)
    cases, audit = b.select_and_validate_cases()
    histories = {str(c['question_id']): b.prepare_history(c) for c in cases}
    ids = set(histories)
    assert len(old)==1200 and not old.duplicated(['question_id','config']).any()
    assert all(set(g.question_id)==ids and len(g)==200 for _,g in old.groupby('config'))
    corpus = b.audit_corpus_and_copy()
    rows=[]
    for case in cases:
        cid=str(case['question_id']); h=histories[cid]; chosen=h['turns'][-10:]
        assert all(b.parse_dataset_date(t['session_date'])<=h['question_date_parsed'] for t in chosen)
        assert all(not ({'answer','gold_answer','answer_session_ids','has_answer'} & set(t)) for t in chosen)
        evidence=set(h['eligible_evidence_session_ids'])
        found={t['session_id'] for t in chosen}&evidence
        rows.append({'question_id':cid,'records':len(chosen),'history_tokens':b.count_tokens(b.format_dated_history(h['question_date'],chosen)),
                     'available_evidence_sessions':len(evidence),'retrieved_evidence_sessions':len(found),
                     'record_ids':json.dumps([t['record_id'] for t in chosen])})
    b.atomic_csv(OUT/'offline_recent_selection.csv',pd.DataFrame(rows))
    manifest={'configuration':LABEL,'phase':'supplementary after Phase 2B','history_selection':'last 10 eligible records; chronological; no query-dependent selection',
              'internal_execution_alias':'RAG+Memory; history get_context replaced only for this process',
              'dataset':audit,'corpus':corpus,'production_hashes':original['prompt_source_sha256'],
              'existing_results_hashes':original['integrity_verification']['result_sha256'],
              'pricing':original['pricing_usd_per_million_tokens'],'runner_sha256':b.sha256_file(Path(__file__)),
              'offline_checks_passed':True,'router_calls_authorized':0}
    b.atomic_json(OUT/'experiment_manifest.json',manifest)
    print('Offline preflight passed: exact IDs, existing hashes, production hashes, corpus, dates, role-only history fields.',flush=True)
    return cases,histories

def analyze():
    recent=pd.read_csv(OUT/'scored_answers.csv',dtype={'question_id':str},keep_default_na=False)
    old=pd.read_csv(OLD/'scored_answers.csv',dtype={'question_id':str},keep_default_na=False)
    assert len(recent)==200 and recent.question_id.nunique()==200 and set(recent.question_id)==set(old.question_id)
    combined=pd.concat([old,recent],ignore_index=True)
    combined['config']=combined.config.replace({'Simple History Retrieval':'RAG+BM25 History Retrieval'})
    a._summary_rows(recent).to_csv(OUT/'summary_by_configuration.csv',index=False)
    a._summary_rows(combined).to_csv(OUT/'combined_seven_configurations.csv',index=False)
    a.PAIRED_COMPARISONS=[('RAG+Memory',LABEL),('RAG+BM25 History Retrieval',LABEL),(LABEL,'RAG')]
    a._paired_stats(combined).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.concat([a._summary_rows(g).assign(question_type=t) for t,g in recent.groupby('question_type')]).to_csv(OUT/'question_type_results.csv',index=False)
    combined['config']=combined.config.replace({LABEL:'Recent temporary'})
    evidence=[]
    for c in ['RAG+Memory','Simple History Retrieval',LABEL]:
        g=recent if c==LABEL else old[old.config==c]
        available=g.available_answer_evidence_count.sum(); found=g.retrieved_answer_evidence_count.sum()
        evidence.append({'config':c,'evidence_retrieved':int(found),'evidence_available':int(available),'evidence_recall':found/available,'questions_with_evidence':int((g.retrieved_answer_evidence_count>0).sum()),'questions':len(g)})
    pd.DataFrame(evidence).to_csv(OUT/'evidence_retrieval_comparison.csv',index=False)
    cols=['retrieved_history_record_count','retrieved_history_context_tokens','context_token_estimate','total_api_input_tokens','total_api_output_tokens','retrieval_latency_seconds','generation_latency_seconds','end_to_end_latency_seconds','estimated_api_cost_usd']
    recent[cols].agg(['mean','median','sum','max']).to_csv(OUT/'token_latency_cost_summary.csv')
    m=json.loads((OUT/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert all(b.sha256_file(OLD/name)==digest for name,digest in m['existing_results_hashes'].items())
    b.atomic_json(OUT/'integrity_checks.json',{'rows':200,'unique_ids':200,'duplicate_pairs':int(recent.duplicated(['question_id','config']).sum()),'old_result_hashes_unchanged':True,'router_calls':int(recent.router_call_count.sum()),'models':sorted(set(recent.actual_model_ids))})
    assert b.tree_hashes(b.SOURCE_CORPUS)==m['corpus']['source_file_sha256']
    m['status']='complete'
    m['actual_generation_model_ids']=sorted({call['model_id'] for value in recent.api_calls_json for call in json.loads(value) if call['call_type']=='answer_generation'})
    m['summary']={'rows':200,'correct':int(recent.is_correct.sum()),'estimated_full_cost_usd':float(recent.estimated_api_cost_usd.sum()),'router_calls':int(recent.router_call_count.sum())}
    b.atomic_json(OUT/'experiment_manifest.json',m)
    print('Analysis complete.',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--all',action='store_true'); p.add_argument('--analyze',action='store_true'); args=p.parse_args()
    configure()
    if args.analyze: analyze(); return
    cases,histories=preflight()
    if args.prepare: return
    if not args.all: p.error('choose --prepare, --all or --analyze')
    system=b.initialize_system()
    def recent_context(user_id,limit=10,current_emotion=None,current_message=None):
        start=time.perf_counter(); h=system._b2_history_by_user[user_id]; chosen=h['turns'][-10:]
        text=b.format_dated_history(h['question_date'],chosen); trace=b.CURRENT_TRACE.get()
        if trace:
            trace.history_method='Chronological recent 10'; trace.history_retrieved=chosen
            trace.history_context_text=text; trace.history_retrieval_seconds+=time.perf_counter()-start
        return text
    system.memory.get_context=recent_context
    original_one=b.run_one_configuration
    async def run_recent(*args,**kwargs):
        args=list(args); args[5]='RAG+Memory'
        return await original_one(*args,**kwargs)
    b.run_one_configuration=run_recent
    original_save=b.save_completed_row
    def save(path,row):
        row['config']=LABEL
        calls=json.loads(row['api_calls_json'])
        for call in calls: call['config']=LABEL
        row['api_calls_json']=json.dumps(calls)
        return original_save(path,row)
    b.save_completed_row=save; b.CONFIGS=[LABEL]
    try:
        for smoke, subset, path in [(True,cases[:5],OUT/'smoke/generated_answers.csv'),(False,cases,OUT/'generated_answers.csv')]:
            asyncio.run(b.run_stage(system,subset,histories,PREFIX,path,smoke))
            f=b.load_existing_rows(path)
            assert (f.router_call_count==0).all() and (f.generation_call_count==1).all()
            assert (f.retrieved_history_record_count<=10).all() and f.answer.notna().all()
            print('Smoke passed' if smoke else 'Full 200 completed',flush=True)
    finally:
        b.cleanup_own_namespace(system,PREFIX)
        assert b.count_own_namespace(system,PREFIX)==0
        b.close_system_safely(system)
    analyze()

if __name__=='__main__': main()
