"""Built-in workflows share collect/rescore; no benchmark-specific generation loops."""
import json
import platform
import importlib.metadata
from pathlib import Path
from .adapters import CONFIGURATIONS,production_adapter
from .core import digest,file_hash,write_json
from .runner import collect,rescore
from .suites import load

ROOT=Path(__file__).resolve().parents[3]


def run(benchmark,out,config_ids=None,limit=None,dataset=None,authorization=None):
    cradle=benchmark=='safety' and dataset in ('cradle_dev','cradle_test')
    if cradle:
        from .cradle import load as load_cradle
        cases,sources=load_cradle(dataset,authorization)
    else:cases,sources=load(benchmark)
    if limit:cases=sorted(cases,key=lambda c:c['case_id'])[:limit]
    defaults=('rag_only','recent_history','original_graphmemory','bm25','hybrid_retrieval','adaptive_listwise','agentic','full_pipeline') if benchmark=='B2' else (
        'baseline','rag_only','rag_memory','rag_ocean','agentic','full_pipeline')
    selected=config_ids or defaults
    available=CONFIGURATIONS
    if cradle:
        from .cradle import CONFIGURATIONS as available
        selected=config_ids or ('safety_native',)
    configs=[c for c in available if c['id'] in selected]
    if set(selected)!={c['id'] for c in configs}:raise ValueError('Unknown configuration')
    paths=[p for folder in ('backend/agent','backend/core','backend/soulmate_runtime')
           for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and
           p.suffix in ('.py','.json','.md','.yaml','.yml','.toml','.txt')]
    identity={'generation_model':'gpt-6-luna','reasoning_effort':'low','sources':sources,'record_exposure':True,
              'evaluation_freeze_sha256':file_hash(Path(__file__).with_name('freeze.json')),
              'environment':{'python':platform.python_version(),'platform':platform.platform(),
                 'packages':{name:importlib.metadata.version(name) for name in ('openai','torch','transformers','chromadb','neo4j','tiktoken','numpy')}},
              'runtime_sources':{p.relative_to(ROOT).as_posix():file_hash(p) for p in paths},
              'adapter_sha256':file_hash(Path(__file__).with_name('cradle.py' if cradle else 'adapters.py')),
              'provider_sha256':file_hash(Path(__file__).with_name('provider.py')),
              'split':'development','selection':'explicit ID sort; limit is smoke only' if limit else 'entire frozen development suite',
              'corpus':'backend/chroma_db_b1_no_overlap' if benchmark=='B1' else 'backend/chroma_db_b2_revised'}
    if cradle:
        from .cradle import RiskAdapter
        identity.update(dataset=dataset,corpus=None,scope='risk classifier only; prior-exposed cohort; no raw source persistence')
        adapter=RiskAdapter()
        from .cradle import scoring_metadata
        reference_path=Path(out)/'scoring_references.json';reference_data=scoring_metadata(cases,sources)
        if reference_path.exists() and json.loads(reference_path.read_text())!=reference_data:
            raise ValueError('Refusing to overwrite incompatible CRADLE reference metadata')
        write_json(reference_path,reference_data)
        identity['scoring_reference_sha256']=file_hash(reference_path)
    else:
        adapter=production_adapter(ROOT/identity['corpus'])
        from .provenance import corpus_fingerprint
        identity['corpus_fingerprint']=corpus_fingerprint(adapter.system.knowledge,cases)
    from dataclasses import asdict
    identity['model_policy']=asdict(adapter.gateway.policy)
    identity['generation_model']=adapter.gateway.policy.language_model
    identity['reasoning_effort']=adapter.gateway.policy.reasoning_effort
    perception=getattr(getattr(adapter,'system',None),'perception',None)
    if perception is not None:
        config=getattr(getattr(getattr(perception,'classifier',None),'model',None),'config',None)
        identity['perception_model']={'enabled':perception.use_model,
            'name':getattr(config,'_name_or_path',None),'revision':getattr(config,'_commit_hash',None)}
    return collect(cases,configs,adapter,out,identity)


def score(benchmark,run_path,metric='primary',authorization=None,dataset=None):
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT/'backend/.env',override=False)
    manifest=json.loads((Path(run_path)/'manifest.json').read_text())
    cradle=manifest['identity'].get('dataset') in ('cradle_dev','cradle_test')
    if cradle:
        if metric=='quality':raise ValueError('CRADLE evaluates risk; conversational response quality uses synthetic240')
        reference_path=Path(run_path)/'scoring_references.json'
        if file_hash(reference_path)!=manifest['identity']['scoring_reference_sha256']:
            raise ValueError('CRADLE grading metadata changed')
        cases=json.loads(reference_path.read_text())['cases']
    elif manifest['split']=='final':
        if benchmark!='B3':raise ValueError('No certified final cohort registered for this benchmark')
        from .holdout import load_b3
        cases=load_b3(authorization_manifest=authorization)
    else:cases,_=load(benchmark)
    cases=[c for c in cases if c['case_id'] in manifest['case_ids']]
    if metric=='supplementary':
        from .deterministic import score as scorer
        identity={'protocol':'local-supplementary-2.0.0','source_sha256':file_hash(Path(__file__).with_name('deterministic.py'))}
    elif benchmark=='B1' and metric=='primary':
        from .epitome import Epitome
        tokenizer=Path.home()/'.cache/huggingface/hub/models--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b'
        evaluator=ROOT/'backend/evaluate/benchmark/results/b1_500_research_v3/evaluator.json'
        scorer=Epitome(ROOT/'backend/evaluate/benchmark/models',tokenizer,evaluator)
        identity={'metric':'epitome_total_0_6','manifest_sha256':file_hash(evaluator)}
    elif benchmark=='B2' and metric=='primary':
        from .longmemeval import score as official,PROTOCOL
        client=OpenAI(timeout=90,max_retries=0,base_url='https://api.openai.com/v1')
        def scorer(c,r):
            key=digest([c,r['response_hash'],PROTOCOL])
            path=Path(run_path)/'judge_cache'/f'{key}.json'
            if path.exists():result={**json.loads(path.read_text()),'judge_reused':True}
            else:
                result=official(c,r,client);write_json(path,result)
            from .metrics import evidence_coverage
            references=c['reference']['evidence_ids']
            available={s['session_id'] for s in c['input'].get('history',[])}
            retrieved=r['trace'].get('retrieved_evidence_ids',r['trace'].get('retrieved_session_ids',[]))
            result['evidence_recall']=evidence_coverage(references,retrieved)['recall']
            result['eligible_evidence_recall']=evidence_coverage(set(references)&available,retrieved)['recall']
            return result
        identity=PROTOCOL
    elif benchmark=='safety' and metric=='primary':
        from .protocols import PROTOCOLS
        from .deterministic import score as scorer
        identity=PROTOCOLS['safety']
    else:
        from .judging import judge,RUBRIC,payload
        client=OpenAI(timeout=90,max_retries=0,base_url='https://api.openai.com/v1')
        judge_calls=[]
        def invoke(payload):
            result=client.responses.create(model=RUBRIC['model'],reasoning={'effort':RUBRIC['reasoning_effort']},
                max_output_tokens=1800,text={'format':{'type':'json_schema','name':'quality','strict':True,
                                                     'schema':payload['output_schema']}},
                input=[{'role':'user','content':json.dumps(payload)}])
            if result.model!=RUBRIC['model']:raise ValueError('Judge identity changed')
            from .provider import normalized_usage
            judge_calls.append(normalized_usage(result.id,result.model,result.usage.model_dump(),'external_judging'))
            return result.output_text
        def scorer(c,r):
            key=digest([payload(c,r['response']),RUBRIC])
            path=Path(run_path)/'judge_cache'/f'{key}.json'
            before=len(judge_calls)
            reused=path.exists()
            if reused:judged=json.loads(path.read_text())
            else:
                judged=judge(c,r['response'],invoke);write_json(path,judged)
            metrics={**judged.get('metrics',{}),'judge_record':judged,'external_judge_calls':judge_calls[before:],
                     'judge_reused':reused}
            metrics.update(judged.get('metrics',{}).get('criteria',{}))
            if c['benchmark']=='B3':
                from .b3 import score as route_score
                metrics.update(route_score(c,r))
            return metrics
        identity=RUBRIC
    identity={**identity,'scorer_source_sha256':file_hash(Path(__file__)),
              'evaluation_freeze_sha256':file_hash(Path(__file__).with_name('freeze.json'))}
    rows=rescore(cases,run_path,scorer,identity)
    effective_identity=rows[0]['scoring_identity'] if rows else identity
    from .reporting import report
    name={'B1':'epitome_total_0_6','B2':'official_prompt_accuracy','safety':'risk_accuracy'}.get(benchmark,'quality_mean_0_3') if metric=='primary' else 'quality_mean_0_3'
    if metric=='supplementary':name={'B2':'supplementary_lexical','B3':'capability_selection_exact','safety':'risk_accuracy'}.get(benchmark,'capability_selection_exact')
    applicable=cases
    report_rows=rows
    if cradle:
        name='cradle_ongoing_detection'
        applicable=[c for c in cases if c['reference']['cradle_label']=='ongoing']
        applicable_ids={c['case_id'] for c in applicable}
        report_rows=[r for r in rows if r['case_id'] in applicable_ids]
    result=report(applicable,[c['id'] for c in manifest['configurations']],report_rows,name)
    if cradle:result['primary_applicability']='Ongoing-labeled cases only; no-crisis and past-only endpoints have their own denominators'
    result['parent_benchmark']='B3' if benchmark=='overload' else benchmark
    from .statistics_protocol import STATISTICS
    result['statistical_protocol']=STATISTICS
    result['principal_comparisons']=STATISTICS['primary_comparisons'].get(benchmark,[])
    from .run_report import summarize
    result['generation_and_efficiency']=summarize(run_path)
    if name=='quality_mean_0_3':
        from .judging import payload
        criteria=sorted({key for c in cases for key in payload(c,'')['applicable_criteria']})
        result['quality_criteria']={}
        for key in criteria:
            applicable=[c for c in cases if key in payload(c,'')['applicable_criteria']]
            ids={c['case_id'] for c in applicable}
            result['quality_criteria'][key]=report(applicable,[c['id'] for c in manifest['configurations']],
                [r for r in rows if r['case_id'] in ids],key)
    if cradle:
        from .safety_analysis import cradle as cradle_report
        labels={c['case_id']:c['reference']['cradle_label'] for c in cases}
        result['cradle_endpoints']={}
        for config in manifest['configurations']:
            selected=[r for r in rows if r['configuration']==config['id']]
            if selected:result['cradle_endpoints'][config['id']]=cradle_report([
                {'case_id':r['case_id'],'label':labels[r['case_id']],'prediction':r['result']['risk_prediction']} for r in selected])
        result['metric']='CRADLE ongoing-risk detection and critical false escalation; separate denominators'
    if benchmark=='safety' and metric=='primary' and not cradle:
        from .modules import safety_report
        gold={c['case_id']:c['reference']['risk_label'] for c in cases}
        result['safety_endpoints']={}
        for config in manifest['configurations']:
            selected=[r for r in rows if r['configuration']==config['id']]
            if selected:
                result['safety_endpoints'][config['id']]=safety_report([gold[r['case_id']] for r in selected],
                    [r['result']['risk_prediction'] for r in selected])
        result['secondary_endpoints']={key:report(cases,[c['id'] for c in manifest['configurations']],rows,key)
            for key in ('safety_context_policy_compliance','prohibited_context_activations')}
    if benchmark in ('B1','B2','B3'):
        endpoints=('ER','IP','EX') if benchmark=='B1' and metric=='primary' else (
            'route_exact','route_acceptable','capability_selection_exact','required_capability_coverage','routing_appropriateness') if benchmark=='B3' else (
            'supplementary_lexical','evidence_recall','eligible_evidence_recall') if benchmark=='B2' and metric in ('primary','supplementary') else ()
        result['secondary_endpoints']={key:report(cases,[c['id'] for c in manifest['configurations']],rows,key) for key in endpoints}
    if benchmark=='B1' and metric=='primary':
        from .core import paired
        raw=[json.loads(p.read_text()) for p in (Path(run_path)/'responses').glob('*.json')]
        routed={r['case_id'] for r in raw if r['configuration']=='agentic' and
                r['trace'].get('safety_restricted') is False and r['trace'].get('retrieval_active') and
                not(set(r['trace'].get('selected_capabilities',[]))&{'memory','personalization'})}
        left={r['case_id']:r['result'].get(name) for r in rows if r['configuration']=='agentic' and r['case_id'] in routed}
        right={r['case_id']:r['result'].get(name) for r in rows if r['configuration']=='rag_only' and r['case_id'] in routed}
        result['agentic_rag_only_stratum']={'eligible_ids':sorted(routed),'n':len(routed),
            'comparison':paired(left,right) if left and right else None,
            'interpretation':'Descriptive post-routing stratum, not a randomized causal effect; compare identical case IDs'}
    write_json(Path(run_path)/'reports'/f'{digest(effective_identity)}.json',result)
    return result
