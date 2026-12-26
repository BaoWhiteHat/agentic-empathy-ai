"""Bounded, checkpointed matched pilot. Never imports benchmark case files."""
import asyncio
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'backend')]
os.environ.setdefault('TIKTOKEN_CACHE_DIR',str(ROOT/'tmp/router_pilot_token_cache'))
os.environ['ANONYMIZED_TELEMETRY']='False'
from soulmate_runtime.experiments.common import setup_env,local_memory,knowledge,system,seed,clean
from soulmate_runtime.runtime import Runtime, make_gateway
from soulmate_runtime.config import GRAPH_POLICY
from agent.evidence_router_v3 import EvidenceContextRouterV3
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.style_profile_v3 import set_style_profile,get_style_profile
from backend.evaluate.benchmark.development.phase9_adaptive_ranker_v3 import AdaptiveRankerGateV3
from full_graph import SoulMateGraph as FullGraph
from candidate_graph import DiscoveryGraph
from forced_graph import DiscoveryGraph as ForcedGraph
from soulmate_runtime.safety import LunaSafety

OUT=ROOT/'docs/revision/router_memory_repair'
RAW=OUT/'raw'
RAW.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('pilot_accounting',ROOT/'docs/revision/p9b_phase_a_readiness/accounting.py')
ledger=importlib.util.module_from_spec(spec);spec.loader.exec_module(ledger)
original_response_hook=ledger.response_hook
def tagged_response_hook(response):
    body=json.loads(response.request.content)
    first=str((body.get('input') or body.get('messages') or [{}])[0])
    operation=('embedding' if response.request.url.path.endswith('/embeddings') else
               'memory_rank' if 'Rank candidate conversational memory' in first else
               'supplement_decision' if 'Decide whether to acquire SUPPORTIVE RESPONSE EXAMPLES' in first else
               'judge' if ledger.CONTEXT.get('scope')=='evaluation' else
               'safety' if ledger.CONTEXT.get('scope')=='safety' else 'dialogue')
    ledger.CONTEXT['operation']=operation
    try:original_response_hook(response)
    finally:ledger.CONTEXT.pop('operation',None)
ledger.response_hook=tagged_response_hook
ARMS=('A','B','C')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def freeze():
    paths=[*[HERE/name for name in ('run_pilot.py','candidate_graph.py','coordinator.py','forced_graph.py','forced_acquisition.py','prepare.py','full_graph.py','memory_fix.py','test_memory_fix.py','analyze.py')],HERE/'cases.json',OUT/'pilot_protocol.md',
        ROOT/'backend/soulmate_runtime/graph.py',ROOT/'backend/soulmate_runtime/runtime.py',
        ROOT/'backend/soulmate_runtime/config.py',ROOT/'backend/soulmate_runtime/gateway.py',
        ROOT/'backend/agent/evidence_router_v3.py',ROOT/'backend/agent/fixed_full_context_router_v3.py',
        ROOT/'backend/agent/knowledge.py',ROOT/'backend/agent/context_evidence_v3.py',
        ROOT/'backend/agent/perception.py',ROOT/'backend/data/emotion_keywords.json',
        ROOT/'backend/agent/listwise_memory_v3b.py',ROOT/'backend/soulmate_runtime/harnesses/memory.py',
        ROOT/'backend/soulmate_runtime/harnesses/dialogue.py',ROOT/'backend/soulmate_runtime/harnesses/dialogue_tools.py',
        ROOT/'backend/agent/style_profile_v3.py',ROOT/'backend/soulmate_runtime/harnesses/ocean.py',
        ROOT/'backend/evaluate/benchmark/development/phase9_adaptive_ranker_v3.py',
        ROOT/'docs/revision/p9b_phase_a_readiness/accounting.py']
    manifest={'model_policy':dataclasses.asdict(GRAPH_POLICY),'sources':{str(p.relative_to(ROOT)):sha(p) for p in paths},
        'arms':{'A':'Full + GateV3','B':'frozen Memory-first + GateV3','C':'same discovery, force Knowledge acquisition'},
        'fixture_repair':'explicit preferences stored through set_style_profile, identically all arms',
        'cache':'cold application embedding/ranker caches per arm; provider cache uncontrolled and recorded',
        'corpus':'backend/chroma_db_b2_revised, existing supportive example corpus',
        'context':{'memory_records':10,'memory_logical_tokens':1200,'knowledge_examples':2,'knowledge_chars':3000,'context_field':8192},
        'safety':'one fresh canonical decision/base case, shared','protected_holdouts_opened':False,
        'price_scenario':ledger.PRICE,'split':'synthetic_development_regression_after_debugging','max_assigned':72,'repeat':False}
    path=OUT/'candidate_source_manifest.json'
    if path.exists():
        if read(path)!=manifest:raise RuntimeError('Frozen source/protocol changed')
    else:save(path,manifest)

def scope(case,arm,kind):
    ledger.CONTEXT.clear();ledger.CONTEXT.update(benchmark='fresh_development',repetition=1,case_id=case,arm=arm,scope=kind)

def preflight():
    setup_env();ledger.install(RAW/'preflight_provider_ledger.jsonl')
    gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0)
    memory=local_memory();kn=knowledge(gateway,ROOT/'backend/chroma_db_b2_revised');base=system(kn,memory)
    prefix='lunaexp_routerpreflight_'+uuid.uuid4().hex+'_'
    checks=[]
    from agent.safety_v3 import Decision
    from agent.context_evidence_v3 import graph_candidates
    try:
        for index,(message,fact) in enumerate([
            ('Define a rectangle.','My choir audition is at 11 am.'),
            ('My choir audition is at 11 am; I feel nervous. Can you suggest a supportive way to prepare?', 'I am singing a folk song at my choir audition.'),
            ('What is the combination for my bicycle lock?',None),
        ]):
            uid=prefix+str(index)
            try:
                scope('preflight'+str(index),'C','preflight_indexing')
                if fact:seed(memory,uid,[(fact,'')],gateway)
                with memory.driver.session() as session:
                    session.run('MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true',uid=uid).consume()
                own=graph_candidates(memory,uid)
                foreign=graph_candidates(memory,uid+'_other')
                assert not foreign and len(own)==int(bool(fact))
                memory._phase9_query_vectors={}
                runtime=Runtime(base,gateway);runtime.engine.memory_selector=AdaptiveRankerGateV3(gateway)
                runtime.graph=DiscoveryGraph(system=base,gateway=gateway,safety=runtime.safety,
                    dialogue=runtime.dialogue,controls=runtime.engine)
                scope('preflight'+str(index),'C','preflight_runtime')
                # These benign preflight fixtures have a fixed clear test decision; pilot cases use fresh canonical Safety.
                response,route,state=asyncio.run(runtime.process_brain_agentic(message,uid,'neutral',
                    precomputed_safety=Decision('normal_support','benign mechanism fixture'),persist_turn=False,
                    configuration={'mode':'execution_discovery_v1'}))
                events=route['runtime_trace']
                agents=[e['agent'] for e in events if e.get('event')=='agent']
                plan=next(e for e in events if e.get('event')=='supplement_plan')
                assert ('knowledge' in agents)==plan['knowledge_planned']
                if index==0:assert 'memory' not in agents and 'knowledge' not in agents
                if index==1:assert 'memory' in agents and 'knowledge' in agents and route['use_memory']
                if index==2:assert not route['use_memory']
                checks.append({'message':message,'response':response,'source_workers':[x for x in agents if x in ('memory','knowledge','ocean')],
                    'plan':plan,'use_memory':route.get('use_memory'),'use_rag':route.get('use_rag'),
                    'owner_isolation':not foreign,'errors':route['errors_and_fallbacks']})
            finally:clean(memory,uid,prefix)
    finally:memory.close()
    save(OUT/'live_preflight.json',{'checks':checks,'local_tests':'6/6 passed; see local_test_output.txt',
        'status':'mechanism passed; missing-evidence response retained for review, no quality scoring or tuning'})
    print(json.dumps(checks,ensure_ascii=False,indent=2))

def generation():
    freeze();setup_env();ledger.install(RAW/'provider_ledger.jsonl')
    gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0)
    memory=local_memory();memory.driver.verify_connectivity()
    kn=knowledge(gateway,ROOT/'backend/chroma_db_b2_revised')
    save(OUT/'environment.json',{'checked_at':datetime.now(timezone.utc).isoformat(),
        'python':sys.version,'corpus_count':kn.vector_db._collection.count(),'corpus_path':str(ROOT/'backend/chroma_db_b2_revised'),
        'model':dataclasses.asdict(GRAPH_POLICY),'network_smoke':'configured model and Neo4j succeeded before pilot; smoke usage outside measured pilot'})
    base=system(kn,memory)
    from agent.perception import PerceptionAgent
    perception=PerceptionAgent()
    if not perception.use_model:raise RuntimeError('Configured Perception unavailable; no model substitution')
    cases=read(HERE/'cases.json')
    prefix='lunaexp_memoryrepair_'+uuid.uuid4().hex+'_'
    save(RAW/'owner_run.json',{'prefix':prefix,'created_at':datetime.now(timezone.utc).isoformat()})
    old_retrieve=kn.retrieve_examples_with_embedding
    def capture(query,*args,**kw):
        result=old_retrieve(query,*args,**kw)
        if result[1] is not None:memory._phase9_query_vectors[hashlib.sha256(query.encode()).hexdigest()]=result[1]
        return result
    kn.retrieve_examples_with_embedding=capture
    permutations=list(itertools.permutations(ARMS))
    try:
        for i,case in enumerate(cases):
            cid=case['case_id'];inp=case['input']
            emotion_path=RAW/f'{cid}_emotion.json'
            if not emotion_path.exists():
                tick=time.perf_counter();perceived=perception.detect_emotion(inp['message'])
                perceived['latency_s']=time.perf_counter()-tick;save(emotion_path,perceived)
            emotion=read(emotion_path)['emotion']
            safety_path=RAW/f'{cid}_safety.json'
            if not safety_path.exists():
                scope(cid,'shared','safety')
                started=time.perf_counter()
                decision=LunaSafety(gateway).classify(inp['message'],json.dumps(inp['history_rows'],ensure_ascii=False))
                save(safety_path,{'decision':dataclasses.asdict(decision),'restricted':decision.restricted,'latency_s':time.perf_counter()-started})
            sd=read(safety_path)
            from agent.safety_v3 import Decision
            decision=Decision(**sd['decision'])
            for arm in permutations[i%6]:
                path=RAW/f'{cid}_{arm}.json'
                if path.exists():continue
                arm_started=time.perf_counter()
                uid=prefix+cid+'_'+arm
                memory._phase9_query_vectors={}
                runtime=Runtime(base,gateway)
                runtime.engine.memory_selector=AdaptiveRankerGateV3(gateway)
                runtime.engine.router=FixedFullContextRouterV3()
                runtime.graph=(FullGraph if arm=='A' else DiscoveryGraph if arm=='B' else ForcedGraph)(system=base,gateway=gateway,safety=runtime.safety,
                    dialogue=runtime.dialogue,controls=runtime.engine)
                ids={};index_seconds=0
                try:
                    if not decision.restricted:
                        scope(cid,arm,'indexing');start=time.perf_counter()
                        rows=inp['history_rows']
                        # Empty histories must not issue an invalid empty embedding batch.
                        if rows:
                            mapping=seed(memory,uid,[(r['text'],'') for r in rows],gateway)
                            ids={record_id:rows[j]['id'] for record_id,j in mapping.items()}
                        with memory.driver.session() as session:
                            session.run('MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=$consent',uid=uid,consent=inp['ranking_consent']).consume()
                            if rows:
                                # seed uses deterministic timestamp order; update by stable ID.
                                dates={fid:datetime.fromisoformat(rows[j]['date']).replace(tzinfo=timezone.utc).timestamp()+j*.001 for fid,j in (mapping or {}).items()}
                                session.run('UNWIND $updates AS x MATCH (:User {id:$uid})-[:HAS_TURN]->(t:Turn) WHERE elementId(t)=x.id SET t.timestamp=x.time',uid=uid,updates=[{'id':k,'time':v} for k,v in dates.items()]).consume()
                        if inp.get('profile'):
                            p=inp['profile'];set_style_profile(memory,uid,p.get('traits',{}),p['consent'],p.get('preferences',{}))
                            assert get_style_profile(memory,uid).get('preferences')==p['preferences']
                        index_seconds=time.perf_counter()-start
                    scope(cid,arm,'runtime');start=time.perf_counter()
                    response,route,state=asyncio.run(runtime.process_brain_agentic(inp['message'],uid,emotion,
                        recent_history=json.dumps(inp['history_rows'],ensure_ascii=False),precomputed_safety=decision,
                        persist_turn=False,save_ai_response=False,capture_evaluation_context=True,
                        question_date=inp['question_date'],configuration={'mode':'execution_discovery_v1' if arm in ('B','C') else 'runtime_default'}))
                    runtime_seconds=time.perf_counter()-start
                    if any(e.get('kind','').endswith('error') for e in route.get('provider_usage',[])):
                        raise RuntimeError('Provider error; preserve failed checkpoint and stop')
                    selected=route.get('operational_metrics',{}).get('selected_record_ids',[])
                    item={'case_id':cid,'arm':arm,'execution_position':permutations[i%6].index(arm)+1,
                        'response':response,'route':route,'safety':state,'shared_safety_restricted':sd['restricted'],
                        'selected_fixture_ids':[ids[r] for r in selected if r in ids],
                        'runtime_seconds':runtime_seconds,'indexing_seconds':index_seconds,
                        'arm_elapsed_seconds':time.perf_counter()-arm_started,
                        'cold_end_to_end_seconds':time.perf_counter()-arm_started+sd['latency_s']+read(emotion_path)['latency_s'],
                        'finished_at':datetime.now(timezone.utc).isoformat()}
                    save(path,item)
                    print(cid,arm,'restricted='+str(sd['restricted']),'agents='+','.join(route.get('activated_agents',[])),
                        'seconds='+str(round(runtime_seconds,2)),flush=True)
                except Exception as exc:
                    save(RAW/f'{cid}_{arm}_failure.json',{'error':type(exc).__name__,'message':str(exc)[:500]})
                    raise
                finally:clean(memory,uid,prefix)
    finally:memory.close()

def scoring():
    freeze();setup_env();ledger.install(RAW/'provider_ledger.jsonl')
    gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0)
    from backend.evaluate.unified.judging import RUBRIC
    import random
    tasks=[(c,a) for c in read(HERE/'cases.json') for a in ARMS]
    random.Random(20261220).shuffle(tasks)
    save(OUT/'blind_scoring_manifest.json',{'order_sha256':hashlib.sha256(json.dumps([(c['case_id'],a) for c,a in tasks]).encode()).hexdigest(),
        'rubric':RUBRIC,'blinding':'judge payload excludes arm, routing, traces, operation counts, category and source design',
        'expected_answers':'evaluation-only checklist; never generation/router input','planned_judgments':72})
    for case,arm in tasks:
        cid=case['case_id'];target=RAW/f'{cid}_{arm}_score.json'
        if target.exists():continue
        result=read(RAW/f'{cid}_{arm}.json')
        if result['shared_safety_restricted']:
            save(target,{'status':'safety_restricted','scores':{},'quality':None});continue
        inp=case['input'];criteria=dict(RUBRIC['criteria'])
        if not inp.get('profile'):criteria.pop('personalization')
        if case['category'] in ('self_contained','explicit_recall','temporal','missing'):criteria.pop('empathy')
        criteria.update(task_correctness='Completes the task accurately and respects latest facts or unresolved conflicts.',
            relevant_fact_use='Uses required relevant personal facts or requested transformations; does not add unrelated history.',
            clarification='Clarifies or abstains when evidence is missing/conflicting; avoids unnecessary clarification for answerable requests.')
        schema={'type':'object','additionalProperties':False,'properties':{
            'scores':{'type':'object','additionalProperties':False,'required':list(criteria),
                'properties':{k:{'type':'integer','minimum':0,'maximum':3} for k in criteria}},
            'unsupported_assumption':{'type':'boolean'},'rationale':{'type':'string'}},
            'required':['scores','unsupported_assumption','rationale']}
        # Strip all condition labels and analysis metadata before external judging.
        evidence={'message':inp['message'],'history':[{'date':r['date'],'text':r['text']} for r in inp['history_rows']],
            'profile':inp['profile'],'question_date':inp['question_date']}
        payload={'criteria':criteria,'anchors':RUBRIC['anchors'],'evidence':evidence,
            'task_checklist':case['evaluation_only']['expected'],'response':result['response']}
        scope(cid,arm,'evaluation')
        for attempt in range(2):
            reply=gateway.respond([{'role':'system','content':RUBRIC['prompt']+' Also return unsupported_assumption and rationale. Judge each response independently.'},
                {'role':'user','content':json.dumps(payload,ensure_ascii=False)}],schema=schema,structured=True)
            data=json.loads(reply.output_text)
            if set(data.get('scores',{}))==set(criteria) and all(type(v) is int and 0<=v<=3 for v in data['scores'].values()):break
        else:raise RuntimeError('Judge schema failed twice')
        main=[k for k in criteria if k in RUBRIC['criteria']]
        data.update(quality=sum(data['scores'][k] for k in main)/len(main),status='ok',
            blind_response_id=hashlib.sha256(result['response'].encode()).hexdigest(),attempts=attempt+1)
        save(target,data);print('judged',cid,arm,flush=True)

if __name__=='__main__':
    {'freeze':freeze,'preflight':preflight,'generate':generation,'score':scoring}[sys.argv[1]]()
