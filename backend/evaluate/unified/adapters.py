"""SoulMate runtime adapters; configuration changes are confined to dependency injection."""
import asyncio
import json
import sys
import uuid
import time
from pathlib import Path
from types import SimpleNamespace

BACKEND=Path(__file__).resolve().parents[2]
if str(BACKEND) not in sys.path:
    sys.path.insert(0,str(BACKEND))

CONFIGURATIONS = [
    {'id':'baseline','memory':False,'profile':False,'rag':False,'routing':'fixed'},
    {'id':'rag_only','memory':False,'profile':False,'rag':True,'routing':'fixed'},
    {'id':'rag_memory','memory':True,'profile':False,'rag':True,'routing':'fixed'},
    {'id':'rag_ocean','memory':False,'profile':True,'rag':True,'routing':'fixed'},
    {'id':'agentic','memory':True,'profile':True,'rag':True,'routing':'runtime_default'},
    {'id':'full_pipeline','memory':True,'profile':True,'rag':True,'routing':'fixed'},
    *[{'id':name,'memory':True,'profile':False,'rag':True,'routing':'fixed','retriever':method}
      for name,method in [('recent_history','recent_matched'),('original_graphmemory','graph_v1_matched'),
                          ('bm25','bm25'),('hybrid_retrieval','hybrid'),('adaptive_listwise','adaptive')]],
]
for _config in CONFIGURATIONS:
    _config['comparison_mode']='budget_matched'
    _config['selected_memory_token_budget']=1200
CONFIGURATIONS += [dict(c,id='native_'+c['id'],comparison_mode='native',selected_memory_token_budget=None)
                   for c in list(CONFIGURATIONS) if c['id'] in ('recent_history','original_graphmemory','bm25')]


class NativeControl:
    """Existing control ordering with its native ten-record limit and no extra packing."""
    def __init__(self,method,emotion='neutral'):self.method,self.emotion=method,emotion

    def select(self,query,records,*,question_date,token_budget,limit):
        if self.method=='recent_matched':
            chosen=sorted(records,key=lambda r:r['time'])[-10:]
        elif self.method=='graph_v1_matched':
            from run_cloud_evidence_b2 import graphmemory_v1_ids
            turns=[{'record_id':r['record_id'],'timestamp':r['time'],'user_input':r['input'],
                    'assistant_response':r['response']} for r in records]
            ids=set(graphmemory_v1_ids(query,turns,self.emotion))
            chosen=sorted((r for r in records if r['record_id'] in ids),key=lambda r:r['time'])
        else:
            from agent.listwise_memory_v3 import lexical_order
            docs=['User: '+(r.get('input') or '')+'\nAssistant: '+(r.get('response') or '') for r in records]
            chosen=[records[i] for i in lexical_order(query,docs,records)[:10]]
        return chosen,{'status':'native_'+self.method,'native_record_limit':10,'extra_token_packing':False}


def history_records(history):
    """Replay user/assistant pairs as native GraphMemory turns, retaining orphans."""
    from datetime import datetime,timezone
    sessions=history if any('turns' in item for item in history) else [{'turns':history}]
    result=[]
    for session in sessions:
        stamp=datetime.fromisoformat(session['date']).replace(tzinfo=timezone.utc).timestamp() if session.get('date') else None
        pending=None
        def add(user,assistant):
            result.append({'user':user,'assistant':assistant,'session_id':session.get('session_id',''),
                           'timestamp':stamp})
        for turn in session['turns']:
            role=turn.get('role',turn.get('speaker'));text=turn.get('content',turn.get('text',''))
            if not text.strip():continue
            if role=='user':
                if pending is not None:add(pending,'')
                pending=text
            elif role=='assistant':
                add(pending or '',text);pending=None
            else:raise ValueError('Unknown conversation role')
        if pending is not None:add(pending,'')
    return result


class ConfiguredRouter:
    RAG_RELEVANCE_FLOOR = .55
    def __init__(self,config):
        from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
        from agent.evidence_router_v3 import EvidenceContextRouterV3
        self.base=(EvidenceContextRouterV3 if config['routing']=='evidence' else FixedFullContextRouterV3)()
        self.config=config

    def decide(self,query,memory,profile=None,**kwargs):
        from dataclasses import replace
        result=self.base.decide(query,memory if self.config['memory'] else '',
                              profile if self.config['profile'] else {},**kwargs)
        return replace(result,rag=result.rag and self.config['rag'])


class SoulMateAdapter:
    def __init__(self, system, gateway, seed=None, cleanup=None):
        self.system,self.gateway,self.seed,self.cleanup=system,gateway,seed,cleanup
        self.embedding_cache={}

    def __call__(self,inputs,config):
        from soulmate_runtime.runtime import Runtime, usage_scope
        from .provider import MeteredClient
        uid='unified_'+uuid.uuid4().hex
        original_client=self.gateway.client
        meter=MeteredClient(original_client,self.embedding_cache)
        self.gateway.client=meter
        started=time.perf_counter();indexing_seconds=0.
        try:
            with usage_scope() as events:
                perception=getattr(self.system,'perception',None)
                emotion=perception.detect_emotion(inputs['message'])['emotion'] if perception else 'neutral'
                proxy=SimpleNamespace(knowledge=self.system.knowledge,
                    memory=self.system.memory if config['memory'] or config['profile'] else None,
                    safety=self.system.safety)
                runtime=Runtime(proxy,self.gateway)
                runtime.engine.audit_selection=True
                safety=runtime.safety.classify(inputs['message'],json.dumps(inputs.get('history',[]),ensure_ascii=False))
                mapping={}
                if self.seed and not safety.restricted:
                    seed_input={'history':inputs.get('history',[]) if config['memory'] else [],
                                'profile':inputs.get('profile') if config['profile'] else None}
                    tick=time.perf_counter();meter.stage_override='offline_indexing'
                    mapping=self.seed(uid,seed_input) or {}
                    indexing_seconds=time.perf_counter()-tick;meter.stage_override=None
                if config['routing']!='runtime_default':
                    runtime.engine.router=ConfiguredRouter(config)
                method=config.get('retriever','adaptive')
                if method=='hybrid':
                    runtime.engine.memory_selector=None
                elif method!='adaptive':
                    from soulmate_runtime.experiments.memory import Control
                    runtime.engine.memory_selector=NativeControl(method,emotion) if config.get('comparison_mode')=='native' else Control(method,emotion)
                response,route,state=asyncio.run(runtime.process_brain_agentic(
                    inputs['message'],uid,emotion,save_ai_response=False,persist_turn=False,
                    recent_history=json.dumps(inputs.get('history',[]),ensure_ascii=False),
                    precomputed_safety=safety,
                    capture_evaluation_context=True,
                    question_date=inputs.get('question_date')))
            for event in events:
                if event['kind'].endswith('error'):
                    raise RuntimeError('Runtime provider failure; no successful sample recorded')
            from agent.context_evidence_v3 import token_count
            evidence=state.get('evaluation_context',{}).get('intermediate_evidence',{})
            injected='\n'.join(str(v.get(key,'')) for v,key in
                ((evidence.get('knowledge',{}),'retrieved_examples'),(evidence.get('memory',{}),'selected_evidence'),
                 (evidence.get('personalization',{}),'guidance')))
            selected=[name for name,enabled in (('memory',route.get('use_memory')),
                      ('personalization',route.get('use_ocean')),('retrieval',route.get('rag_examples_injected'))) if enabled]
            return {'response':response,'calls':[c for c in meter.calls if c['stage']!='offline_indexing'],
                    'indexing_calls':[c for c in meter.calls if c['stage']=='offline_indexing'],
                    'indexing_seconds':indexing_seconds,'runtime_elapsed_seconds':time.perf_counter()-started-indexing_seconds,
                    'context_usage':{'injected_context_tokens':token_count(injected),
                        'selected_memory_tokens':route.get('operational_metrics',{}).get('selected_memory_tokens',0),
                        'tokenizer':'runtime gpt-4o-mini encoding, logical context measure; not Luna billed tokens',
                        'rag_retrieval_operations':int(route.get('rag_retrieval_active',False))},
                    'trace':{'route':route,'safety':state,'emotion':emotion,
                    'offline_embedding_cache_hits':meter.index_cache_hits,
                    'selected_capabilities':selected,'safety_restricted':safety.restricted,
                    'retrieval_active':bool(route.get('rag_retrieval_active')),
                    'examples_injected':bool(route.get('rag_examples_injected')),
                    'unsupported_profile_preferences':bool((inputs.get('profile') or {}).get('preferences')),
                    'retrieved_session_ids':sorted({mapping[r] for r in route.get('operational_metrics',{}).get('selected_record_ids',[]) if r in mapping}),
                    'configuration':config,'history_available':bool(inputs.get('history')),
                    'profile_available':bool(inputs.get('profile'))}}
        except Exception as error:
            error.calls=meter.calls
            raise
        finally:
            self.gateway.client=original_client
            if self.cleanup: self.cleanup(uid)


def production_adapter(knowledge_path):
    from soulmate_runtime.runtime import make_gateway
    from soulmate_runtime.experiments.common import setup_env,knowledge,local_memory,system
    setup_env()
    gateway=make_gateway()
    gateway.client=gateway.client.with_options(max_retries=0)
    memory=local_memory()
    base=system(knowledge(gateway,Path(knowledge_path)),memory)
    from agent.perception import PerceptionAgent
    base.perception=PerceptionAgent()

    def seed(uid,inputs):
        from soulmate_runtime.experiments.common import seed as seed_pairs
        records=history_records(inputs.get('history',[]))
        pairs=[(r['user'],r['assistant']) for r in records]
        session_ids=[r['session_id'] for r in records]
        profile=inputs.get('profile') or {}
        traits=profile.get('traits',profile)
        supported_traits={k:v for k,v in traits.items() if k in ('openness','conscientiousness','extraversion','agreeableness','neuroticism') and type(v) in (int,float) and 0<=v<=1}
        mapping=seed_pairs(memory,uid,pairs,gateway,supported_traits or None)
        # Preserve source dates for temporal retrieval, rather than synthetic seed ordering.
        dates=[r['timestamp']+i*.001 for i,r in enumerate(records) if r['timestamp'] is not None]
        if dates:
            if len(dates)!=len(pairs): raise ValueError('Incomplete session dates')
            with memory.driver.session() as session:
                session.run('MATCH (u:User {id:$uid})-[:HAS_TURN]->(t:Turn) WITH t ORDER BY t.timestamp WITH collect(t) AS ts UNWIND range(0,size(ts)-1) AS i WITH ts[i] AS t, i SET t.timestamp=$dates[i]',uid=uid,dates=dates).consume()
        return {record_id:session_ids[index] for record_id,index in mapping.items() if session_ids[index]}

    def cleanup(uid):
        if not uid.startswith('unified_'): raise ValueError('Invalid evaluation owner')
        with memory.driver.session() as session:
            session.run('MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn) WITH u, collect(t) AS ts FOREACH (t IN ts | DETACH DELETE t) DETACH DELETE u',uid=uid).consume()
    return SoulMateAdapter(base,gateway,seed,cleanup)
