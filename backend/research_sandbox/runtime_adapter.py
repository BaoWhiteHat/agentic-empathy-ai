"""Thin data-only bridge from prepared Phase 1 packages to the existing runtime."""
import asyncio, json, os, sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
BACKEND=ROOT/'backend'
sys.path.insert(0,str(BACKEND))
from dotenv import load_dotenv
from neo4j import GraphDatabase

DB='phase1-research-sandbox'
class DatabaseScopedDriver:
    def __init__(self,driver,database=DB):self._driver,self.database=driver,database
    def session(self,*args,**kwargs):
        kwargs.pop('database',None)
        return self._driver.session(*args,database=self.database,**kwargs)
    def close(self):self._driver.close()

def run_smoke(case_id='P1-007',mode='retrieval_pool',noise=.7,level='long'):
    """One existing-runtime access check. Does not score or compare configurations."""
    load_dotenv(BACKEND/'.env',override=False)
    from backend.research_sandbox.sandbox import inject
    from soulmate_runtime.runtime import Runtime,make_gateway,usage_scope
    from soulmate_runtime.experiments.common import setup_env
    from agent.knowledge import KnowledgeAgent
    from agent.memory import GraphMemory
    from agent.safety import SafetyGuardrail
    setup_env(); package=inject(case_id,noise,level,mode=mode); data=package['case_input']
    gateway=make_gateway(); uri=os.getenv('NEO4J_URI','bolt://localhost:7687')
    neo=GraphDatabase.driver(uri,auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD']))
    memory=GraphMemory(uri,(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD']))
    memory.driver.close(); memory.driver=DatabaseScopedDriver(neo)
    knowledge=KnowledgeAgent(db_path=str(ROOT/'backend/research_sandbox/index/chroma_research'),reset_db=False)
    knowledge.embedding_model=SimpleNamespace(embed_query=lambda text:gateway.embeddings.create(model='text-embedding-3-small',input=text).data[0].embedding)
    base=SimpleNamespace(knowledge=knowledge,memory=memory,safety=SafetyGuardrail())
    usermap=json.loads((ROOT/'backend/research_sandbox/user_map.json').read_text(encoding='utf8'))
    profile=json.loads((ROOT/'backend/research_sandbox/data/processed/condition_fixtures.json').read_text(encoding='utf8'))
    case=next(c for c in profile if c['case_id']==case_id); uid=usermap[case['user_id']]
    runtime=Runtime(base,gateway)
    try:
      with usage_scope() as calls:
        response,route,state=asyncio.run(runtime.process_brain_agentic(data['message'],uid,'neutral',save_ai_response=False,persist_turn=False,
          recent_history=json.dumps(data['history'],ensure_ascii=False),capture_evaluation_context=True))
      with neo.session(database=DB) as session:
        turns=session.run('MATCH (u:ResearchSandboxUser {id:$uid})-[:HAS_TURN]->(t:Turn) RETURN count(t) AS n',uid=uid).single()['n']
      evidence=state.get('evaluation_context',{}).get('intermediate_evidence',{})
      return {'case_id':case_id,'mode':mode,'runtime_version':route.get('runtime_version'),'response_length':len(response or ''),
       'safety_restricted':bool(route.get('safety_restricted',False)),'memory_turns_available':turns,
       'retrieval_active':bool(route.get('rag_retrieval_active')),'examples_injected':bool(route.get('rag_examples_injected')),
       'memory_selected':bool(route.get('use_memory')),'profile_selected':bool(route.get('use_ocean')),
       'context_tokens':package['condition']['realized_context_tokens'],'condition':package['condition'],
       'provider_calls':len(calls),'stored_response':False,'benchmark_scored':False}
    finally:
      memory.close();gateway.client.close()
