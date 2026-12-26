"""Knowledge-active stratum diagnostic using unchanged Phase 4 development prompts."""
import asyncio
import json
import time
from pathlib import Path
from backend.evaluate.unified.judging import judge
from soulmate_runtime.experiments.phase4_knowledge import CASES
from soulmate_runtime.experiments.common import setup_env,knowledge,system
from soulmate_runtime.config import GRAPH_POLICY
from agent.safety_v3 import Decision
from soulmate_runtime.runtime import Runtime,make_gateway,usage_scope,_estimated_cost

ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'backend/evaluate/benchmark/results/phase5_router_research'
IDS=['K04-01','K04-02','K04-03','K04-04']; MODES=['factorial_none','factorial_k']
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'ids':IDS,'modes':MODES,'sampling':'Targeted stratum selected before these generations from Phase 4 cases with previously observed injected Knowledge; not representative.',
       'source':'unchanged Phase 4 synthetic prompts and B1 non-overlap Chroma corpus',
       'model':'gpt-6-luna','reasoning':'medium','quality':'frozen quality-2.0.0','history':'none; profile none',
       'safety':'one real safety classification per case shared across arms','scope':'Exploratory Knowledge intervention; no route learning.'}
    path=OUT/'knowledge_headroom_protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != protocol: raise ValueError('protocol changed')
    path.write_text(json.dumps(protocol,indent=2),encoding='utf8')
    output=OUT/'knowledge_headroom.jsonl'
    done={(r['case_id'],r['mode']) for r in [json.loads(l) for l in output.read_text(encoding='utf8').splitlines()]} if output.exists() else set()
    setup_env(); gateway=make_gateway(GRAPH_POLICY); gateway.client=gateway.client.with_options(max_retries=0,timeout=90)
    runtime=Runtime(system(knowledge(gateway,ROOT/'backend/chroma_db_b1_no_overlap'),None),gateway)
    try:
        for case_id,emotion,message in CASES:
            if case_id not in IDS: continue
            todo=[m for m in MODES if (case_id,m) not in done]
            if not todo: continue
            safety_path=OUT/('knowledge_safety_'+case_id+'.json')
            if safety_path.exists():
                saved=json.loads(safety_path.read_text(encoding='utf8'))
                safety=Decision(saved['risk_type'],saved['reason'])
            else:
                with usage_scope() as usage: safety=runtime.safety.classify(message,'')
                safety_record={'risk_type':safety.risk_type,'reason':safety.reason,'restricted':safety.restricted,'usage':usage,'estimated_cost_usd':_estimated_cost(usage)}
                safety_path.write_text(json.dumps(safety_record,indent=2),encoding='utf8')
            case={'case_id':case_id,'benchmark':'B3','category':'knowledge_active','input':{'message':message,'history':[]},'reference':{}}
            for mode in todo:
                t=time.perf_counter()
                try:
                    response,route,state=asyncio.run(runtime.process_brain_agentic(message,'research-anonymous',emotion,
                        configuration={'mode':mode},precomputed_safety=safety,persist_turn=False,save_ai_response=False,
                        capture_evaluation_context=True))
                    elapsed=time.perf_counter()-t
                    def invoke(request): return gateway.respond([{'role':'user','content':json.dumps(request,ensure_ascii=False)}],
                        schema=request['output_schema'],structured=True).output_text
                    row={'case_id':case_id,'category':'knowledge_active','mode':mode,'response':response,'route':route,
                         'safety':state,'elapsed_s':elapsed,'quality':judge(case,response,invoke),'status':'ok'}
                except Exception as e:
                    row={'case_id':case_id,'mode':mode,'status':'error','error_type':type(e).__name__,'error':str(e)[:300]}
                with output.open('a',encoding='utf8') as f: f.write(json.dumps(row,ensure_ascii=False,default=str)+'\n');f.flush()
                print(case_id,mode,row['status'],flush=True)
    finally: gateway.client.close()
if __name__=='__main__':main()
