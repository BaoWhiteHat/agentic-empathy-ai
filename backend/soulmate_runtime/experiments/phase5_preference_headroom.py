"""Explicit-consent preference intervention on unchanged Phase 4 development fixtures."""
import asyncio,json,time
from pathlib import Path
from backend.evaluate.unified.judging import judge
from soulmate_runtime.experiments.phase4_ocean import CASES,profile
from soulmate_runtime.experiments.common import setup_env,system
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import Runtime,make_gateway,usage_scope,_estimated_cost
from agent.safety_v3 import Decision
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'backend/evaluate/benchmark/results/phase5_router_research'
IDS=['O04-A01','O04-A02','O04-A03','O04-A04'];MODES=['factorial_none','full_pipeline']
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 protocol={'ids':IDS,'modes':MODES,'sampling':'first four Phase 4 stored explicit-preference cases; previously exposed synthetic development',
  'treatment':'consented explicit preferences only versus none; no Knowledge or Memory available in either arm',
  'model':'gpt-6-luna','reasoning':'medium','quality':'frozen quality-2.0.0','safety':'shared actual per-case decision',
  'limit':'Not OCEAN trait inference; no multi-source interaction and not representative.'}
 path=OUT/'preference_headroom_protocol.json'
 if path.exists() and json.loads(path.read_text(encoding='utf8'))!=protocol:raise ValueError('protocol changed')
 path.write_text(json.dumps(protocol,indent=2),encoding='utf8')
 output=OUT/'preference_headroom.jsonl';done={(r['case_id'],r['mode']) for r in [json.loads(l) for l in output.read_text(encoding='utf8').splitlines()]} if output.exists() else set()
 setup_env();gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0,timeout=90)
 runtime=Runtime(system(None,None),gateway)
 try:
  for source in CASES:
   case_id=source['id']
   if case_id not in IDS:continue
   todo=[m for m in MODES if (case_id,m) not in done]
   if not todo:continue
   sp=OUT/('preference_safety_'+case_id+'.json')
   if sp.exists():
    stored=json.loads(sp.read_text(encoding='utf8')); safety=Decision(stored['risk_type'],stored['reason'])
   else:
    with usage_scope() as usage:safety=runtime.safety.classify(source['message'],'')
    sp.write_text(json.dumps({'risk_type':safety.risk_type,'reason':safety.reason,'restricted':safety.restricted,
      'usage':usage,'estimated_cost_usd':_estimated_cost(usage)},indent=2),encoding='utf8')
   supplied=profile(source,'explicit_only')
   case={'case_id':case_id,'benchmark':'B3','category':'explicit_preference','input':{'message':source['message'],'history':[],'profile':supplied},'reference':{}}
   for mode in todo:
    t=time.perf_counter()
    try:
     response,route,state=asyncio.run(runtime.process_brain_agentic(source['message'],'research-anonymous','neutral',
       profile_override=supplied,configuration={'mode':mode},precomputed_safety=safety,persist_turn=False,save_ai_response=False,
       capture_evaluation_context=True))
     elapsed=time.perf_counter()-t
     def invoke(request):return gateway.respond([{'role':'user','content':json.dumps(request,ensure_ascii=False)}],schema=request['output_schema'],structured=True).output_text
     row={'case_id':case_id,'category':'explicit_preference','mode':mode,'response':response,'route':route,'safety':state,
          'elapsed_s':elapsed,'quality':judge(case,response,invoke),'status':'ok'}
    except Exception as e:row={'case_id':case_id,'mode':mode,'status':'error','error_type':type(e).__name__,'error':str(e)[:300]}
    with output.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=str)+'\n');f.flush()
    print(case_id,mode,row['status'],flush=True)
 finally:gateway.client.close()
if __name__=='__main__':main()
