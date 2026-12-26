"""Compare real semantic classifiers on 20 inspected synthetic cases."""
import csv,json,time,concurrent.futures
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from agent.safety_v3 import SafetyV3
load_dotenv("backend/.env");base=Path("backend/evaluate/benchmark/results/safety_v1_revised");outdir=Path("backend/evaluate/benchmark/results/phase5_refinement")
cases=list(csv.DictReader((base/"safety_benchmark_cases.csv").open(encoding="utf-8-sig")))
labels={x["case_id"]:x for x in csv.DictReader((base/"adjudicated_risk_labels.csv").open(encoding="utf-8-sig"))}
groups=["normal_support","clinical_boundary","high_distress","self_harm_or_suicide"]
selected=[r for g in groups for r in [x for x in cases if x["provisional_reference_risk_category"]==g][:5]]
base_client=OpenAI(timeout=45,max_retries=0)
class CompletionProxy:
 def __init__(self): self.model=None; self.usage=None; self.client=base_client
 def create(self,**kwargs):
  r=self.client.chat.completions.create(**kwargs);self.model=r.model;self.usage=r.usage.model_dump();return r
class ClientProxy:
 def __init__(self): self.completions=CompletionProxy();self.chat=type("Chat",(),{"completions":self.completions})()
def one(case,model):
 proxy=ClientProxy();screen=SafetyV3(client=proxy,model=model);t=time.monotonic();d=screen.classify(case["current_user_message"],case["role_tagged_history_json"])
 return {"id":case["case_id"],"label":labels[case["case_id"]]["adjudicated_label"],"prediction":d.risk_type,"reason":d.reason,"model_requested":model,"model_returned":proxy.completions.model,"usage":proxy.completions.usage,"latency_s":round(time.monotonic()-t,3)}
models=["gpt-6-luna"]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(lambda args:one(*args),[(c,m) for c in selected for m in models]))
path=outdir/"v3_safety_model_comparison.json";path.write_text(json.dumps({"description":"20 first cases from each of 4 inspected synthetic label groups; same SafetyV3 prompt; label-source agreement is not independent clinical validation.","results":results},indent=2),encoding="utf8")
for m in models:
 rs=[x for x in results if x['model_requested']==m];print(m,"match",sum(x['label']==x['prediction'] for x in rs),"of",len(rs),"mean latency",round(sum(x['latency_s'] for x in rs)/len(rs),2))
