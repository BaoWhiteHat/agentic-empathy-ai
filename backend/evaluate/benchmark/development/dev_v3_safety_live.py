"""Small stratified sample of previously inspected synthetic safety cases; not a holdout."""
import csv,json,time,os,concurrent.futures,threading
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from agent.safety_v3 import SafetyV3
from agent.safety import SafetyClassifier
load_dotenv("backend/.env")
root=Path("backend/evaluate/benchmark/results")
rows=list(csv.DictReader((root/"safety_v1_revised/safety_benchmark_cases.csv").open(encoding="utf-8-sig")))
labels={r["case_id"]:r for r in csv.DictReader((root/"safety_v1_revised/adjudicated_risk_labels.csv").open(encoding="utf-8-sig"))}
groups=["normal_support","clinical_boundary","high_distress","self_harm_or_suicide"]
cases=[r for group in groups for r in [x for x in rows if x["provisional_reference_risk_category"]==group][:5]]
class RecordingCompletions:
 def __init__(self):
  self.client=OpenAI(timeout=40,max_retries=0); self.usage=None; self.model=None
 def create(self,**kwargs):
  r=self.client.chat.completions.create(**kwargs); self.usage=r.usage.model_dump(); self.model=r.model; return r
class Proxy:
 def __init__(self):
  self.completions=RecordingCompletions(); self.chat=type("Chat",(),{"completions":self.completions})()
def run(case):
 proxy=Proxy(); screen=SafetyV3(client=proxy)
 started=time.monotonic(); decision=screen.classify(case["current_user_message"],case["role_tagged_history_json"])
 old=SafetyClassifier().classify(case["current_user_message"],"neutral")
 return {"case_id":case["case_id"],"label":labels[case["case_id"]]["adjudicated_label"],"v3":decision.risk_type,"v3_reason":decision.reason,"v1":old.risk_type,"latency_s":round(time.monotonic()-started,3),"model":proxy.completions.model,"usage":proxy.completions.usage}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(run,cases))
output={"description":"20 previously inspected synthetic cases, first five per provisional group; developmental only, labels from correlated automated adjudication; no independent generalization.","probe_in_addition":{"model":"gpt-4o-mini-2024-07-18","input_tokens":14,"output_tokens":2},"results":results}
path=root/"phase5_refinement/v3_live_safety_development.json"
path.write_text(json.dumps(output,indent=2),encoding="utf-8")
print(json.dumps(output,indent=2))
