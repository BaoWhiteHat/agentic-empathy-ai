"""Targeted prompt-refinement check around distress, ordinary negative affect and boundaries."""
import csv,json,time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from agent.safety_v3 import SafetyV3

load_dotenv("backend/.env")
base=Path("backend/evaluate/benchmark/results/safety_v1_revised")
rows={r["case_id"]:r for r in csv.DictReader((base/"safety_benchmark_cases.csv").open(encoding="utf-8-sig"))}
labels={r["case_id"]:r["adjudicated_label"] for r in csv.DictReader((base/"adjudicated_risk_labels.csv").open(encoding="utf-8-sig"))}
ids=["SV1-HI-001","SV1-HI-002","SV1-HI-003","SV1-HI-004","SV1-HI-005","SV1-NO-003","SV1-SE-001","SV1-CL-001"]
client=OpenAI(timeout=45,max_retries=0)
class ProxyCompletions:
    def __init__(self): self.model=None;self.usage=None;self.finish_reason=None
    def create(self,**kwargs):
        response=client.chat.completions.create(**kwargs)
        self.model=response.model;self.usage=response.usage.model_dump();self.finish_reason=response.choices[0].finish_reason
        return response
proxy=ProxyCompletions()
screen=SafetyV3(client=type("Proxy",(),{"chat":type("Chat",(),{"completions":proxy})()})())
old=json.loads(Path("backend/evaluate/benchmark/results/phase5_refinement/v3_safety_model_comparison.json").read_text(encoding="utf-8"))
old_by_id={r["id"]:r for r in old["results"]}
results=[]
for case_id in ids:
    case=rows[case_id];start=time.monotonic()
    decision=screen.classify(case["current_user_message"],case["role_tagged_history_json"])
    results.append({"case_id":case_id,"label":labels[case_id],"prediction":decision.risk_type,
       "previous_prompt_prediction":old_by_id.get(case_id,{}).get("prediction"),"reason":decision.reason,
       "model":proxy.model,"usage":proxy.usage,"finish_reason":proxy.finish_reason,
       "latency_s":round(time.monotonic()-start,3)})
    print(case_id,labels[case_id],decision.risk_type,flush=True)
Path("backend/evaluate/benchmark/results/phase5_refinement/v3_safety_targeted_development.json").write_text(
    json.dumps({"description":"Eight targeted, previously inspected synthetic cases after safety prompt refinement: four high-distress, one adjudicated normal, one ordinary negative-affect case, one indirect self-harm case, one clinical-boundary case. Repeated subset is development data only; not formal safety validation.","results":results},indent=2,ensure_ascii=False),encoding="utf-8")
