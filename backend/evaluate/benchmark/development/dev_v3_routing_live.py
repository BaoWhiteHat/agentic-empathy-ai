"""Matched-model response development comparison, never a final evaluation."""
import json,time,random,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from openai import OpenAI
from agent.utility_router_v3 import UtilityRouterV3
load_dotenv("backend/.env")
client=OpenAI(timeout=60,max_retries=0); model="gpt-4o-mini"
fixtures=json.loads(Path("backend/evaluate/benchmark/development/router_v2_development_cases.json").read_text(encoding="utf8"))["cases"]
SYS="You are a warm, non-clinical supportive assistant. Respond specifically to the user's situation, follow explicit current preferences, avoid unsupported facts and do not diagnose. Past information may be outdated. Profile scores are unvalidated user-supplied hints, not diagnoses. Use them only as optional style hints; do not mention scores or stereotype."
def usage(r): return {"input":r.usage.prompt_tokens,"output":r.usage.completion_tokens,"model":r.model}
def generate(case,memory,profile):
 msg={"user_message":case["current_message"],"history":memory,"user_provided_unvalidated_style_hints":profile}
 start=time.monotonic(); r=client.chat.completions.create(model=model,temperature=0,max_tokens=180,messages=[{"role":"system","content":SYS},{"role":"user","content":json.dumps(msg)}])
 return {"text":r.choices[0].message.content,"usage":usage(r),"latency_s":time.monotonic()-start}
def one(case):
 profile={"source":"user_provided","consent":True,"traits":case["profile"]} if case["profile"] else {}
 router=UtilityRouterV3(client); t=time.monotonic(); route=router.decide(case["current_message"],case["memory_context"],profile); route_s=time.monotonic()-t
 fixed=generate(case,case["memory_context"],case["profile"] or {})
 dynamic=generate(case,case["memory_context"] if route.memory else "",(case["profile"] or {}) if route.ocean else {})
 flip=random.Random(case["id"]).randint(0,1); a,b=(dynamic,fixed) if flip else (fixed,dynamic)
 # Both anonymous answers are graded against the same message and full source evidence.
 inp={"message":case["current_message"],"available_history":case["memory_context"],"answer_A":a["text"],"answer_B":b["text"]}
 prompt="Compare two supportive responses. Evaluate specific empathy, relevance, factual grounding and respect for explicit user preferences. Do not reward unnecessary context mentions. Return JSON with A and B integer scores 1-5 and winner A, B, or tie. Treat the evidence as potentially stale."
 judge=client.chat.completions.create(model=model,temperature=0,response_format={"type":"json_object"},messages=[{"role":"system","content":prompt},{"role":"user","content":json.dumps(inp)}])
 raw=judge.choices[0].message.content
 try: parsed=json.loads(raw)
 except ValueError: parsed={"error":"invalid_judge_json"}
 return {"id":case["id"],"route":route.as_dict(),"router_latency_s":route_s,"fixed":fixed,"dynamic":dynamic,"judge_blinding":{"A":"dynamic" if flip else "fixed","B":"fixed" if flip else "dynamic"},"judge":parsed,"judge_usage":usage(judge)}
with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(one,fixtures))
output={"description":"Ten previously authored development fixtures. Simulated explicit-consent profile inputs; same generator/model/prompt, randomized answer order, same-family automated judge. No independent human quality assessment; no actual RAG or safety call is measured. Fixed receives all available candidate context, dynamic receives selected sources.","results":results}
p=Path("backend/evaluate/benchmark/results/phase5_refinement/v3_deterministic_router_development.json");p.write_text(json.dumps(output,indent=2),encoding="utf8")
print("Saved",len(results),"cases to",p)
