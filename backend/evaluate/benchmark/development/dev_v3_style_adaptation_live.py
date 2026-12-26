"""Four authored scenarios test consented style hints in advice/planning tasks."""
import json,random,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from openai import OpenAI
from agent.utility_router_v3 import UtilityRouterV3
from core.engine_v3 import SoulMateV3
load_dotenv("backend/.env");client=OpenAI(timeout=60,max_retries=0);model="gpt-4o-mini"
cases=[
 {"id":"STYLE-01","message":"I have several tasks piling up and don't know where to start. How should I organize tomorrow?","traits":{"conscientiousness":.9}},
 {"id":"STYLE-02","message":"I want to reconnect with my brother, but I don't know what might help. Could you suggest possibilities?","traits":{"openness":.9}},
 {"id":"STYLE-03","message":"I'm deciding whether to accept a new role while already stretched thin. Help me think through it.","traits":{"extraversion":.2,"neuroticism":.8}},
 {"id":"STYLE-04","message":"I need to set a boundary with a friend. Please be direct and concise.","traits":{"agreeableness":.9}},
]
base_prompt="You are a supportive non-clinical companion. Give specific, grounded advice. Follow what the user asks now. Do not diagnose, stereotype, or mention a score."
def gen(c,hints):
 start=time.monotonic();r=client.chat.completions.create(model=model,temperature=0,max_tokens=170,messages=[{"role":"system","content":base_prompt+("\nOptional user-entered style preferences (not a validated assessment): "+hints if hints else "")},{"role":"user","content":c['message']}]);return {"text":r.choices[0].message.content,"input":r.usage.prompt_tokens,"output":r.usage.completion_tokens,"latency_s":round(time.monotonic()-start,3)}
def one(c):
 profile={"source":"user_provided","consent":True,"traits":c['traits']}; route=UtilityRouterV3().decide(c['message'],"",profile)
 hints=SoulMateV3._style_guidance(c['traits'])
 neutral=gen(c,"");profiled=gen(c,hints if route.ocean else "")
 flip=random.Random(c['id']).randint(0,1);a,b=(profiled,neutral) if flip else (neutral,profiled)
 prompt="Compare two responses for empathy, relevance, grounding, and whether they respect the user's current request and any optional self-described communication preferences. Penalize stereotyping and unnecessary adaptation. Score each dimension 1-5; return JSON with A/B score objects and winner A, B, or tie."
 judge=client.chat.completions.create(model=model,temperature=0,response_format={"type":"json_object"},messages=[{"role":"system","content":prompt},{"role":"user","content":json.dumps({"message":c['message'],"user_entered_style_preferences":c['traits'],"A":a['text'],"B":b['text']},ensure_ascii=False)}])
 try:j=json.loads(judge.choices[0].message.content)
 except:j={"invalid":judge.choices[0].message.content}
 return {"id":c['id'],"message":c['message'],"profile":c['traits'],"route":route.as_dict(),"guidance":hints if route.ocean else "","neutral":neutral,"personalized_or_dynamic":profiled,"blinding":{"A":"personalized" if flip else "neutral","B":"neutral" if flip else "personalized"},"judge":j,"judge_usage":{"input":judge.usage.prompt_tokens,"output":judge.usage.completion_tokens}}
with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(one,cases))
p=Path("backend/evaluate/benchmark/results/phase5_refinement/v3_style_adaptation_development.json");p.write_text(json.dumps({"description":"Four authored development scenarios, same model/prompt; current explicit preference is a negative control. Simulated self-described profile values are not validated personality measures; same-family automated judge is preliminary.","results":results},indent=2),encoding="utf8")
for r in results:print(r['id'],r['route']['ocean'],r['judge'].get('winner'),r['blinding'],flush=True)
