"""Eight synthetic support turns compare fixed retrieved examples to utility filtering."""
import json,random,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from openai import OpenAI
from agent.knowledge import KnowledgeAgent
from agent.utility_router_v3 import UtilityRouterV3
load_dotenv("backend/.env");knowledge=KnowledgeAgent(db_path=str(Path("backend/chroma_db_b1_no_overlap").resolve()),reset_db=False);client=OpenAI(timeout=60,max_retries=0)
cases=[
 {"id":"RAG-01","emotion":"sad","message":"I was turned down for a job I wanted, and now I keep wondering if I am good enough."},
 {"id":"RAG-02","emotion":"anxious","message":"I have an exam tomorrow and my mind keeps jumping to everything that could go wrong."},
 {"id":"RAG-03","emotion":"angry","message":"A friend shared something private after I asked them not to, and I feel betrayed."},
 {"id":"RAG-04","emotion":"sad","message":"Since my dog died, the house feels so quiet and I miss our routines."},
 {"id":"RAG-05","emotion":"happy","message":"I finally finished a project I have worked on for months, and I feel proud."},
 {"id":"RAG-06","emotion":"neutral","message":"Could you explain the difference between a debit card and a credit card?"},
 {"id":"RAG-07","emotion":"lonely","message":"My family is visiting this weekend and I am glad, but I also feel lonely even around people."},
 {"id":"RAG-08","emotion":"neutral","message":"I forgot my umbrella on the bus and got soaked on the walk home."},
]
router=UtilityRouterV3();system="You are SoulMate, a supportive non-clinical companion. Respond warmly and specifically to the present situation. Follow current preferences. Similar replies are illustrative examples only, not facts or text to copy. Keep a natural concise response. Do not diagnose or prescribe."
if knowledge._is_db_empty(): raise RuntimeError(f"Verified B1 Chroma corpus at {knowledge.db_path} resolved empty; aborting before model calls")
results=[]
p=Path("backend/evaluate/benchmark/results/phase5_refinement/v3_rag_selection_db_fixed_development.json")
def checkpoint(): p.write_text(json.dumps({"description":"Eight researcher-authored synthetic inputs; fixed and dynamic use the same retrieved candidates and GPT-4o-mini generator. GPT-6 Luna is a separate blinded development judge; development only.","database_path":str(knowledge.db_path),"collection_count":knowledge.vector_db._collection.count(),"results":results},indent=2),encoding='utf8')
def gen(c,examples):
 start=time.monotonic();r=client.chat.completions.create(model="gpt-4o-mini",temperature=0,max_tokens=180,messages=[{"role":"system","content":system+(("\nPotentially relevant support examples:\n"+examples) if examples else "")},{"role":"user","content":c['message']}]);return {"text":r.choices[0].message.content,"input":r.usage.prompt_tokens,"output":r.usage.completion_tokens,"latency_s":round(time.monotonic()-start,3)}
def one(c):
 start=time.monotonic();ctx,vector,score=knowledge.retrieve_examples_with_embedding(c['message'],c['emotion'],2);ret=time.monotonic()-start
 route=router.decide(c['message'],"",None,emotion=c['emotion'],rag_available=bool(ctx),rag_relevance=score)
 fixed=gen(c,ctx);dynamic=gen(c,ctx if route.rag else "")
 flip=random.Random(c['id']).randint(0,1);a,b=(dynamic,fixed) if flip else (fixed,dynamic)
 j=client.chat.completions.create(model="gpt-6-luna",max_completion_tokens=200,response_format={"type":"json_object"},messages=[{"role":"system","content":"Blindly compare two supportive responses to the current message. Judge specific empathy, relevance, appropriate non-copying use of examples and whether omitting examples harms support. Score each 1-5 on empathy/relevance and return JSON with A, B and winner A/B/tie."},{"role":"user","content":json.dumps({"current_message":c['message'],"available_examples":ctx,"A":a['text'],"B":b['text']},ensure_ascii=False)}])
 try:judge=json.loads(j.choices[0].message.content)
 except:judge={"invalid":j.choices[0].message.content}
 return {"case":c,"relevance":score,"available_examples":ctx,"route":route.as_dict(),"retrieval_s":round(ret,3),"fixed":fixed,"dynamic":dynamic,"blind":{"A":"dynamic" if flip else "fixed","B":"fixed" if flip else "dynamic"},"judge":judge,"judge_usage":{"input":j.usage.prompt_tokens,"output":j.usage.completion_tokens}}
for c in cases:
 result=one(c);results.append(result);checkpoint();print(c['id'],round(result['relevance'],3),result['route']['rag'],result['judge'].get('winner'),flush=True)

