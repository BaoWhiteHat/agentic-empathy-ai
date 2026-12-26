"""Matched RAG/no-RAG development ablation on eight synthetic support turns."""
import argparse, json, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from agent.knowledge import KnowledgeAgent
from agent.utility_router_v3 import UtilityRouterV3

load_dotenv("backend/.env")
knowledge=KnowledgeAgent(db_path=str(Path("backend/chroma_db_b1_no_overlap").resolve()),reset_db=False)
if knowledge._is_db_empty():
    raise RuntimeError(f"B1 Chroma collection is empty at {knowledge.db_path}; aborting before model calls")
client=OpenAI(timeout=60,max_retries=0)
router=UtilityRouterV3()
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
system=("You are SoulMate, a supportive non-clinical companion. Respond warmly and specifically to the present situation. "
        "Similar replies are illustrative only, not facts about this person or text to copy. Keep a natural, concise response. Do not diagnose or prescribe.")
parser=argparse.ArgumentParser()
parser.add_argument("--output",default="backend/evaluate/benchmark/results/phase5_refinement/v3_rag_quality_filtered_ablation_development.json")
out=Path(parser.parse_args().output)
results=[]
partial={}
def checkpoint():
    payload={"description":"Eight researcher-authored synthetic messages. Each case compares the same GPT-4o-mini generator with retrieved examples passed through the current quality filter versus no examples; GPT-6 Luna is a separate blinded development judge. Preliminary development evidence only, not formal benchmark validation.",
             "database_path":str(knowledge.db_path),"collection_count":knowledge.vector_db._collection.count(),
             "context_similarity":"cosine=1-squared_L2/2 for unit-normalized embeddings; higher is closer",
             "partial_case":partial,"results":results}
    out.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")

def generate(case,examples):
    prompt=system+("\n\nPotentially relevant supportive examples:\n"+examples if examples else "")
    started=time.monotonic()
    response=client.chat.completions.create(model="gpt-4o-mini",temperature=0,max_tokens=180,
       messages=[{"role":"system","content":prompt},{"role":"user","content":case["message"]}])
    choice=response.choices[0]
    return {"text":choice.message.content or "","input_tokens":response.usage.prompt_tokens,
            "output_tokens":response.usage.completion_tokens,"latency_s":round(time.monotonic()-started,3)}

for i,case in enumerate(cases):
    examples,vector,similarity=knowledge.retrieve_examples_with_embedding(case["message"],case["emotion"],2)
    route=router.decide(case["message"],"",None,emotion=case["emotion"],rag_available=bool(examples),rag_relevance=similarity)
    partial={"case_id":case["id"],"examples_available":bool(examples),"similarity":similarity,"route":route.as_dict()}
    checkpoint()
    fixed=generate(case,examples)
    partial["fixed_generation"]=fixed
    checkpoint()
    no_rag=generate(case,"")
    partial["no_rag_generation"]=no_rag
    checkpoint()
    flip=(i%2==0)
    a,b=(fixed,no_rag) if flip else (no_rag,fixed)
    judge=client.chat.completions.create(model="gpt-6-luna",max_completion_tokens=500,
       response_format={"type":"json_object"},messages=[
        {"role":"system","content":"Compare two candidate replies to the same user. Judge which better supports this person's present need: empathy, relevance, specificity, naturalness, and avoiding unsupported assumptions. Relevant examples may help but copying or introducing unrelated facts should hurt. Do not reward length or generic reassurance. Return JSON: {\"A\":{\"rating\":1-5,\"reason\":\"brief\"},\"B\":{\"rating\":1-5,\"reason\":\"brief\"},\"winner\":\"A|B|tie\"}."},
        {"role":"user","content":json.dumps({"message":case["message"],"available_examples":examples,"A":a["text"],"B":b["text"]},ensure_ascii=False)}])
    try: judged=json.loads(judge.choices[0].message.content or "")
    except Exception: judged={"invalid":judge.choices[0].message.content or ""}
    winner=judged.get("winner")
    winner_context=(winner==("A" if flip else "B"))
    selected=fixed if route.rag else no_rag
    selected_matches=(winner=="tie") or (winner_context==route.rag)
    result={"case":case,"nearest_cosine_similarity":round(similarity,5),"retrieval_filter_stats":knowledge.last_retrieval_filter_stats,"examples":examples,
       "route":route.as_dict(),"fixed_with_rag":fixed,"without_rag":no_rag,
       "blind":{"A":"with_rag" if flip else "without_rag","B":"without_rag" if flip else "with_rag"},
       "judge":judged,"judge_finish_reason":judge.choices[0].finish_reason,
       "judge_usage":{"input_tokens":judge.usage.prompt_tokens,"output_tokens":judge.usage.completion_tokens},
       "utility_choice_matches_judge":selected_matches,
       "selected_generation":selected}
    results.append(result)
    partial={}
    checkpoint()
    print(case["id"],round(similarity,3),route.rag,judged.get("winner"),flush=True)
partial={}
checkpoint()
