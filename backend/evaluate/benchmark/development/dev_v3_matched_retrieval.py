"""Six inspected B2 cases; matched turn units, time cutoff, and token cap."""
import json,math,time
from collections import Counter
from pathlib import Path
import numpy as np
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from run_benchmark_b2_200_revised import prepare_history,create_turn_document
from agent.context_v3 import tokens
load_dotenv("backend/.env")
root=Path("backend/evaluate/benchmark/results")
manifest=json.loads((root/"b2_200_revised/evaluation_sample_manifest.json").read_text(encoding="utf8"))
data=json.loads(Path("backend/data/LongMemEval/longmemeval_s_cleaned.json").read_text(encoding="utf8"))
byid={r["question_id"]:r for r in data}
client=OpenAI(timeout=90,max_retries=0); enc=tiktoken.encoding_for_model("gpt-4o-mini-2024-07-18")
results=[]
for entry in manifest["cases"][:6]:
 case=byid[entry["question_id"]]; hist=prepare_history(case); turns=hist["turns"]; docs=[create_turn_document(t) for t in turns]; q=case["question"]
 # Same historical BM25 scoring parameters and tokenization as the frozen baseline.
 import re
 words=lambda s:re.findall(r"\w+",s.casefold())
 termlist=words(q); parsed=[words(d) for d in docs]; n=len(docs); avg=sum(map(len,parsed))/n; df=Counter(w for d in parsed for w in set(d)); scores=[]
 for d in parsed:
  tf=Counter(d); score=0
  for w in termlist:
   f=tf[w]
   if f: score+=math.log(1+(n-df[w]+.5)/(df[w]+.5))*f*2.5/(f+1.5*(.25+.75*len(d)/avg))
  scores.append(score)
 lex=sorted(range(n),key=lambda i:(-scores[i],-turns[i]["timestamp"],i))
 start=time.monotonic(); response=client.embeddings.create(model="text-embedding-3-small", input=[q]+docs)
 vectors=np.array([v.embedding for v in response.data]); cosine=vectors[1:]@vectors[0]/(np.linalg.norm(vectors[1:],axis=1)*np.linalg.norm(vectors[0])); sem=sorted(range(n),key=lambda i:-float(cosine[i]))
 ranks={i:1/(60+j+1) for j,i in enumerate(lex)}
 for j,i in enumerate(sem): ranks[i]+=1/(60+j+1)
 hybrid=sorted(range(n),key=lambda i:(-ranks[i],-turns[i]["timestamp"],i))
 answer=set(hist["eligible_evidence_session_ids"])
 def pack(order):
  chosen=[]; used=0
  for i in order:
   # The whole turn and its session date count toward the same cap.
   cost=len(enc.encode(turns[i]["session_date"]+"\n"+docs[i]))
   if cost+used<=1500: chosen.append(i); used+=cost
   if len(chosen)>=10: break
  return {"record_ids":[turns[i]["record_id"] for i in chosen],"session_ids":list(dict.fromkeys(turns[i]["session_id"] for i in chosen)),"tokens":used,"evidence_sessions":len(answer & {turns[i]["session_id"] for i in chosen})}
 results.append({"case_id":entry["question_id"],"available_evidence_sessions":len(answer),"bm25":pack(lex),"bm25_plus_dense_rrf":pack(hybrid),"embedding_usage":response.usage.model_dump(),"embedding_model":response.model,"embedding_latency_s":round(time.monotonic()-start,3)})
 path=root/"phase5_refinement/v3_matched_retrieval_development.json"
 path.write_text(json.dumps({"description":"First six prior B2 manifest cases; paired turns and date cutoff, 1500 token cap, max ten records. Session hits are not answer accuracy; embeddings include all eligible turns and cost is included. Development only.","cases":results},indent=2),encoding="utf8")
 print(entry["question_id"],results[-1]["bm25"]["evidence_sessions"],results[-1]["bm25_plus_dense_rrf"]["evidence_sessions"],flush=True)
