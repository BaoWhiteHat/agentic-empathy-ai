"""Low-cost repeatability probe for exact synthetic embedding inputs."""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from dotenv import load_dotenv
from backend.evaluate.unified.core import file_hash,write_json
from soulmate_runtime.config import GRAPH_POLICY
from openai import OpenAI

PROTOCOL=ROOT/"docs/revision/phase_9b/07a_embedding_repeatability_protocol.md"
OUT=ROOT/"backend/evaluate/benchmark/results/phase9b/cache_lifecycle/embedding_repeatability.json"
TEXTS=[
 "I prefer calm reminders in the morning before noon.",
 "My weekend plan changed from Sunday to Saturday.",
 "I enjoy instrumental music while I prepare dinner.",
 "A short quiet walk helps me reset after a busy day.",
 "I like explanations that are warm, brief, and direct.",
 "I currently prefer mild meals with lemon rather than spicy food.",
 "My sibling likes crowded concerts, while I prefer small venues.",
 "I am learning watercolor painting and practice on Wednesdays.",
 "When plans change, I appreciate hearing the update early.",
 "I like reading in a quiet cafe with plants on weekends.",
 "I prefer practical suggestions with one clear first step.",
 "My old plan was to visit the gallery Sunday; Saturday is current.",
]

def run():
    load_dotenv(ROOT/"backend/.env",override=False)
    client=OpenAI(timeout=90,max_retries=0,base_url="https://api.openai.com/v1")
    replies=[];usage=[];elapsed=[]
    for repetition in range(3):
        start=time.perf_counter()
        result=client.embeddings.create(model=GRAPH_POLICY.embedding_model,input=TEXTS)
        if result.model!=GRAPH_POLICY.embedding_model:raise ValueError("Embedding identity changed")
        rows=sorted(result.data,key=lambda x:x.index)
        if [x.index for x in rows]!=list(range(len(TEXTS))):raise ValueError("Embedding response ordering changed")
        replies.append(np.asarray([x.embedding for x in rows],dtype=np.float32))
        local_id=f"P9B-CACHE-REPEAT-001-{repetition+1}"
        usage.append({"local_request_ref":local_id,"model":result.model,
            "input_tokens":int(getattr(result.usage,"prompt_tokens",getattr(result.usage,"input_tokens",0)) or 0)})
        elapsed.append(time.perf_counter()-start)
    pairs=[]
    for left,right in ((0,1),(0,2),(1,2)):
        a,b=replies[left],replies[right]
        cosine=np.sum(a*b,axis=1)/(np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12))
        error=np.max(np.abs(a-b),axis=1)
        pairs.append({"repetitions":[left+1,right+1],"vectors":len(a),"exact_float32_matches":int(np.all(a==b,axis=1).sum()),
            "within_1e-6":int(np.all(np.abs(a-b)<=1e-6,axis=1).sum()),"mean_cosine":float(cosine.mean()),
            "minimum_cosine":float(cosine.min()),"maximum_absolute_error":float(error.max())})
    out={"experiment":"P9B-CACHE-REPEAT-001","status":"complete","protocol_sha256":file_hash(PROTOCOL),
        "model":GRAPH_POLICY.embedding_model,"reasoning_effort":GRAPH_POLICY.reasoning_effort,"input_count":len(TEXTS),
        "input_batch_sha256":hashlib.sha256(json.dumps(TEXTS,ensure_ascii=False).encode()).hexdigest(),
        "same_ordered_batch_repetitions":3,"pairwise_comparisons":pairs,
        "usage":{"requests":len(usage),"input_tokens":sum(x["input_tokens"] for x in usage),
            "model_ids":sorted({x["model"] for x in usage}),"provider_request_id_available":False,
            "local_request_ref_hashes":[hashlib.sha256(x["local_request_ref"].encode()).hexdigest() for x in usage],
            "latency_seconds":elapsed},"source_sha256":file_hash(Path(__file__)),
        "raw_text_or_vectors_persisted":False}
    write_json(OUT,out);print(json.dumps(out,indent=2));return out

if __name__=="__main__":run()
