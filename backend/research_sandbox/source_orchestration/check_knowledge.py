"""Functional gate check on existing corpus examples, outside quality sample."""
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from soulmate_runtime.experiments.common import setup_env, knowledge
from soulmate_runtime.runtime import make_gateway
from soulmate_runtime.config import GRAPH_POLICY
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3

setup_env()
gateway=make_gateway(GRAPH_POLICY)
gateway.client=gateway.client.with_options(max_retries=0)
kn=knowledge(gateway,ROOT/"backend/chroma_db_b2_revised")
items=kn.vector_db._collection.get(limit=50,include=["metadatas"])["metadatas"]
fixtures=[m for m in items if m and m.get("original_transcript")
          and kn._usable_support_example(m.get("response"))][:3]
results=[]
for m in fixtures:
    text,vector,score=kn.retrieve_examples_with_embedding(m["original_transcript"],m.get("emotion","neutral"),2)
    decision=FixedFullContextRouterV3().decide("", "", {}, rag_available=bool(text),rag_relevance=score)
    results.append({"relevance":score,"retrieved_characters":len(text),"injected":decision.rag})
out=ROOT/"docs/revision/source_orchestration/knowledge_gate_check.json"
out.write_text(json.dumps({"fixture":"First three usable corpus entries among first 50; query is original transcript",
    "results":results,"passed":any(r["injected"] for r in results)},indent=2),encoding="utf8")
print(out.read_text(encoding="utf8"))
