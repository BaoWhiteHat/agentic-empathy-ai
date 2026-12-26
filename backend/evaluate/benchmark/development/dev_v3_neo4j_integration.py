"""Isolated live Neo4j integration smoke for owner-scoped vector RRF."""
import os,uuid,json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from agent.memory import GraphMemory
from agent.context_v3 import graph_candidates,select_hybrid_memory,format_memory,token_count
load_dotenv("backend/.env")
uid="phase5-v3-synthetic-"+uuid.uuid4().hex
client=OpenAI(timeout=30,max_retries=0)
texts=["My work shift starts at 8:30 on weekdays.","I usually like noodles for lunch.","The bus leaves at seven on Saturdays."]
query="What time did I say my work shift starts?"
r=client.embeddings.create(model="text-embedding-3-small",input=[query]+texts)
vec=[x.embedding for x in r.data]
mem=GraphMemory(os.getenv("NEO4J_URI","bolt://localhost:7687"),(os.getenv("NEO4J_USER","neo4j"),os.getenv("NEO4J_PASSWORD")))
try:
 for i,text in enumerate(texts):mem.add_turn(uid,text,"neutral","",embedding=vec[i+1])
 semantic=mem.get_semantic_candidates(uid,vec[0],80)
 rows=graph_candidates(mem,uid);selected=select_hybrid_memory(query,rows,semantic,limit=4,token_budget=1200)
 result={"synthetic_owner":True,"api_embedding_model":r.model,"api_embedding_tokens":r.usage.prompt_tokens,"stored_turns":len(rows),"vector_candidates":len(semantic),"semantic_scores":[round(x["similarity"],4) for x in semantic],"selected_context":format_memory(selected),"selected_context_tokens":token_count(format_memory(selected)),"top_turn_matches_shift":bool(selected and "8:30" in (selected[0].get("input") or "")),"token_budget":1200}
 if not semantic:raise RuntimeError("Neo4j returned no vector candidates")
 if not selected or "8:30" not in selected[0].get("input",""):raise RuntimeError("Hybrid retrieval failed exact factual fixture")
 if len(selected)!=1:raise RuntimeError(f"Relevance filter retained {len(selected)} synthetic records, expected only the shift evidence")
finally:
 if mem.driver:
  with mem.driver.session() as session:session.run("MATCH (u:User {id:$id}) DETACH DELETE u",id=uid).consume()
  mem.close()
result["cleanup"]="synthetic owner and turns deleted"
output=Path("backend/evaluate/benchmark/results/phase5_refinement/v3_neo4j_integration_development.json")
output.write_text(json.dumps(result,indent=2),encoding="utf8")
print(json.dumps(result,indent=2))

