"""Produce a separate unscored repair. Never changes the frozen pilot graph."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=(HERE/"orchestration_graph.py").read_text(encoding="utf8")
old='''if (current_mode in {"preactivate_hybrid_v2", "factorial_m"} and query_embedding is None and records'''
assert s.count(old)==1
s=s.replace(old,'''if (query_embedding is None and records''')
old='''embedding_reply = await asyncio.to_thread(self.gateway.embeddings.create,
                        model=GRAPH_POLICY.embedding_model, input=state.get("message", ""))
                    query_embedding = embedding_reply.data[0].embedding'''
assert s.count(old)==1
s=s.replace(old,'''from semantic_handoff import memory_query_embedding
                    query_embedding = await memory_query_embedding(self.gateway,
                        state.get("message", ""), state.get("emotion", "neutral"))''')
target=HERE/"orchestration_graph_semantic_repair.py"
compile(s,str(target),"exec")
target.write_text(s,encoding="utf8")
