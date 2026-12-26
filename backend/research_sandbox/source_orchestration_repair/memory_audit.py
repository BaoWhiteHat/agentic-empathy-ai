"""Research-only evidence tracing. Never changes selection."""
import hashlib
import json

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def selection_audit(records, semantic, before, after, vector, provenance):
    def key(r):
        return (r.get("input"),r.get("response"),r.get("time"))
    similarities={key(r):r.get("similarity") for r in semantic}
    return {"embedding_source":provenance,"embedding_dimensions":len(vector) if vector is not None else 0,
        "embedding_sha256":digest(vector) if vector is not None else None,
        "candidates":[{"id":r.get("record_id"),"input":r.get("input"),"response":r.get("response"),
                       "time":r.get("time"),"semantic_similarity":similarities.get(key(r))} for r in records],
        "semantic_count":len(semantic),"selected_before":[r.get("record_id") for r in before],
        "selected_after":[r.get("record_id") for r in after]}

def track_embeddings(gateway):
    original=gateway.embeddings.create
    events=[]
    def create(**kwargs):
        reply=original(**kwargs)
        events.append({"model":kwargs.get("model"),"input_sha256":digest(kwargs.get("input")),
            "vectors":[{"dimensions":len(item.embedding),"sha256":digest(item.embedding)} for item in reply.data]})
        return reply
    gateway.embeddings.create=create
    return events
