"""Research-only evidence selection for SoulMate v3. No benchmark labels are used."""
from __future__ import annotations
import math
import re
from collections import Counter
import tiktoken
from datetime import datetime, timezone

_TOKEN_ENCODING=tiktoken.encoding_for_model("gpt-4o-mini")

def token_count(text):
    """Count context with the encoding used by the default GPT-4o-mini Dialogue model."""
    return len(_TOKEN_ENCODING.encode(text or "", disallowed_special=()))

STOP = set("a an the i me my we our you your is are was were to of in for on and or with what when where how did do does have has had tell please about it that this".split())
def tokens(text):
    return [w for w in re.findall(r"[^\W_]+", (text or "").casefold()) if len(w) > 1 and w not in STOP]

def select_memory(query, records, limit=8, char_budget=6000):
    """BM25 over owner-scoped graph turns; newest relevant evidence first in output.

    `records` must already be bounded by any evaluation-time cutoff. No implicit
    graph relationships beyond HAS_TURN are claimed; no fact extraction occurs.
    """
    rows = [dict(r) for r in records if r.get("input") or r.get("response")]
    if not rows or not tokens(query): return []
    docs = [tokens((r.get("input") or "") + " " + (r.get("response") or "")) for r in rows]
    n = len(docs); avg = sum(map(len, docs)) / n or 1
    terms = set(tokens(query)); df = Counter(t for doc in docs for t in set(doc) if t in terms)
    ranked = []
    for i, (row, doc) in enumerate(zip(rows, docs)):
        tf = Counter(doc); score = 0.0
        for term in terms:
            f = tf[term]
            if f: score += math.log(1 + (n - df[term] + .5) / (df[term] + .5)) * f * 2.5 / (f + 1.5 * (.25 + .75 * len(doc) / avg))
        if score: ranked.append((score, row.get("time") or 0, i, row))
    ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    selected=[]; seen=set(); used=0
    for score, _, _, row in ranked:
        text = "User: " + (row.get("input") or "") + "\nAssistant: " + (row.get("response") or "")
        key = " ".join(tokens(text))
        if key in seen or used + len(text) > char_budget: continue
        seen.add(key); used += len(text); selected.append({**row, "score": round(score, 5)})
        if len(selected) >= limit: break
    return selected

def graph_candidates(memory, user_id, max_candidates=2000):
    """Read only this user's turns; preserve timestamps and assistant messages."""
    query = """MATCH (:User {id: $user_id})-[:HAS_TURN]->(t:Turn)
    RETURN elementId(t) AS record_id, t.user_input AS input, t.ai_response AS response, t.timestamp AS time
    ORDER BY t.timestamp DESC LIMIT $limit"""
    with memory.driver.session() as session:
        return [dict(row) for row in session.run(query, user_id=user_id, limit=max_candidates)]

def format_time(value):
    if type(value) in (int, float):
        try:
            return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec='seconds')
        except (ValueError, OverflowError, OSError):
            return 'unknown'
    return str(value or 'unknown')


def format_memory(rows):
    return "\n\n".join(f"[time={format_time(r.get('time'))}] User: {r.get('input') or ''}\nAssistant: {r.get('response') or ''}" for r in rows)


def select_hybrid_memory(query, records, semantic_records=(), limit=8, token_budget=1200, char_budget=None):
    """Fuse lexical and stored-vector rankings, then diversify redundant turns."""
    rows=[dict(r) for r in records if r.get("input") or r.get("response")]
    if not rows:return []
    q=tokens(query)
    docs=[tokens((r.get("input") or "")+" "+(r.get("response") or "")) for r in rows]
    n=len(docs);avg=sum(map(len,docs))/n or 1;terms=set(q)
    df=Counter(term for doc in docs for term in set(doc) if term in terms)
    lexical=[]
    for i,doc in enumerate(docs):
        tf=Counter(doc);score=0.0
        for term in terms:
            f=tf[term]
            if f:score+=math.log(1+(n-df[term]+.5)/(df[term]+.5))*f*2.5/(f+1.5*(.25+.75*len(doc)/avg))
        if score:lexical.append((score,float(rows[i].get("time") or 0),i))
    lexical.sort(key=lambda x:(-x[0],-x[1],x[2]))
    lex_rank={i:rank+1 for rank,(_,__,i) in enumerate(lexical)}
    row_keys={i:(r.get("input") or "",r.get("response") or "",r.get("time")) for i,r in enumerate(rows)}
    lookup={key:i for i,key in row_keys.items()}
    sem_rank={}
    semantic_rows=list(semantic_records)
    top_similarity=max((float(r.get("similarity",0) or 0) for r in semantic_rows),default=0.0)
    # Drop weak vector neighbors before fusion; otherwise even unrelated records
    # from a very small user's graph can fill the context budget.
    similarity_floor=max(.62,top_similarity-.18)
    qualified=[r for r in semantic_rows if float(r.get("similarity",0) or 0)>=similarity_floor]
    for rank,r in enumerate(qualified):
        key=(r.get("input") or "",r.get("response") or "",r.get("time"))
        if key in lookup:sem_rank[lookup[key]]=rank+1
    candidates=set(lex_rank)|set(sem_rank)
    fused={i:(1/(60+lex_rank[i]) if i in lex_rank else 0) + (1/(60+sem_rank[i]) if i in sem_rank else 0) for i in candidates}
    remaining=set(candidates);chosen=[];used_tokens=0;used_chars=0;seen=set();max_fused=max(fused.values(),default=0.0) or 1.0
    while remaining and len(chosen)<limit:
        best=None;best_score=-1.0
        for i in remaining:
            row=rows[i];text="User: "+(row.get("input") or "")+"\nAssistant: "+(row.get("response") or "")
            unique=" ".join(docs[i])
            if unique in seen:continue
            # Reciprocal-rank relevance stays primary; Jaccard overlap discourages
            # filling the short budget with near-duplicate retellings.
            relevance=fused[i]/max_fused
            similarities=[]
            for j in chosen:
                left=set(docs[i]);right=set(docs[j]);similarities.append(len(left&right)/max(1,len(left|right)))
            score=.8*relevance-.2*max(similarities or [0])
            score+=(fused[i]*1e-4)
            score+=min(float(row.get("time") or 0),1e12)*1e-15
            if score>best_score:best,best_score=i,score
        if best is None:break
        remaining.remove(best)
        row=rows[best];text="User: "+(row.get("input") or "")+"\nAssistant: "+(row.get("response") or "")
        unique=" ".join(docs[best])
        rendered=format_memory([row])
        candidate_rows=[rows[i] for i in chosen]+[row]
        total_context_tokens=token_count(format_memory(candidate_rows))
        context_tokens=total_context_tokens-used_tokens
        if total_context_tokens>token_budget:continue
        if char_budget is not None and used_chars+len(rendered)>char_budget:continue
        row["hybrid_score"]=round(fused[best],7);row["lexical_rank"]=lex_rank.get(best);row["semantic_rank"]=sem_rank.get(best);row["context_tokens"]=context_tokens
        chosen.append(best);seen.add(unique);used_tokens=total_context_tokens;used_chars+=len(rendered)
    return [rows[i] for i in chosen]

