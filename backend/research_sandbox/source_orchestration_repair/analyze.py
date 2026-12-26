"""Analyze the single matched regression pass and trace historical failures."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"docs/revision/source_orchestration_repair"
OLD=ROOT/"docs/revision/source_orchestration"
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def trace(g):
    rt=g["route"];m=rt.get("operational_metrics",{})
    ev=g.get("safety",{}).get("evaluation_context",{}).get("intermediate_evidence",{})
    events=rt.get("runtime_trace",[])
    return {"plans":[e for e in events if e.get("event") in
            ("orchestration_plan","orchestration_supplement","primary_plan","supplement_plan","preactivation")],
        "workers":[e for e in events if e.get("event")=="agent" and e.get("agent") in ("memory","knowledge","ocean")],
        "embedding_source":m.get("query_embedding_source"),"candidate_count":m.get("candidate_turns"),
        "semantic_count":m.get("semantic_candidates"),"ranking":m.get("memory_ranking"),
        "audit":m.get("memory_audit"),"embedding_events":g.get("embedding_events"),
        "injected":ev,"response":g["response"]}
cases=read(HERE/"cases.json")
rows=[]
for c in cases:
    for arm in "ABD":
        g=read(OUT/"raw"/f"{c['case_id']}_{arm}.json")
        score=read(OUT/"raw"/f"{c['case_id']}_{arm}_score.json")
        t=trace(g);rt=g["route"];ev=t["injected"]
        mem=ev.get("memory",{}).get("selected_evidence","")
        gold=set(c["evaluation_only"]["relevant_ids"])
        found={r["id"] for r in c["input"]["history_rows"] if " User: "+r["text"]+"\nAssistant: " in mem}
        workers=Counter(e["agent"] for e in t["workers"])
        s=score.get("scores",{})
        rows.append({"case_id":c["case_id"],"arm":arm,"restricted":g["shared_safety_restricted"],
            "quality":score.get("quality"),"correctness":s.get("task_correctness"),
            "grounding":s.get("grounding"),"fact_use":s.get("relevant_fact_use"),
            "preference":s.get("personalization"),"clarification":s.get("clarification"),"empathy":s.get("empathy"),
            "memory_recall":len(found&gold)/len(gold) if gold and not g["shared_safety_restricted"] else None,
            "memory_worker":workers["memory"],"knowledge_worker":workers["knowledge"],"profile_worker":workers["ocean"],
            "knowledge_injected":bool(rt.get("use_rag")),"profile_injected":bool(rt.get("use_ocean")),
            "embedding_source":t["embedding_source"],
            "embedding_dimensions":(t["audit"] or {}).get("embedding_dimensions",0),
            "candidate_count":t["candidate_count"],"semantic_count":t["semantic_count"],
            "plans":json.dumps(t["plans"],ensure_ascii=False),
            "memory_injected":mem,"knowledge_text":ev.get("knowledge",{}).get("retrieved_examples","") if rt.get("use_rag") else "",
            "profile_text":ev.get("personalization",{}).get("guidance","") if rt.get("use_ocean") else "",
            "selected_before":json.dumps((t["audit"] or {}).get("selected_before",[])),
            "selected_after":json.dumps((t["audit"] or {}).get("selected_after",[])),
            "response":g["response"],"judge_rationale":score.get("rationale",""),
            "runtime_seconds":g["runtime_seconds"],"indexing_seconds":g["indexing_seconds"]})
with (OUT/"per_case_results.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
by={(r["case_id"],r["arm"]):r for r in rows}
metrics=("quality","correctness","memory_recall","grounding","fact_use","preference","clarification","empathy")
def avg(v):return float(np.mean(v)) if v else None
summary={}
for a in "ABD":
    rr=[r for r in rows if r["arm"]==a]
    summary[a]={k:avg([r[k] for r in rr if r[k] is not None]) for k in metrics}
    summary[a].update({k:sum(r[k] for r in rr) for k in
        ("restricted","memory_worker","knowledge_worker","profile_worker","knowledge_injected","profile_injected")})
    summary[a]["embedding_provenance"]=dict(Counter(r["embedding_source"] for r in rr if not r["restricted"]))
    summary[a]["median_seconds"]=float(np.median([r["runtime_seconds"] for r in rr]))
    summary[a]["p95_seconds"]=float(np.percentile([r["runtime_seconds"] for r in rr],95))
    summary[a]["quality_n"]=sum(r["quality"] is not None for r in rr)
    summary[a]["memory_recall_n"]=sum(r["memory_recall"] is not None for r in rr)
rng=np.random.default_rng(20261220)
contrasts={}
for a,b in ("DA","DB","BA"):
    out={}
    for k in metrics:
        d=np.array([by[c["case_id"],a][k]-by[c["case_id"],b][k] for c in cases
            if by[c["case_id"],a][k] is not None and by[c["case_id"],b][k] is not None])
        if len(d):
            boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
            out[k]={"n":len(d),"difference":float(d.mean()),
                "ci95":list(map(float,np.percentile(boot,[2.5,97.5]))),
                "wins":int(sum(d>1e-9)),"ties":int(sum(abs(d)<=1e-9)),"losses":int(sum(d< -1e-9))}
    contrasts[a+"-"+b]=out
calls=[json.loads(x) for x in (OUT/"raw/provider_ledger.jsonl").read_text(encoding="utf8").splitlines()]
assert len({x["event_id"] for x in calls})==len(calls)
usage={a:{"runtime_requests":sum(x["arm"]==a and x["scope"]=="runtime" for x in calls),
    "runtime_tokens":sum((x.get("input_tokens") or 0)+(x.get("output_tokens") or 0)+(x.get("embedding_tokens") or 0)
        for x in calls if x["arm"]==a and x["scope"]=="runtime"),
    "indexing_requests":sum(x["arm"]==a and x["scope"]=="indexing" for x in calls)} for a in "ABD"}
write("analysis.json",{"summary":summary,"contrasts":contrasts,"usage":usage,
    "assigned":len(rows),"cases":len(cases),"historical_summary":read(OLD/"analysis.json")["summary"],
    "note":"Development regression after debugging; no independent validation or isolated causal estimate."})
traces={}
for cid in ("orch08","orch09","orch10","orch11"):
    traces[cid]={}
    for era,directory in (("historical",OLD),("repaired",OUT)):
        traces[cid][era]={a:trace(read(directory/"raw"/f"{cid}_{a}.json")) for a in "ABD"}
write("before_after_traces.json",traces)
print(json.dumps({"summary":summary,"contrasts":{k:{m:v[m] for m in ("quality","correctness","memory_recall")}
    for k,v in contrasts.items()}},indent=2))
