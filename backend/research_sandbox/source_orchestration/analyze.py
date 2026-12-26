"""Paired, base-case analysis. Does not call a provider."""
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"docs/revision/source_orchestration"
RAW=OUT/"raw"
def read(p):return json.loads(p.read_text(encoding="utf8"))
def avg(v):return float(np.mean(v)) if v else None
cases=read(HERE/"cases.json")
rows=[]
for c in cases:
    for arm in "ABD":
        g=read(RAW/f"{c['case_id']}_{arm}.json")
        score=read(RAW/f"{c['case_id']}_{arm}_score.json")
        rt=g["route"]; events=rt["runtime_trace"]
        ev=g["safety"].get("evaluation_context",{}).get("intermediate_evidence",{})
        mem=ev.get("memory",{}).get("selected_evidence","")
        gold=set(c["evaluation_only"]["relevant_ids"])
        found={r["id"] for r in c["input"]["history_rows"] if " User: "+r["text"]+"\nAssistant: " in mem}
        workers=Counter(e.get("agent") for e in events if e.get("event")=="agent"
                        and e.get("agent") in ("memory","knowledge","ocean"))
        plan=next((e for e in events if e.get("event")=="orchestration_plan"),None)
        extra=next((e for e in events if e.get("event")=="orchestration_supplement"),{})
        primary=next((e for e in events if e.get("event")=="primary_plan"),{})
        b_extra=next((e for e in events if e.get("event")=="supplement_plan"),{})
        if arm=="D":
            planned=plan.get("sources",[]) if plan else []
            reason=plan.get("reason","") if plan else ""
        elif arm=="B":
            planned=[s for s in ("memory","profile","knowledge") if primary.get(s)]
            reason=primary.get("reason","")
            extra={"source":"knowledge" if b_extra.get("knowledge_planned") else "none",
                   "reason":b_extra.get("reason","")}
        else:
            planned=["knowledge","memory","profile"];reason="Full"
        s=score.get("scores",{})
        rows.append({"case_id":c["case_id"],"category":c["category"],"arm":arm,
            "restricted":g["shared_safety_restricted"],"quality":score.get("quality"),
            "correctness":s.get("task_correctness"),"grounding":s.get("grounding"),
            "fact_use":s.get("relevant_fact_use"),"preference":s.get("personalization"),
            "clarification":s.get("clarification"),"empathy":s.get("empathy"),
            "unsupported":score.get("unsupported_assumption"),
            "memory_recall":len(found&gold)/len(gold) if gold and not g["shared_safety_restricted"] else None,
            "planned":json.dumps(planned),"plan_reason":reason,
            "supplement":extra.get("source","none"),"supplement_reason":extra.get("reason",""),
            "memory_worker":workers["memory"],"knowledge_worker":workers["knowledge"],
            "profile_worker":workers["ocean"],"memory_injected":mem,
            "knowledge_injected":bool(rt.get("use_rag")),
            "knowledge_text":ev.get("knowledge",{}).get("retrieved_examples","") if rt.get("use_rag") else "",
            "profile_injected":bool(rt.get("use_ocean")),
            "profile_text":ev.get("personalization",{}).get("guidance","") if rt.get("use_ocean") else "",
            "runtime_seconds":g["runtime_seconds"],"indexing_seconds":g["indexing_seconds"],
            "response":g["response"],"judge_rationale":score.get("rationale","")})
with (OUT/"per_case_results.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
by={(r["case_id"],r["arm"]):r for r in rows}
metrics=("quality","correctness","grounding","fact_use","preference","clarification","empathy","memory_recall")
summary={}
for arm in "ABD":
    rr=[r for r in rows if r["arm"]==arm]
    summary[arm]={k:avg([r[k] for r in rr if r[k] is not None]) for k in metrics}
    summary[arm].update({k:sum(r[k] for r in rr) for k in
        ("restricted","memory_worker","knowledge_worker","profile_worker","knowledge_injected","profile_injected")})
    summary[arm]["median_seconds"]=float(np.median([r["runtime_seconds"] for r in rr]))
    summary[arm]["p95_seconds"]=float(np.percentile([r["runtime_seconds"] for r in rr],95))
    summary[arm]["supplements"]=dict(Counter(r["supplement"] for r in rr))
    summary[arm]["initial_plans"]=dict(Counter(r["planned"] for r in rr))
rng=np.random.default_rng(20261220)
contrasts={}
for a,b in ("DA","DB","BA"):
    result={}
    for k in metrics:
        d=np.array([by[c["case_id"],a][k]-by[c["case_id"],b][k] for c in cases
             if by[c["case_id"],a][k] is not None and by[c["case_id"],b][k] is not None])
        if not len(d):continue
        boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
        result[k]={"n":len(d),"difference":float(d.mean()),"ci95":list(map(float,np.percentile(boot,[2.5,97.5]))),
            "wins":int(sum(d>1e-9)),"ties":int(sum(abs(d)<=1e-9)),"losses":int(sum(d< -1e-9))}
    contrasts[a[0]+"-"+b[0]]=result
calls=[json.loads(x) for x in (RAW/"provider_ledger.jsonl").read_text(encoding="utf8").splitlines()]
assert len({x["event_id"] for x in calls})==len(calls)
usage={a:{"runtime_requests":sum(x["arm"]==a and x["scope"]=="runtime" for x in calls),
    "runtime_tokens":sum((x.get("input_tokens") or 0)+(x.get("output_tokens") or 0)+(x.get("embedding_tokens") or 0)
        for x in calls if x["arm"]==a and x["scope"]=="runtime"),
    "indexing_requests":sum(x["arm"]==a and x["scope"]=="indexing" for x in calls)} for a in "ABD"}
out={"summary":summary,"contrasts":contrasts,"usage":usage,"cases":len(cases),"responses":len(rows),
     "note":"One prospective synthetic development pass. Intervals paired by base case."}
(OUT/"analysis.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(out,indent=2))
