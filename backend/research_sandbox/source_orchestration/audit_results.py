"""Post-run execution audit and restricted-case accounting. No model calls."""
import csv
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"docs/revision/source_orchestration"
original=OUT/"analysis_frozen.json"
if not original.exists():
    original.write_bytes((OUT/"analysis.json").read_bytes())
analysis=json.loads(original.read_text(encoding="utf8"))
path=OUT/"per_case_results.csv"
with path.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
for r in rows:
    restricted=r["restricted"]=="True"
    r["routing_status"]="restricted" if restricted else "executed"
    if restricted:
        r["planned"]=""
        r["plan_reason"]="Safety restricted"
        r["supplement"]="not_routed"
        r["supplement_reason"]=""
with path.open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
checks=[]
for r in rows:
    if r["routing_status"]=="restricted":
        assert all(r[k]=="0" for k in ("memory_worker","knowledge_worker","profile_worker"))
        continue
    planned=set(json.loads(r["planned"]))
    if r["supplement"] in ("memory","knowledge","profile"):planned.add(r["supplement"])
    actual={s for s in ("memory","knowledge","profile") if r[s+"_worker"]=="1"}
    if planned!=actual:checks.append({"case_id":r["case_id"],"arm":r["arm"],
        "planned":sorted(planned),"actual":sorted(actual)})
for a in "ABD":
    rr=[r for r in rows if r["arm"]==a and r["routing_status"]=="executed"]
    analysis["summary"][a]["initial_plans"]=dict(Counter(r["planned"] for r in rr))
    analysis["summary"][a]["supplements"]=dict(Counter(r["supplement"] for r in rr))
analysis["execution_audit"]={"plan_worker_mismatches":checks,
    "restricted_cases":sorted({r["case_id"] for r in rows if r["routing_status"]=="restricted"}),
    "knowledge_gate":json.loads((OUT/"knowledge_gate_check.json").read_text(encoding="utf8")),
    "caveat":"D inherited a graph path that omits the Memory query embedding when Knowledge is not acquired. A uses the Knowledge embedding and B uses its discovery embedding. This confounds D's Memory evidence selection with routing.",
    "reference":"orchestration_graph.py route_context, query_embedding and mode condition",
    "no_post_score_rerun":True}
(OUT/"analysis.json").write_text(json.dumps(analysis,ensure_ascii=False,indent=2),encoding="utf8")
print("Plan/worker mismatches",checks)
