"""Ten preselected, already inspected B2 cases; retrieval only, not evaluation."""
import json
from datetime import datetime
from pathlib import Path
from agent.context_v3 import select_memory
root=Path(__file__).resolve().parents[4]
base=root / "backend/evaluate/benchmark/results/b2_200_revised"
manifest=json.loads((base / "evaluation_sample_manifest.json").read_text(encoding="utf8"))
data=json.loads((root / "backend/data/LongMemEval/longmemeval_s_cleaned.json").read_text(encoding="utf8"))
byid={x["question_id"]:x for x in data}
logs=[json.loads(line) for line in (base / "retrieval_log.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
lookup={(x["question_id"],x["config"]):x for x in logs}
parse=lambda s:datetime.strptime(s[:10], "%Y/%m/%d")
out=[]
for case in manifest["cases"][:10]:
    x=byid[case["question_id"]]; cutoff=datetime.strptime(x["question_date"],"%Y/%m/%d (%a) %H:%M"); rows=[]
    for sid,date,session in zip(x["haystack_session_ids"], x["haystack_dates"],x["haystack_sessions"]):
        stamp=datetime.strptime(date,"%Y/%m/%d (%a) %H:%M")
        if stamp>cutoff: continue
        for msg in session:
            rows.append({"input":msg["content"] if msg["role"]=="user" else "", "response":msg["content"] if msg["role"]=="assistant" else "", "time":stamp.timestamp(),"sid":sid})
    selected=select_memory(x["question"],rows)
    evidence=set(x["answer_session_ids"]); baseline=lookup.get((x["question_id"],"RAG+Memory"),{})
    out.append({"id":x["question_id"], "eligible_turns":len(rows), "selected":len(selected),"v3_evidence_sessions":len(evidence & {r["sid"] for r in selected}), "v1_evidence_sessions":len(evidence & set(baseline.get("retrieved_history_session_ids",[]))), "available_evidence_sessions":len(evidence & {r["sid"] for r in rows}), "selected_characters":sum(len(r.get("input", ""))+len(r.get("response", "")) for r in selected)})
path=root/"backend/evaluate/benchmark/results/phase5_refinement/v3_retrieval_development.json"
path.write_text(json.dumps({"warning":"Previously inspected development cases; retrieval units and budgets differ; not a benchmark or answer accuracy comparison.","case_selection":"first ten frozen manifest IDs", "cases":out},indent=2),encoding="utf8")
print(json.dumps(out,indent=2))

