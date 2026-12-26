"""Postprocess the frozen pass. No provider calls."""
import csv
import json
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "docs/revision/router_memory_repair"
OLD = ROOT / "docs/revision/router_quality_followup"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")

def evidence(g):
    return g["safety"].get("evaluation_context", {}).get("intermediate_evidence", {})

def selected(g, case):
    mem = evidence(g).get("memory", {}).get("selected_evidence", "")
    return [r["id"] for r in case["input"]["history_rows"]
            if " User: " + r["text"] + "\nAssistant: " in mem]

def trace(g, case):
    e = evidence(g)
    m = g["route"].get("operational_metrics", {})
    return {"stored_history": case["input"]["history_rows"],
        "retrieved_candidate_count": m.get("candidate_turns"),
        "semantic_candidate_count": m.get("semantic_candidates"),
        "ranking": m.get("memory_ranking"), "selected_ids": selected(g, case),
        "prompt_memory_section": e.get("memory", {}).get("selected_evidence", ""),
        "knowledge_injected": g["route"].get("use_rag"),
        "response": g["response"], "score": g.get("score")}

cases = read(HERE / "cases.json")
rows = []
for c in cases:
    for a in "ABC":
        old = read(OLD / "raw" / f"{c['case_id']}_{a}.json")
        new = read(OUT / "raw" / f"{c['case_id']}_{a}.json")
        os = read(OLD / "raw" / f"{c['case_id']}_{a}_score.json")
        ns = read(OUT / "raw" / f"{c['case_id']}_{a}_score.json")
        ev = evidence(new)
        old_ids, new_ids = selected(old, c), selected(new, c)
        rows.append({"case_id": c["case_id"], "arm": a,
            "restricted": new["shared_safety_restricted"],
            "old_quality": os.get("quality"), "new_quality": ns.get("quality"),
            "old_correctness": os.get("scores", {}).get("task_correctness"),
            "new_correctness": ns.get("scores", {}).get("task_correctness"),
            "old_selected_ids": json.dumps(old_ids), "new_selected_ids": json.dumps(new_ids),
            "lost_ids": json.dumps(sorted(set(old_ids) - set(new_ids))),
            "added_ids": json.dumps(sorted(set(new_ids) - set(old_ids))),
            "workers": json.dumps(dict(Counter(e["agent"] for e in new["route"]["runtime_trace"]
                if e.get("event") == "agent" and e.get("agent") in ("memory", "knowledge", "ocean")))),
            "memory_injected": ev.get("memory", {}).get("selected_evidence", ""),
            "knowledge_injected": ev.get("knowledge", {}).get("retrieved_examples", "")
                if new["route"].get("use_rag") else "",
            "style_injected": ev.get("personalization", {}).get("guidance", "")
                if new["route"].get("use_ocean") else ""})
with (OUT / "before_after_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

c = next(c for c in cases if c["case_id"] == "dev13")
tr = {"notes": [
    "Candidate text and similarity scores were not saved in the historical trace. Counts, fixture text and selector code establish the loss at hybrid selection.",
    "The prompt section is the captured selected Memory passed to build_prompt. Full provider prompts were not saved.",
    "Discovery preview remains unchanged by the post-selection fix."], "arms": {}}
for a in "ABC":
    tr["arms"][a] = {}
    for name, directory in (("historical", OLD), ("new", OUT)):
        g = read(directory / "raw" / f"dev13_{a}.json")
        g["score"] = read(directory / "raw" / f"dev13_{a}_score.json")
        tr["arms"][a][name] = trace(g, c)
write("dev13_memory_trace.json", tr)
write("historical_reconciliation.json", {
    "historical_memory_workers": {a: sum(
        sum(e.get("event") == "agent" and e.get("agent") == "memory"
            for e in read(OLD / "raw" / f"{c['case_id']}_{a}.json")["route"]["runtime_trace"])
        for c in cases) for a in "ABC"},
    "explanation": "Historical prose generalized Full worker counts to all arms. B/C each skipped the Memory worker on two cases. CSV/JSON and runtime traces are authoritative.",
    "historical_files_modified": False})

# Join execution and actual injected text to the standard per-case table.
with (OUT / "per_case_results.csv").open(encoding="utf-8-sig", newline="") as f:
    standard = list(csv.DictReader(f))
by = {(r["case_id"], r["arm"]): r for r in rows}
for r in standard:
    extra = by[r["case_id"], r["arm"]]
    for k in ("old_selected_ids", "new_selected_ids", "lost_ids", "added_ids",
              "workers", "memory_injected", "knowledge_injected", "style_injected"):
        r[k] = extra[k]
with (OUT / "per_case_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(standard[0])); w.writeheader(); w.writerows(standard)

old_analysis = read(OLD / "analysis.json")
new_analysis = read(OUT / "analysis.json")
update_cases = ("dev07", "dev08", "dev09", "dev13")
write("regression_analysis.json", {
    "study": "Development regression check after debugging; reused cases, not independent validation.",
    "historical_summary": old_analysis["summary"],
    "new_summary": new_analysis["summary"],
    "new_paired_contrasts": new_analysis["contrasts"],
    "correction_and_conflict_cases": [
        {k: r[k] for k in ("case_id", "arm", "old_selected_ids", "new_selected_ids")}
        for r in rows if r["case_id"] in update_cases],
    "lost_selected_facts": [r for r in rows if r["lost_ids"] != "[]"],
    "added_selected_facts": [
        {k: r[k] for k in ("case_id", "arm", "added_ids")} for r in rows if r["added_ids"] != "[]"],
    "historical_correctness_declines": [
        {k: r[k] for k in ("case_id", "arm", "old_correctness", "new_correctness")}
        for r in rows if r["old_correctness"] is not None and r["new_correctness"] is not None
        and r["new_correctness"] < r["old_correctness"]],
    "historical_quality_declines": [
        {k: r[k] for k in ("case_id", "arm", "old_quality", "new_quality")}
        for r in rows if r["old_quality"] is not None and r["new_quality"] is not None
        and r["new_quality"] < r["old_quality"]],
    "notes": [
        "Changes across runs also include generation and judging variation.",
        "The preservation step is shared by all arms; no isolated causal estimate of its quality effect.",
        "Memory recall uses the original study's eligible-case definitions and exact rendered text.",
        "Knowledge workers execute but no Knowledge examples pass the unchanged injection gate."]})
