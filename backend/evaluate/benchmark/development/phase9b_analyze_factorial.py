"""Case-clustered analysis for the preregistered Phase 9B 2x2."""
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development.phase9b_factorial import OUT,REPS,ARM_IDS
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.unified.core import file_hash,write_json

OUT_ANALYSIS=ROOT/"backend/evaluate/benchmark/results/phase9b/factorial/analysis"


def _scores(run):
    candidates=[]
    for path in (run/"scores").glob("*.json"):
        rows=json.loads(path.read_text(encoding="utf-8"))
        if rows and rows[0].get("scoring_identity",{}).get("version")=="longmemeval-official-prompt-1":
            candidates.append(rows)
    if len(candidates)!=1: raise RuntimeError(f"Expected one official B2 score file in {run}; found {len(candidates)}")
    return {(r["case_id"],r["configuration"]):r["result"] for r in candidates[0]}


def _responses(run):
    return {(r["case_id"],r["configuration"]):r for r in
            (json.loads(p.read_text(encoding="utf-8")) for p in (run/"responses").glob("*.json"))}


def _run_for_rep(rep, case_ids):
    """Select the sole fully scored run, including a same-signature continuation."""
    rep_root=OUT/rep
    candidates=[rep_root/"run"]+[p/"run" for p in sorted(rep_root.glob("run_continuation_*"))]
    expected=len(case_ids)*len(ARM_IDS)
    complete=[]
    for run in candidates:
        if not (run/"manifest.json").exists():continue
        score_files=[p for p in (run/"scores").glob("*.json") if p.is_file()]
        if not score_files:continue
        try:
            scores=_scores(run);responses=_responses(run)
        except (RuntimeError,ValueError,KeyError,json.JSONDecodeError):
            continue
        if len(scores)==expected and len(responses)==expected:
            complete.append(run)
    if len(complete)!=1:
        raise RuntimeError(f"Expected exactly one fully scored factorial run for {rep}; found {len(complete)}. Finish collection/scoring before analysis.")
    return complete[0]


def _boot(values, seed=154, iterations=10000):
    vals=np.asarray(values,dtype=float)
    if len(vals)==0:return {"n_case_clusters":0,"mean":None,"ci95":None}
    rng=np.random.Generator(np.random.PCG64(seed))
    boot=np.empty(iterations)
    for start in range(0,iterations,256):
        n=min(256,iterations-start);idx=rng.integers(0,len(vals),size=(n,len(vals)))
        boot[start:start+n]=vals[idx].mean(axis=1)
    return {"n_case_clusters":len(vals),"mean":float(vals.mean()),
        "ci95":[float(np.quantile(boot,.025,method="lower")),float(np.quantile(boot,.975,method="higher"))],
        "bootstrap_seed":seed,"bootstrap_iterations":iterations}


def analyze():
    cases,_=p7._load_cases("B2");case_ids=[c["case_id"] for c in cases]
    runs={rep:_run_for_rep(rep,case_ids) for rep in REPS}
    categories={c["case_id"]:c["category"] for c in cases}
    measurements={arm:defaultdict(list) for arm in ARM_IDS}
    score_by={arm:defaultdict(list) for arm in ARM_IDS}
    per_rep={}
    raw_pairs=[]
    integrity=[]
    for rep in REPS:
        run=runs[rep];scores=_scores(run);responses=_responses(run)
        integrity.append({"replicate":rep,"manifest_sha256":file_hash(run/"manifest.json"),
            "case_count":len({c for c,a in scores}),"score_count":len(scores),"response_count":len(responses),
            "missing_score_pairs":len(set((c,a) for c in case_ids for a in ARM_IDS)-set(scores)),
            "missing_response_pairs":len(set((c,a) for c in case_ids for a in ARM_IDS)-set(responses))})
        arms={a:[] for a in ARM_IDS}
        for cid in case_ids:
            for arm in ARM_IDS:
                score=scores.get((cid,arm),{}); response=responses.get((cid,arm),{})
                correct=score.get("official_prompt_accuracy")
                if correct is not None:
                    value=float(correct);score_by[arm][cid].append(value);arms[arm].append(value)
                trace=response.get("trace",{});route=trace.get("route",{}) or {};op=route.get("operational_metrics",{}) or {}
                rank=op.get("memory_ranking",{}) or {};usage=response.get("usage",{}) or {}
                activated=set(route.get("activated_agents",[]) or []);runtime_events=route.get("runtime_trace",[]) or []
                tool_calls=sum(int(c.get("function_call_count",0) or 0) for c in (response.get("calls",[]) or []) if isinstance(c,dict))
                metrics={"input_tokens":usage.get("input_tokens",0),"output_tokens":usage.get("output_tokens",0),
                    "reasoning_tokens":usage.get("reasoning_tokens",0),"embedding_tokens":usage.get("embedding_tokens",0),
                    "provider_tokens":sum(int(usage.get(k,0) or 0) for k in ("input_tokens","output_tokens","embedding_tokens")),
                    "offline_indexing_tokens":(response.get("offline_indexing",{}) or {}).get("embedding_tokens",0),
                    "requests":usage.get("api_requests",0),"latency_seconds":response.get("collection_wall_seconds",usage.get("end_to_end_seconds",0)),
                    "candidate_turns":op.get("candidate_turns",0),"selected_turns":op.get("selected_turns",0),
                    "selected_memory_tokens":op.get("selected_memory_tokens",0),"ranker_escalated":rank.get("ranker_escalated"),
                    "ranker_status":rank.get("status"),"ranker_calls":int(float(rank.get("rank_input_tokens",0) or 0)>0),
                    "gate_escalations":int(rank.get("ranker_escalated") is True),"gate_skips":int(rank.get("skip_listwise") is True),
                    "ranker_embedding_cache_hits":rank.get("embedding_cache_hits",0),"ranker_embedding_cache_misses":rank.get("embedding_cache_misses",0),
                    "retrieval_operations":int(bool(op.get("rag_retrieval_active",route.get("rag_retrieval_active")))),
                    "router_api_calls":op.get("router_api_calls",0),"router_api_tokens":op.get("router_api_tokens",0),
                    "activated_agent_count":len(activated),"knowledge_agent_active":int("knowledge" in activated),
                    "memory_agent_active":int("memory" in activated),"profile_agent_active":int("ocean" in activated),
                    "runtime_graph_event_count":len(runtime_events),"tool_calls":tool_calls,
                    "offline_embedding_cache_hits":int(trace.get("offline_embedding_cache_hits",0) or 0),
                    "offline_embedding_cache_misses":len(response.get("indexing_calls",[]) or []),
                    "route":trace.get("phase5c_router_binding") or route.get("router")}
                for name,v in metrics.items():
                    if name in ("ranker_status","route") or v is None:continue
                    if isinstance(v,(int,float,bool)):measurements[arm][name].append(float(v))
        per_rep[rep]={arm:{"accuracy":float(np.mean(vals)) if vals else None,"scored":len(vals)} for arm,vals in arms.items()}
        for cid in case_ids:
            vals={a:scores.get((cid,a),{}).get("official_prompt_accuracy") for a in ARM_IDS}
            if any(v is None for v in vals.values()):continue
            a,b,c,d=(float(vals[x]) for x in ARM_IDS)
            raw_pairs.append((cid,rep,(b-a+d-c)/2,(c-a+d-b)/2,(d-c)-(b-a)))
    # First average repetitions within a case; then resample cases.
    case_effects={}
    for cid,rep,re,ge,ix in raw_pairs:
        row=case_effects.setdefault(cid,defaultdict(list));row["router"].append(re);row["gate"].append(ge);row["interaction"].append(ix)
    effects={name:_boot([float(np.mean(case_effects[cid][name])) for cid in sorted(case_effects)])
             for name in ("router","gate","interaction")}
    per_rep_effects={}
    for rep in REPS:
        rep_rows=[row for row in raw_pairs if row[1]==rep]
        per_rep_effects[rep]={name:_boot([value for _,_,*values in rep_rows
            for value in [values[{"router":0,"gate":1,"interaction":2}[name]]]])
            for name in ("router","gate","interaction")}
    paired_distributions={}
    for label,left,right in (("B_vs_A","A_fixed_standard","B_dynamic_standard"),
        ("C_vs_A","A_fixed_standard","C_fixed_gate_v3"),("D_vs_B","B_dynamic_standard","D_dynamic_gate_v3"),
        ("D_vs_C","C_fixed_gate_v3","D_dynamic_gate_v3")):
        deltas=[]
        for cid in sorted(set(score_by[left])&set(score_by[right])):
            if score_by[left][cid] and score_by[right][cid]:
                deltas.append(float(np.mean(score_by[right][cid])-np.mean(score_by[left][cid])))
        paired_distributions[label]={"mean_case_paired_accuracy_difference":float(np.mean(deltas)) if deltas else None,
            "ci95_case_clustered":_boot(deltas),"wins":sum(x>0 for x in deltas),"ties":sum(x==0 for x in deltas),"losses":sum(x<0 for x in deltas)}
    pooled={}
    for arm in ARM_IDS:
        values=score_by[arm]
        per_case=[float(np.mean(values[c])) for c in values if values[c]]
        pooled[arm]={"official_accuracy":_boot(per_case),"case_count":len(per_case),
            "case_accuracy_sd":float(np.std(per_case,ddof=1)) if len(per_case)>1 else None,
            "mean_eligible_evidence_recall":None}
        evidence=[]
        for rep in REPS:
            sc=_scores(runs[rep])
            evidence += [float(sc[(cid,arm)]["eligible_evidence_recall"]) for cid in case_ids
                         if (cid,arm) in sc and sc[(cid,arm)].get("eligible_evidence_recall") is not None]
        pooled[arm]["mean_eligible_evidence_recall"]=float(np.mean(evidence)) if evidence else None
        pooled[arm]["mean_work_metrics"]={k:float(np.mean(measurements[arm][k])) if measurements[arm][k] else None
            for k in ("input_tokens","output_tokens","reasoning_tokens","embedding_tokens","provider_tokens","offline_indexing_tokens",
                "requests","latency_seconds","candidate_turns","selected_turns","selected_memory_tokens","ranker_calls",
                "gate_escalations","gate_skips",
                "ranker_embedding_cache_hits","ranker_embedding_cache_misses",
                "retrieval_operations","router_api_calls","router_api_tokens","activated_agent_count","knowledge_agent_active",
                "memory_agent_active","profile_agent_active","runtime_graph_event_count","tool_calls",
                "offline_embedding_cache_hits","offline_embedding_cache_misses")}
    category_effects={}
    for cat in sorted(set(categories.values())):
        ids=[cid for cid in case_effects if categories.get(cid)==cat]
        category_effects[cat]={name:_boot([float(np.mean(case_effects[cid][name])) for cid in ids])
                               for name in ("router","gate","interaction")}
    result={"status":"complete" if all(x["missing_score_pairs"]==0 and x["missing_response_pairs"]==0 for x in integrity) else "incomplete",
        "design":"2x2 fixed/evidence router x standard/V3 adaptive memory gate; B2 exposed development only",
        "case_cluster_count":len(case_effects),"case_repetitions":len(REPS),"per_rep_accuracy":per_rep,
        "pooled_by_arm":pooled,"factorial_effects":effects,"factorial_effects_by_repetition":per_rep_effects,
        "paired_case_win_tie_loss":paired_distributions,"category_effects":category_effects,
        "case_category_sha256":file_hash(p7.P5C/"B2/cases.jsonl"),"integrity":integrity,
        "notes":["Effects are descriptive mechanism estimates on exposed cases, not independent validation.",
            "Router effect=(B-A+D-C)/2; Gate effect=(C-A+D-B)/2; interaction=(D-C)-(B-A).",
            "CI resamples case clusters after averaging repeated generations within case.",
            "All factorial arms used cold per-case embedding caches.",
            "Activated agents, route operations, provider calls, and memory/ranker operations come from saved runtime traces; database query totals and device-local overhead are not exposed by the frozen adapter and are not inferred."]}
    OUT_ANALYSIS.mkdir(parents=True,exist_ok=True);write_json(OUT_ANALYSIS/"factorial_analysis.json",result)
    print(json.dumps(result,indent=2));return result


if __name__=="__main__":analyze()
