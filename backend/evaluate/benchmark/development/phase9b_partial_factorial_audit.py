"""Noninferential audit of the quota-stopped Phase 9B factorial checkpoint."""
from __future__ import annotations
import json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development.phase9b_factorial import ARM_IDS,OUT
from backend.evaluate.benchmark.development.phase5c_unified import _estimate_cost
from backend.evaluate.unified.core import digest,file_hash,write_json

RUN=OUT/"p9b_factorial_r1"/"run"

def audit():
    manifest=json.loads((RUN/"manifest.json").read_text(encoding="utf-8"))
    responses=[json.loads(p.read_text(encoding="utf-8")) for p in (RUN/"responses").glob("*.json")]
    failures=[json.loads(p.read_text(encoding="utf-8")) for p in (RUN/"failures").glob("*.json")]
    by_arm={a:{} for a in ARM_IDS}
    for row in responses:by_arm[row["configuration"]][row["case_id"]]=row
    common=set.intersection(*(set(by_arm[a]) for a in ARM_IDS)) if all(by_arm.values()) else set()
    metrics={}
    for arm in ARM_IDS:
        rows=[by_arm[arm][cid] for cid in common]
        use=[r.get("usage",{}) or {} for r in rows]
        route=[r.get("trace",{}).get("route",{}) or {} for r in rows]
        ops=[r.get("operational_metrics",{}) or {} for r in route]
        rank=[o.get("memory_ranking",{}) or {} for o in ops]
        agents=[set(x.get("activated_agents",[]) or []) for x in route]
        indexing=[c for r in rows for c in (r.get("indexing_calls",[]) or [])]
        runtime_calls=[c for r in rows for c in (r.get("calls",[]) or [])]
        costs=[_estimate_cost((r.get("calls",[]) or [])+(r.get("indexing_calls",[]) or [])) for r in rows]
        lat=[float(u.get("end_to_end_seconds",0) or 0) for u in use]
        count=len(rows)
        def m(values):return float(np.mean(values)) if values else None
        metrics[arm]={"complete_case_rows":count,
            "mean_runtime_provider_tokens_per_case":m([sum(int(u.get(k,0) or 0) for k in ("input_tokens","output_tokens","embedding_tokens")) for u in use]),
            "mean_offline_indexing_embedding_tokens_per_case":m([sum(int(c.get("embedding_tokens",0) or 0) for c in (r.get("indexing_calls",[]) or [])) for r in rows]),
            "mean_runtime_requests_per_case":m([int(u.get("api_requests",0) or 0) for u in use]),
            "offline_indexing_requests_per_case":len(indexing)/count if count else None,
            "mean_end_to_end_latency_seconds":m(lat),"p95_end_to_end_latency_seconds":float(np.percentile(lat,95)) if lat else None,
            "mean_candidate_turns":m([float(o.get("candidate_turns",0) or 0) for o in ops]),
            "mean_selected_turns":m([float(o.get("selected_turns",0) or 0) for o in ops]),
            "listwise_ranker_requests":sum(float(r.get("rank_input_tokens",0) or 0)>0 for r in rank),
            "gate_escalations":sum(r.get("ranker_escalated") is True for r in rank),
            "gate_fast_path_skips":sum(r.get("skip_listwise") is True for r in rank),
            "retrieval_active_cases":sum(bool(o.get("rag_retrieval_active",x.get("rag_retrieval_active"))) for o,x in zip(ops,route)),
            "knowledge_memory_profile_all_activated_cases":sum({"knowledge","memory","ocean"}.issubset(a) for a in agents),
            "activated_agent_sets":dict(Counter("|".join(sorted(a)) for a in agents)),
            "mean_graph_runtime_events":m([len(x.get("runtime_trace",[]) or []) for x in route]),
            "offline_embedding_cache_hits":sum(int(r.get("trace",{}).get("offline_embedding_cache_hits",0) or 0) for r in rows),
            "estimated_runtime_cost_usd":sum(x for x in costs if x is not None) if all(x is not None for x in costs) else None,
            "runtime_provider_requests_total":sum(int(u.get("api_requests",0) or 0) for u in use),
            "offline_indexing_requests_total":len(indexing),"runtime_provider_tokens_total":sum(sum(int(u.get(k,0) or 0) for k in ("input_tokens","output_tokens","embedding_tokens")) for u in use),
            "offline_indexing_embedding_tokens_total":sum(int(c.get("embedding_tokens",0) or 0) for c in indexing),
            "provider_call_rows":len(runtime_calls)}
    result={"experiment":"P9B-FACT-B2-001","status":"partial_execution_diagnostics_only_unscored",
        "replicate":"p9b_factorial_r1","run_manifest_signature":manifest["signature"],
        "run_manifest_sha256":file_hash(RUN/"manifest.json"),"case_file_sha256":manifest["identity"]["case_jsonl_sha256"],
        "successful_response_count":len(responses),"expected_response_count":manifest["expected"],
        "common_complete_case_clusters":len(common),"complete_case_id_set_sha256":digest(sorted(common)),
        "score_files":len(list((RUN/"scores").glob("*.json"))),"scored_cases":0,
        "failure_attempt_count":len(failures),"unique_failed_pairs":len({(r["case_id"],r["configuration"]) for r in failures}),
        "per_arm":metrics,"sampling_boundary":"The collector processed the frozen case list in order and stopped after a quota outage; these 44 common cases form an incomplete prefix, not a randomized or independently sampled cohort.",
        "prohibited_inference":"No quality, accuracy, noninferiority, causal architecture, or general resource-saving conclusion is drawn from this unscored incomplete checkpoint. Metrics only demonstrate instrumentation and observed work on the successfully completed subset.",
        "provider_failure":"HTTP 429 credit_balance_exhausted","protected_partitions_opened":False}
    for gate_arm,standard in ((ARM_IDS[2],ARM_IDS[0]),(ARM_IDS[3],ARM_IDS[1])):
        base=metrics[standard]["mean_runtime_provider_tokens_per_case"];cand=metrics[gate_arm]["mean_runtime_provider_tokens_per_case"]
        base_all=base+metrics[standard]["mean_offline_indexing_embedding_tokens_per_case"]
        cand_all=cand+metrics[gate_arm]["mean_offline_indexing_embedding_tokens_per_case"]
        result.setdefault("within_subset_work_differences",{})[f"{gate_arm}_vs_{standard}"]={
            "runtime_token_saving_fraction":1-cand/base if base else None,
            "runtime_plus_cold_indexing_token_saving_fraction":1-cand_all/base_all if base_all else None,
            "noninferential":True,"subset_cases":len(common)}
    write_json(RUN/"partial_execution_diagnostics.json",result)
    print(json.dumps(result,indent=2));return result

if __name__=="__main__":audit()
