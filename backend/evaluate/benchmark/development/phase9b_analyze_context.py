"""Analyze Phase 9B synthetic context studies by base-family clusters."""
from __future__ import annotations
import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development.phase9b_context_study import OUT,REPS,ARMS,native_cases,direct_cases
from backend.evaluate.unified.core import runtime_input,file_hash,write_json

OUT_ANALYSIS=OUT

def _bootstrap(values,seed=154,n=10000):
    x=np.asarray(values,dtype=float)
    if not len(x):return {"family_clusters":0,"mean":None,"ci95":None}
    rng=np.random.Generator(np.random.PCG64(seed));boot=np.empty(n)
    for st in range(0,n,256):
        z=min(256,n-st);idx=rng.integers(0,len(x),size=(z,len(x)));boot[st:st+z]=x[idx].mean(axis=1)
    return {"family_clusters":len(x),"mean":float(x.mean()),"ci95":[float(np.quantile(boot,.025,method="lower")),float(np.quantile(boot,.975,method="higher"))],"seed":seed,"iterations":n}

def analyze(study):
    if study not in ("native","direct"):raise ValueError(study)
    root=OUT/study; score_path=root/"research_quality_scores_all.json"
    data=json.loads(score_path.read_text(encoding="utf-8"));rows=data["rows"]
    cases=native_cases() if study=="native" else direct_cases();by_case={c["case_id"]:c for c in cases}
    # The allowlisted runtime projection excludes reference, condition labels, facts, and injected-context metadata.
    hidden_keys={"reference","research_condition","research_family","research_context","research_tag","research_evidence_available","research_target_session_ids"}
    runtime_integrity=all(not(hidden_keys & set(runtime_input(c))) for c in cases)
    values=defaultdict(list);work=defaultdict(list);quality_by_condition=defaultdict(list)
    for row in rows:
        arm=row["configuration"];cond=row["condition"];fam=row["family"]
        values[(fam,cond,arm)].append(row.get("quality_mean_0_3"))
        quality_by_condition[(cond,arm)].append(row.get("quality_mean_0_3"))
        work[(cond,arm)].append(row.get("effective_context_and_work",{}))
    families=sorted({c["research_family"] for c in cases})
    conds=sorted({c["research_condition"] for c in cases})
    dynamic,fixed=ARMS[1],ARMS[0]
    per_family={}
    for fam in families:
        fam_scores={}
        for cond in conds:
            for arm in ARMS:
                vals=[v for v in values[(fam,cond,arm)] if v is not None]
                fam_scores[(cond,arm)]=float(np.mean(vals)) if vals else None
        per_family[fam]=fam_scores
    # Positive primary effect means Dynamic loses less quality under noise than Fixed.
    primary_deltas=[]
    for fam in families:
        lr_d=per_family[fam].get(("long_relevant",dynamic));lr_f=per_family[fam].get(("long_relevant",fixed))
        noise_d=[per_family[fam].get((c,dynamic)) for c in ("long_hard_negative","long_repeated")]
        noise_f=[per_family[fam].get((c,fixed)) for c in ("long_hard_negative","long_repeated")]
        if None not in [lr_d,lr_f,*noise_d,*noise_f]:
            primary_deltas.append((float(np.mean(noise_d))-lr_d)-(float(np.mean(noise_f))-lr_f))
    primary=_bootstrap(primary_deltas)
    primary["practical_threshold_points"]=0.10
    primary["supported_by_registered_rule"]=bool(primary["mean"] is not None and primary["mean"]>=.10 and primary["ci95"][0]>0)
    condition_summary={}
    for cond in conds:
        condition_summary[cond]={}
        for arm in ARMS:
            q=[x for x in quality_by_condition[(cond,arm)] if x is not None]
            ws=work[(cond,arm)]
            def mean(key):
                x=[float(w[key]) for w in ws if w.get(key) is not None]
                return float(np.mean(x)) if x else None
            condition_summary[cond][arm]={"quality_mean_0_3":float(np.mean(q)) if q else None,
                "scored":len(q),"actual_dialogue_input_tokens_mean":mean("actual_dialogue_input_tokens"),
                "available_history_tokens_mean":mean("available_history_tokens"),"direct_context_tokens_mean":mean("constructed_direct_context_tokens"),
                "injected_context_tokens_mean":mean("injected_context_tokens"),"injection_hash_verified_count":sum(bool(w.get("injected_context_hash_verified")) for w in ws),
                "selected_target_evidence_fraction_mean":mean("selected_target_evidence_fraction"),
                "candidate_turns_mean":mean("candidate_turns"),"selected_turns_mean":mean("selected_turns"),
                "selected_memory_tokens_mean":mean("selected_memory_tokens"),"provider_tokens_mean":mean("provider_tokens"),
                "provider_requests_mean":mean("provider_requests"),"tool_calls_mean":mean("tool_calls"),
                "router_api_calls_mean":mean("router_api_calls"),"router_api_tokens_mean":mean("router_api_tokens"),
                "retrieval_operations_mean":mean("retrieval_operations"),"activated_agent_count_mean":mean("activated_agent_count"),
                "offline_embedding_cache_hits_mean":mean("offline_embedding_cache_hits"),
                "offline_embedding_cache_misses_mean":mean("offline_embedding_cache_misses"),
                "knowledge_agent_activation_rate":float(np.mean([bool(w.get("source_agent_activation",{}).get("knowledge")) for w in ws])) if ws else None,
                "memory_agent_activation_rate":float(np.mean([bool(w.get("source_agent_activation",{}).get("memory")) for w in ws])) if ws else None,
                "profile_agent_activation_rate":float(np.mean([bool(w.get("source_agent_activation",{}).get("profile")) for w in ws])) if ws else None,
                "graph_runtime_event_count_mean":mean("graph_runtime_event_count"),"ranker_calls_mean":mean("ranker_calls"),
                "gate_escalations_mean":mean("gate_escalations"),"gate_skips_mean":mean("gate_skips"),
                "latency_p95_seconds":float(np.percentile([w["latency_seconds"] for w in ws if w.get("latency_seconds") is not None],95)) if any(w.get("latency_seconds") is not None for w in ws) else None}
    interaction_by_family={fam:primary_deltas[i] for i,fam in enumerate([f for f in families if all(per_family[f].get((c,a)) is not None for c in ("long_relevant","long_hard_negative","long_repeated") for a in ARMS)])} if primary_deltas else {}
    # Direct context delivery and length/position manipulation checks use Dialogue-boundary measurements.
    manipulation={"applicable":study=="direct"}
    if study=="direct":
        checks=[];pos=[];means=defaultdict(list)
        for row in rows:
            w=row.get("effective_context_and_work",{});cond=row["condition"]
            if cond in ("short_clean","long_relevant","long_hard_negative","hard_negative_beginning","hard_negative_middle","hard_negative_end","long_repeated","long_irrelevant","superseded_conflict","evidence_absent"):
                checks.append(bool(w.get("injected_context_hash_verified")) and bool(w.get("dialogue_prompt_hashes")))
            means[(row["family"],row["configuration"],cond)].append(w.get("actual_dialogue_input_tokens"))
        short=[];long=[];position_ratios=[]
        for fam in families:
            for arm in ARMS:
                s=[x for x in means[(fam,arm,"short_clean")] if x is not None]
                l=[x for x in means[(fam,arm,"long_relevant")] if x is not None]
                if s and l:short.extend(s);long.extend(l)
                pc=[np.mean([x for x in means[(fam,arm,c)] if x is not None]) for c in ("hard_negative_beginning","hard_negative_middle","hard_negative_end")]
                if all(x>0 for x in pc):position_ratios.append((max(pc)-min(pc))/np.mean(pc))
        matched_conditions=("long_irrelevant","long_hard_negative","long_repeated","hard_negative_beginning",
            "hard_negative_middle","hard_negative_end","superseded_conflict","evidence_absent")
        context_means=defaultdict(list)
        for row in rows:
            w=row.get("effective_context_and_work",{})
            context_means[(row["family"],row["configuration"],row["condition"])].append(w.get("injected_context_tokens"))
        matched_spreads=[]
        for fam in families:
            for arm in ARMS:
                ref=[x for x in context_means[(fam,arm,"long_relevant")] if x is not None]
                for cond in matched_conditions:
                    vals=[x for x in context_means[(fam,arm,cond)] if x is not None]
                    if ref and vals:
                        matched_spreads.append(abs(float(np.mean(vals))-float(np.mean(ref)))/max(1.0,float(np.mean(ref))))
        avg_delta=float(np.mean(long)-np.mean(short)) if short and long else None
        max_position_diff=max(position_ratios) if position_ratios else None
        max_matched_diff=max(matched_spreads) if matched_spreads else None
        manipulation={"applicable":True,"all_dialogue_inputs_had_matching_injected_context_hash":bool(checks) and all(checks),
            "verified_dialogue_manipulations":sum(checks),"expected_dialogue_manipulations":len(checks),
            "mean_long_relevant_minus_short_dialogue_tokens":avg_delta,
            "long_context_800_token_threshold_passed":bool(avg_delta is not None and avg_delta>=800),
            "max_within_family_position_token_spread_fraction":max_position_diff,
            "position_context_within_two_percent":bool(max_position_diff is not None and max_position_diff<=.02),
            "matched_long_context_conditions":list(matched_conditions),
            "matched_long_context_pairs_checked":len(matched_spreads),
            "max_family_condition_injected_context_spread_fraction_vs_long_relevant":max_matched_diff,
            "all_long_context_conditions_within_two_percent_of_relevant":bool(len(matched_spreads)==len(families)*len(ARMS)*len(matched_conditions) and max_matched_diff is not None and max_matched_diff<=.02),
            "conditions_are_separate_from_native_study":True}
    rep_counts={rep:sum(1 for row in rows if row.get("replicate")==rep) for rep in REPS}
    result={"status":"complete" if all(rep_counts[r]==len(cases)*len(ARMS) for r in REPS) else "incomplete",
        "study":study,"base_family_count":len(families),"condition_count":len(conds),"replicate_count":len(REPS),
        "case_count":len(cases),"scored_rows":len(rows),"rows_per_repetition":rep_counts,
        "primary_architecture_by_interference_effect":primary,"condition_summary":condition_summary,
        "manipulation_check":manipulation,"runtime_label_separation_verified":runtime_integrity,
        "judge_cost":{"requests":sum(r.get("external_judge_usage",{}).get("requests",0) for r in rows),
            "input_tokens":sum(r.get("external_judge_usage",{}).get("input_tokens",0) for r in rows),
            "output_tokens":sum(r.get("external_judge_usage",{}).get("output_tokens",0) for r in rows),
            "estimated_cost_usd":sum(r.get("external_judge_usage",{}).get("estimated_cost_usd",0) for r in rows)},
        "case_file_sha256":file_hash(root/"cases.jsonl"),"scorer_sha256":data.get("scorer_sha256"),
        "notes":["Eight families are the inferential clusters; variants and repeated generations are not independent.",
            "B3 quality-2.0.0 is a research quality rubric, not clinical or user validation.",
            "The native study uses available conversational history; the direct study injects synthetic context after retrieval and is not pooled with native execution.",
            "Direct-study user messages contain an opaque case-reference token for context binding; it reveals no condition or answer, but it is a small shared prompt marker and a scope limitation.",
            "A failed direct manipulation check voids overload conclusions; report the failed delivery explicitly.",
            "Activated source agents and graph runtime events are instrumented; Neo4j query counts and device-local CPU/memory overhead are not exposed by the frozen adapter and are not inferred."]}
    write_json(root/"analysis.json",result);print(json.dumps(result,indent=2));return result

if __name__=="__main__":analyze(sys.argv[1])
