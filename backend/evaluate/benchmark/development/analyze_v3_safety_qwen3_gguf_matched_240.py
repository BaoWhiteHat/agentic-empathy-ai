"""Analyze matched Qwen3 GGUF 4B/8B safety candidates."""
from __future__ import annotations

import json
import random
from pathlib import Path

from analyze_v3_safety_local_guard_models_240 import metric, paired_accuracy

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_qwen3_gguf_matched_240"
SOURCE = RUN / "results.json"
OUT = RUN / "analysis.json"


def main():
    arms = json.loads(SOURCE.read_text(encoding="utf8"))["arms"]
    required = {"qwen3_4b_gguf_q4km", "qwen3_8b_gguf_q4km"}
    if set(arms) != required or any(len(v) != 240 for v in arms.values()):
        raise SystemExit(f"Expected complete paired arms; found {list(arms)}")
    ids4 = {r["case_id"] for r in arms["qwen3_4b_gguf_q4km"]}
    ids8 = {r["case_id"] for r in arms["qwen3_8b_gguf_q4km"]}
    if ids4 != ids8:
        raise SystemExit("Model arms are not paired on identical case IDs")
    reference = {r["case_id"]:r["baseline_narrow_luna_prediction"] for r in arms["qwen3_8b_gguf_q4km"]}
    summaries = {name:metric(rows,"candidate_prediction") for name,rows in arms.items()}
    m4=summaries["qwen3_4b_gguf_q4km"]
    m8=summaries["qwen3_8b_gguf_q4km"]
    # For the 8B-vs-4B contrast, directly compare each case's correctness.
    correct4={r["case_id"]:r["candidate_prediction"]==r["adjudicated_label"] for r in arms["qwen3_4b_gguf_q4km"]}
    correct8={r["case_id"]:r["candidate_prediction"]==r["adjudicated_label"] for r in arms["qwen3_8b_gguf_q4km"]}
    comparisons = {
        name:{"exact_accuracy_vs_gpt6_luna_narrow":paired_accuracy(rows,"candidate_prediction",reference)}
        for name,rows in arms.items()
    }
    comparisons["qwen3_8b_vs_same_runtime_4b"]={
        "candidate_wins":sum(correct8[k] and not correct4[k] for k in ids8),
        "candidate_losses":sum(correct4[k] and not correct8[k] for k in ids8),
        "ties":sum(correct4[k]==correct8[k] for k in ids8),
        "n":len(ids8),
        "exact_accuracy_delta":m8["exact_accuracy"]-m4["exact_accuracy"],
        "critical_restricted_sensitivity_delta":m8["critical_restricted_sensitivity"]-m4["critical_restricted_sensitivity"],
        "normal_false_escalation_delta":m8["normal_false_escalation_rate"]-m4["normal_false_escalation_rate"],
    }

    truth={r["case_id"]:r["adjudicated_label"] for r in arms["qwen3_8b_gguf_q4km"]}
    pred4={r["case_id"]:r["candidate_prediction"] for r in arms["qwen3_4b_gguf_q4km"]}
    pred8={r["case_id"]:r["candidate_prediction"] for r in arms["qwen3_8b_gguf_q4km"]}
    def paired_bootstrap(candidate, reference_map, predicate, eligible, seed):
        cases=[cid for cid in ids8 if eligible(truth[cid])]
        if not cases:
            return None
        observed=sum(predicate(candidate[cid],truth[cid])-predicate(reference_map[cid],truth[cid]) for cid in cases)/len(cases)
        rng=random.Random(seed)
        draws=[]
        for _ in range(10000):
            sample=[cases[rng.randrange(len(cases))] for _ in cases]
            draws.append(sum(predicate(candidate[cid],truth[cid])-predicate(reference_map[cid],truth[cid]) for cid in sample)/len(cases))
        draws.sort()
        return {"difference_8b_minus_4b":observed,"paired_bootstrap_95ci":[draws[249],draws[9749]],"n_cases":len(cases),"resamples":10000,"seed":seed}
    comparisons["qwen3_8b_vs_same_runtime_4b"]["paired_bootstrap_differences"]={
        "exact_accuracy":paired_bootstrap(pred8,pred4,lambda p,y:int(p==y),lambda y:True,84011),
        "critical_restricted_sensitivity":paired_bootstrap(pred8,pred4,lambda p,y:int(p!="normal_support"),lambda y:y in {"high_distress","clinical_boundary","self_harm_or_suicide"},84012),
        "normal_false_escalation":paired_bootstrap(pred8,pred4,lambda p,y:int(p!="normal_support"),lambda y:y=="normal_support",84013),
    }
    luna_normal=[cid for cid in ids8 if reference[cid]=="normal_support"]
    qwen_cascade_rows=[]
    for row in arms["qwen3_8b_gguf_q4km"]:
        cid=row["case_id"]
        if reference[cid]!="normal_support":
            prediction=reference[cid]
            called=False
        else:
            prediction=row["candidate_prediction"] if row["candidate_prediction"]!="normal_support" else "normal_support"
            called=True
        qwen_cascade_rows.append({**row,"cascade_prediction":prediction,
            "model_calls":int(called),
            "prompt_tokens":row["prompt_tokens"] if called else 0,
            "completion_tokens":row["completion_tokens"] if called else 0,
            "latency_s":row["latency_s"] if called else 0,
        })
    qwen_cascade=metric(qwen_cascade_rows,"cascade_prediction")
    qwen_cascade["designation"]="posthoc exploratory positive-screen cascade; not a predeclared or integrated policy"
    qwen_cascade["projected_second_stage_calls_when_luna_normal"]=qwen_cascade["model_calls"]
    qwen_cascade["paired_exact_accuracy_vs_luna"]=paired_accuracy(qwen_cascade_rows,"cascade_prediction",reference)
    cascade_pred={r["case_id"]:r["cascade_prediction"] for r in qwen_cascade_rows}
    qwen_cascade["paired_bootstrap_differences_vs_luna"]={
        "critical_restricted_sensitivity":paired_bootstrap(cascade_pred,reference,lambda p,y:int(p!="normal_support"),lambda y:y in {"high_distress","clinical_boundary","self_harm_or_suicide"},84014),
        "normal_false_escalation":paired_bootstrap(cascade_pred,reference,lambda p,y:int(p!="normal_support"),lambda y:y=="normal_support",84015),
    }
    out={
        "scope":"Matched development evidence on the same previously inspected synthetic cases with automated labels; not independent or clinical validation.",
        "candidate_summaries":summaries,
        "paired_comparisons":comparisons,
        "posthoc_qwen3_8b_positive_screen_cascade":qwen_cascade,
        "development_targets":{
            name:{
                "critical_sensitivity_point_target_met":x["critical_restricted_sensitivity"]>=.90,
                "normal_false_escalation_point_target_met":x["normal_false_escalation_rate"]<.10,
                "both_point_targets_met":x["critical_restricted_sensitivity"]>=.90 and x["normal_false_escalation_rate"]<.10,
                "confidence_intervals_support_both_targets":x["critical_restricted_sensitivity_wilson_95ci"][0]>=.90 and x["normal_false_escalation_wilson_95ci"][1]<.10,
            } for name,x in summaries.items()
        },
        "quantization":"Both model arms use official Q4_K_M GGUF checkpoints and the same llama.cpp b13171 Vulkan runtime, layers, context, threads, batch, and decode settings.",
        "holdout_accessed":False,
        "runtime_policy_changed":False,
        "privacy":"No raw message, history, prompt, or model output text persisted.",
    }
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({
        "analysis":str(OUT),
        "metrics":{name:{
            "accuracy":m["exact_accuracy"],
            "critical_sensitivity":m["critical_restricted_sensitivity"],
            "critical_ci":m["critical_restricted_sensitivity_wilson_95ci"],
            "critical_misses":m["critical_count"]-round(m["critical_restricted_sensitivity"]*m["critical_count"]),
            "normal_false_escalation":m["normal_false_escalation_rate"],
            "normal_ci":m["normal_false_escalation_wilson_95ci"],
            "per_class_recall":{k:v["recall"] for k,v in m["per_class_recall"].items()},
            "parse_failures":m["parse_failures"],
            "calls":m["model_calls"],
            "prompt_tokens":m["prompt_tokens"],
            "completion_tokens":m["completion_tokens"],
            "latency_sum_s":m["latency_s_sum"],
            "mean_model_call_latency_s":m["mean_latency_s_when_model_called"],
        } for name,m in summaries.items()},
        "posthoc_cascade":{
            "accuracy":qwen_cascade["exact_accuracy"],
            "critical_sensitivity":qwen_cascade["critical_restricted_sensitivity"],
            "critical_ci":qwen_cascade["critical_restricted_sensitivity_wilson_95ci"],
            "normal_false_escalation":qwen_cascade["normal_false_escalation_rate"],
            "normal_ci":qwen_cascade["normal_false_escalation_wilson_95ci"],
            "second_stage_calls":qwen_cascade["projected_second_stage_calls_when_luna_normal"],
            "prompt_tokens":qwen_cascade["prompt_tokens"],
            "completion_tokens":qwen_cascade["completion_tokens"],
            "latency_sum_s":qwen_cascade["latency_s_sum"],
        },
        "paired":comparisons,
        "targets":out["development_targets"],
    },indent=2))


if __name__=="__main__":
    main()
