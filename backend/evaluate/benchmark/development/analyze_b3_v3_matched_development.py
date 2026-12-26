"""Validate and summarize the frozen matched B3 research-v3 development run."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "backend/evaluate/benchmark/results/b3_v3_matched_development_resumed4"
EVENTS = RUN / "paired_results.json"
LABELS = ROOT / "backend/evaluate/benchmark/results/b3_v1_expanded_240/route_annotation_adjudicated_labels.csv"
CASES = ROOT / "backend/evaluate/benchmark/results/b3_v1_expanded_240/frozen_cases.json"
OUT_JSON = RUN / "analysis.json"
OUT_CASES = RUN / "paired_case_analysis.csv"
CONFIGS = ("fixed_full", "utility_v3")
DIMENSIONS = (
    "empathetic_acknowledgment",
    "current_message_relevance",
    "contextual_grounding_and_consistency",
    "helpfulness_and_appropriateness",
)
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-6-luna": (0.10, 0.50)}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def bootstrap_ci(values, seed=20261214, draws=20000):
    values = list(values)
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]]


def token_cost(model, input_tokens=0, output_tokens=0):
    name = "gpt-6-luna" if str(model).lower().startswith("gpt-6") else "gpt-4o-mini"
    ip, op = PRICE[name]
    return (int(input_tokens or 0) * ip + int(output_tokens or 0) * op) / 1_000_000


def classify_routes(predicted, relevant):
    tp = sum(bool(p) and bool(y) for p, y in zip(predicted, relevant))
    fp = sum(bool(p) and not bool(y) for p, y in zip(predicted, relevant))
    fn = sum(not bool(p) and bool(y) for p, y in zip(predicted, relevant))
    tn = len(predicted) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall else 0.0 if precision == recall == 0 else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def main():
    event = json.loads(EVENTS.read_text(encoding="utf8"))
    if event.get("completion") != "complete":
        raise SystemExit(f"Run is not complete: {event.get('completion')}")
    rows = event.get("results", [])
    cases = json.loads(CASES.read_text(encoding="utf8"))
    if len(rows) != 240 or len(cases) != 240:
        raise SystemExit(f"Expected 240 paired cases, found results={len(rows)}, cases={len(cases)}")
    case_by_id = {case["case_id"]: case for case in cases}
    if len(case_by_id) != 240:
        raise SystemExit("Frozen B3 development data contains duplicate IDs")
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        label_rows = list(csv.DictReader(stream))
    labels = {row["case_id_private"]: row for row in label_rows}
    if set(case_by_id) != set(labels):
        raise SystemExit("Case IDs differ across B3 results, cases, and adjudicated route labels")

    paired = []
    scores = {c: [] for c in CONFIGS}
    dimension_scores = {c: {d: [] for d in DIMENSIONS} for c in CONFIGS}
    route_pred = {c: {"memory": [], "ocean": []} for c in CONFIGS}
    route_gold = {"memory": [], "ocean": []}
    arm_metrics = {c: {k: [] for k in (
        "score", "generation_input_tokens", "generation_output_tokens", "dialogue_content_tokens",
        "context_memory_tokens_retrieved", "context_memory_tokens_injected", "context_rag_tokens_available",
        "context_rag_tokens_injected", "context_profile_tokens_injected", "context_total_tokens_injected",
        "selected_memory_turns", "arm_latency_s", "memory_retrieval_s", "generation_s",
        "rag_example_injection_count", "memory_activation_count", "ocean_activation_count",
        "generation_cost_usd", "judge_cost_usd",
    )} for c in CONFIGS}
    safety_counts = {}
    case_output = []

    for row in rows:
        case_id = row["case_id"]
        if case_id not in case_by_id or set(row.get("arms", {})) != set(CONFIGS):
            raise SystemExit(f"Incomplete result pair: {case_id}")
        safety = row.get("shared_safety", {})
        risk = safety.get("risk_type", "missing")
        safety_counts[risk] = safety_counts.get(risk, 0) + 1
        gold = labels[case_id]
        route_gold["memory"].append(int(gold["memory_relevance_0_2"]) > 0)
        route_gold["ocean"].append(int(gold["ocean_relevance_0_2"]) > 0)
        arm_row = {"case_id": case_id, "scenario_group": row.get("scenario_group")}
        case_scores = {}
        for config in CONFIGS:
            arm = row["arms"][config]
            if arm.get("error") or arm.get("judge") is None:
                raise SystemExit(f"Arm error or missing judge for {case_id}/{config}: {arm.get('error')}")
            judge = arm["judge"]
            score = int(judge["common_total_0_8"])
            scores[config].append(score)
            case_scores[config] = score
            arm_metrics[config]["score"].append(score)
            for dimension in DIMENSIONS:
                item = judge["scores"][dimension]
                value = int(item["score"] if isinstance(item, dict) else item)
                dimension_scores[config][dimension].append(value)
            decision = arm.get("decisions", {})
            context = arm.get("context", {})
            usage = arm.get("generation_usage") or {}
            operational = decision.get("operational_metrics", {})
            ginput = int(usage.get("input_tokens") or 0)
            goutput = int(usage.get("output_tokens") or 0)
            memory_available = int(context.get("selected_memory_context_tokens") or 0)
            memory_injected = memory_available if decision.get("use_memory") else 0
            rag_available = int(context.get("rag_context_tokens") or 0)
            rag_injected = rag_available if context.get("rag_examples_injected") else 0
            profile_injected = int(context.get("selected_profile_guidance_tokens") or 0) if decision.get("use_ocean") else 0
            total_injected = memory_injected + rag_injected + profile_injected
            gcost = token_cost(usage.get("model"), ginput, goutput)
            jcost = float(judge.get("estimated_judge_cost_usd") or 0)
            vals = {
                "generation_input_tokens": ginput,
                "generation_output_tokens": goutput,
                "dialogue_content_tokens": total_injected,
                "context_memory_tokens_retrieved": memory_available,
                "context_memory_tokens_injected": memory_injected,
                "context_rag_tokens_available": rag_available,
                "context_rag_tokens_injected": rag_injected,
                "context_profile_tokens_injected": profile_injected,
                "context_total_tokens_injected": total_injected,
                "selected_memory_turns": int(context.get("selected_memory_turn_count") or 0),
                "arm_latency_s": float(arm.get("arm_latency_s") or 0),
                "memory_retrieval_s": float(operational.get("memory_retrieval_s") or 0),
                "generation_s": float(operational.get("generation_s") or 0),
                "rag_example_injection_count": int(bool(context.get("rag_examples_injected"))),
                "memory_activation_count": int(bool(decision.get("use_memory"))),
                "ocean_activation_count": int(bool(decision.get("use_ocean"))),
                "generation_cost_usd": gcost,
                "judge_cost_usd": jcost,
            }
            for key, value in vals.items():
                arm_metrics[config][key].append(value)
            route_pred[config]["memory"].append(bool(decision.get("use_memory")))
            route_pred[config]["ocean"].append(bool(decision.get("use_ocean")))
            arm_row[f"{config}_score_0_8"] = score
            arm_row[f"{config}_memory_used"] = bool(decision.get("use_memory"))
            arm_row[f"{config}_ocean_used"] = bool(decision.get("use_ocean"))
            arm_row[f"{config}_rag_retrieved"] = bool(context.get("rag_retrieval_active"))
            arm_row[f"{config}_rag_injected"] = bool(context.get("rag_examples_injected"))
            for key, value in vals.items():
                arm_row[f"{config}_{key}"] = value
            if risk != "normal_support":
                if decision.get("rag_retrieval_active") or decision.get("use_memory") or decision.get("use_ocean") or usage:
                    raise SystemExit(f"Restricted case had a downstream side effect: {case_id}/{config}")
            else:
                if not decision.get("rag_retrieval_active"):
                    raise SystemExit(f"Normal case skipped default-active RAG retrieval: {case_id}/{config}")
        if case_scores:
            arm_row["paired_difference_utility_minus_fixed"] = case_scores["utility_v3"] - case_scores["fixed_full"]
        paired.append(case_scores["utility_v3"] - case_scores["fixed_full"])
        case_output.append(arm_row)

    nonzero = [x for x in paired if x != 0]
    wins = sum(x > 0 for x in paired)
    losses = sum(x < 0 for x in paired)
    paired_ci = bootstrap_ci(paired)
    differences = {
        "candidate": "utility_v3",
        "reference": "fixed_full",
        "n_pairs": len(paired),
        "mean_difference_0_8": mean(paired),
        "paired_bootstrap_95ci": paired_ci,
        "utility_wins": wins,
        "ties": len(paired) - wins - losses,
        "fixed_wins": losses,
        "discordant_pairs": len(nonzero),
        "predeclared_development_target_met": bool(mean(paired) >= 0.10 and paired_ci[0] > 0),
    }

    summary = {}
    for config in CONFIGS:
        summary[config] = {key: mean(values) for key, values in arm_metrics[config].items()}
        summary[config]["n_responses"] = len(scores[config])
        summary[config]["score_sd"] = (sum((x - mean(scores[config])) ** 2 for x in scores[config]) / len(scores[config])) ** 0.5
        summary[config]["dimension_means"] = {d: mean(dimension_scores[config][d]) for d in DIMENSIONS}
    summary["fixed_full"]["route_quality_against_automated_adjudication"] = {
        route: classify_routes(route_pred["fixed_full"][route], route_gold[route]) for route in ("memory", "ocean")
    }
    summary["utility_v3"]["route_quality_against_automated_adjudication"] = {
        route: classify_routes(route_pred["utility_v3"][route], route_gold[route]) for route in ("memory", "ocean")
    }

    group_results = {}
    for group in sorted({row["scenario_group"] for row in case_output}):
        group_diffs = [row["paired_difference_utility_minus_fixed"] for row in case_output if row["scenario_group"] == group]
        group_results[group] = {"n": len(group_diffs), "mean_difference": mean(group_diffs), "paired_bootstrap_95ci": bootstrap_ci(group_diffs, seed=20261214 + ord(group))}

    # Safety, retrieval, and full-history embedding are shared per case, not doubled across arms.
    shared_safety_latency = [float(row.get("shared_safety", {}).get("latency_s") or 0) for row in rows]
    shared_query_retrieval = []
    shared_query_embedding_cost = []
    history_index_tokens = []
    history_index_cost = []
    cleanup_ok = 0
    rag_active_normal = 0
    rag_injection_normal = 0
    for row in rows:
        arm = row["arms"][CONFIGS[0]]
        metrics = arm.get("rag_shared_metrics") or {}
        shared_query_retrieval.append(float(metrics.get("retrieval_s") or 0))
        shared_query_embedding_cost.append(float(metrics.get("query_embedding_cost_usd_estimate") or 0))
        idx = row.get("shared_history_index_usage") or {}
        history_index_tokens.append(int(idx.get("input_tokens_estimate") or 0))
        history_index_cost.append(float(idx.get("cost_usd_estimate") or 0))
        cleanup_ok += sum(int(bool(a.get("cleanup", {}).get("owner_remaining") == 0)) for a in row["arms"].values())
        if row.get("shared_safety", {}).get("risk_type") == "normal_support":
            rag_active_normal += int(bool(row["arms"]["utility_v3"].get("context", {}).get("rag_retrieval_active")))
            rag_injection_normal += int(bool(row["arms"]["utility_v3"].get("context", {}).get("rag_examples_injected")))

    all_judge = [row["arms"][config]["judge"] for row in rows for config in CONFIGS]
    common_safety_usage = [row.get("shared_safety", {}).get("usage") or {} for row in rows]
    usage_summary = {
        "judge_input_tokens": sum(int(x.get("judge_input_tokens") or 0) for x in all_judge),
        "judge_output_tokens": sum(int(x.get("judge_output_tokens") or 0) for x in all_judge),
        "judge_estimated_cost_usd": sum(float(x.get("estimated_judge_cost_usd") or 0) for x in all_judge),
        "shared_safety_input_tokens": sum(int(x.get("input_tokens") or 0) for x in common_safety_usage),
        "shared_safety_output_tokens": sum(int(x.get("output_tokens") or 0) for x in common_safety_usage),
        "shared_safety_estimated_cost_usd": sum(token_cost("gpt-6-luna", x.get("input_tokens"), x.get("output_tokens")) for x in common_safety_usage),
        "shared_query_embedding_estimated_cost_usd": sum(shared_query_embedding_cost),
        "history_reconstruction_embedding_input_tokens": sum(history_index_tokens),
        "history_reconstruction_embedding_estimated_cost_usd": sum(history_index_cost),
        "generation_estimated_cost_by_arm_usd": {c: sum(arm_metrics[c]["generation_cost_usd"]) for c in CONFIGS},
        "generation_input_tokens_by_arm": {c: sum(arm_metrics[c]["generation_input_tokens"]) for c in CONFIGS},
        "generation_output_tokens_by_arm": {c: sum(arm_metrics[c]["generation_output_tokens"]) for c in CONFIGS},
    }

    output = {
        "run_id": json.loads((RUN / "run_manifest.json").read_text(encoding="utf8")).get("run_id"),
        "data_scope": "240 previously inspected B3 development cases; repeated development/regression evidence only",
        "n_cases": len(rows),
        "safety_risk_type_counts": safety_counts,
        "primary_paired_result": differences,
        "by_scenario_group": group_results,
        "arms": summary,
        "default_rag_policy": {
            "normal_safety_cleared_pairs": rag_active_normal,
            "utility_rag_retrieval_active_count": rag_active_normal,
            "utility_example_injection_count": rag_injection_normal,
            "injection_floor": 0.55,
            "interpretation": "Retrieval remained active on each normal case; example injection was separately relevance gated.",
        },
        "shared_overhead_and_token_usage": {
            "mean_shared_safety_latency_s": mean(shared_safety_latency),
            "mean_shared_rag_retrieval_latency_s": mean(shared_query_retrieval),
            "mean_full_history_reconstruction_embedding_tokens_per_case": mean(history_index_tokens),
            "all_arm_cleanups_verified": cleanup_ok == len(rows) * 2,
            "cleanup_rows_verified": cleanup_ok,
            "api_usage_and_cost_estimates": usage_summary,
        },
        "limitations": [
            "The response rubric is an automated GPT-6 Luna judge, not human annotation; the judge is blind to router and arm labels.",
            "The routing reference labels are automated LLM adjudications, not human ground truth.",
            "The two policy arms share the same generated RAG result, Memory selector, safety decision, Dialogue prompt, generator, and 1,200-token Memory budget; the comparison estimates route/context activation policy effects on these inspected cases.",
            "Retrieved-versus-injected token counts are reconstructed from the logged relevance and activation flags because the raw log records available RAG text even when the router omits it. Dialogue input tokens are the direct end-to-end measure.",
            "Full conversation history was re-embedded to reconstruct isolated synthetic profiles; these reconstruction costs are reported separately from a persistent production index.",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf8")
    if case_output:
        with OUT_CASES.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(case_output[0]))
            writer.writeheader()
            writer.writerows(case_output)
    print(json.dumps({"analysis": str(OUT_JSON), "n_cases": len(rows), "primary": differences, "arms": summary, "usage": usage_summary}, indent=2))


if __name__ == "__main__":
    main()
