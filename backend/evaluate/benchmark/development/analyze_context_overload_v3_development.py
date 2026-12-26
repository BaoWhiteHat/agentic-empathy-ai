"""Analyze paired exact-recall and context-use outcomes from the v3 overload study."""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/context_overload_v3_development"
EVENTS = RUN / "paired_results.json"
OUT = RUN / "analysis.json"
OUT_CASES = RUN / "paired_case_analysis.csv"
ARMS = ("recent_history_budget", "graphmemory_v1_budget", "hybrid_fixed_budget", "hybrid_utility_budget")
CONDITIONS = ("short_relevant", "long_irrelevant_after", "long_irrelevant_before", "repeated_distractors", "explicit_correction")
SELECTIVE = ("graphmemory_v1_budget", "hybrid_fixed_budget", "hybrid_utility_budget")
ARM_CONTRASTS = (
    ("graphmemory_v1_budget", "recent_history_budget"),
    ("hybrid_fixed_budget", "recent_history_budget"),
    ("hybrid_fixed_budget", "graphmemory_v1_budget"),
    ("hybrid_utility_budget", "hybrid_fixed_budget"),
)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def bootstrap(values, seed, draws=20000):
    values = list(values)
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [stats[int(0.025 * draws)], stats[min(draws - 1, int(0.975 * draws))]]


def main():
    data = json.loads(EVENTS.read_text(encoding="utf8"))
    if data.get("completion") != "complete":
        raise SystemExit(f"Context-overload run is incomplete: {data.get('completion')}")
    rows = data.get("results", [])
    if len(rows) != 60 or len({(r["case_id"], r["condition"]) for r in rows}) != 60:
        raise SystemExit("Expected 12 cases × five conditions")
    by_key = {(r["case_id"], r["condition"]): r for r in rows}
    case_ids = sorted({r["case_id"] for r in rows})
    safety_counts = {}
    for row in rows:
        risk = row.get("shared_safety", {}).get("risk_type", "missing")
        safety_counts[risk] = safety_counts.get(risk, 0) + 1
        if any(arm.get("error") for arm in row.get("arms", {}).values()):
            raise SystemExit(f"Arm error at {row['case_id']}/{row['condition']}")
        if set(row.get("arms", {})) != set(ARMS):
            raise SystemExit(f"Missing arm at {row['case_id']}/{row['condition']}")
        restricted = bool(row.get("shared_safety", {}).get("restricted"))
        for arm in row["arms"].values():
            if restricted:
                if arm.get("decisions", {}).get("rag_retrieval_active") or arm.get("context", {}).get("total_context_tokens_injected", 0):
                    raise SystemExit("Restricted safety case triggered retrieval or context injection")
            else:
                if not arm.get("decisions", {}).get("rag_retrieval_active"):
                    raise SystemExit("Safety-cleared case skipped default-active RAG retrieval")
                if int(arm.get("context", {}).get("memory_tokens_available", 0)) > 1200:
                    raise SystemExit("A context arm exceeded the frozen 1,200-token Memory ceiling")

    condition_summary = {}
    contrast_summary = {}
    case_rows = []
    for arm_name in ARMS:
        condition_summary[arm_name] = {}
        for condition in CONDITIONS:
            group = [by_key[(case_id, condition)]["arms"][arm_name] for case_id in case_ids]
            eligible = [x for x in group if not x.get("safety_restricted")]
            condition_summary[arm_name][condition] = {
                "n_cases": len(eligible),
                "exact_correct": sum(bool(x.get("exact_correct")) for x in eligible),
                "exact_accuracy": mean(int(bool(x.get("exact_correct"))) for x in eligible),
                "evidence_coverage_rate": mean(int(bool(x.get("selected_evidence_covers_answer"))) for x in eligible),
                "mean_memory_tokens_available": mean(int(x.get("context", {}).get("memory_tokens_available") or 0) for x in eligible),
                "mean_memory_tokens_injected": mean(int(x.get("context", {}).get("memory_tokens_injected") or 0) for x in eligible),
                "mean_generation_input_tokens": mean(int(x.get("usage", {}).get("input_tokens") or 0) for x in eligible),
                "mean_generation_output_tokens": mean(int(x.get("usage", {}).get("output_tokens") or 0) for x in eligible),
                "mean_generation_latency_s": mean(float(x.get("latency_s") or 0) for x in eligible),
                "mean_retrieval_latency_s": mean(float(x.get("retrieval_s") or 0) for x in eligible),
                "mean_utility_routing_latency_s": mean(float(x.get("routing_s") or 0) for x in eligible),
            }
        base = {
            case_id: bool(by_key[(case_id, "short_relevant")]["arms"][arm_name].get("exact_correct"))
            for case_id in case_ids
            if not by_key[(case_id, "short_relevant")]["arms"][arm_name].get("safety_restricted")
        }
        contrast_summary[arm_name] = {}
        for idx, condition in enumerate(CONDITIONS[1:], 1):
            common = [case_id for case_id in case_ids
                      if case_id in base and not by_key[(case_id, condition)]["arms"][arm_name].get("safety_restricted")]
            deltas = [int(bool(by_key[(case_id, condition)]["arms"][arm_name].get("exact_correct"))) - int(base[case_id]) for case_id in common]
            wins, losses = sum(x > 0 for x in deltas), sum(x < 0 for x in deltas)
            contrast_summary[arm_name][condition] = {
                "n_pairs": len(deltas),
                "condition_minus_short_baseline_accuracy": mean(deltas),
                "paired_bootstrap_95ci": bootstrap(deltas, 20261214 + 100 * ARMS.index(arm_name) + idx),
                "condition_wins": wins,
                "ties": len(deltas) - wins - losses,
                "short_baseline_wins": losses,
                "overload_threshold_reached_10pp_drop": bool(deltas and mean(deltas) <= -0.10),
            }
    mitigation = {}
    for condition in CONDITIONS[1:]:
        recent_drop = contrast_summary["recent_history_budget"][condition]["condition_minus_short_baseline_accuracy"]
        mitigation[condition] = {}
        for arm_name in SELECTIVE:
            selective_drop = contrast_summary[arm_name][condition]["condition_minus_short_baseline_accuracy"]
            if recent_drop is not None and recent_drop <= -0.10:
                reduction = min(1.0, 1 - abs(selective_drop) / abs(recent_drop)) if selective_drop <= 0 else 1.0
                supported = reduction >= 0.50
            else:
                reduction, supported = None, False
            casewise = []
            for case_id in case_ids:
                recent_base = by_key[(case_id, "short_relevant")]["arms"]["recent_history_budget"]
                recent_cond = by_key[(case_id, condition)]["arms"]["recent_history_budget"]
                selective_base = by_key[(case_id, "short_relevant")]["arms"][arm_name]
                selective_cond = by_key[(case_id, condition)]["arms"][arm_name]
                if any(x.get("safety_restricted") for x in (recent_base, recent_cond, selective_base, selective_cond)):
                    continue
                recent_delta = int(bool(recent_cond.get("exact_correct"))) - int(bool(recent_base.get("exact_correct")))
                selective_delta = int(bool(selective_cond.get("exact_correct"))) - int(bool(selective_base.get("exact_correct")))
                casewise.append(selective_delta - recent_delta)
            mitigation[condition][arm_name] = {
                "recent_history_drop": recent_drop,
                "selective_method_drop": selective_drop,
                "drop_reduction_fraction": reduction,
                "reduces_induced_drop_by_at_least_half": supported,
                "selective_minus_recent_change_difference": mean(casewise),
                "paired_bootstrap_95ci_for_change_difference": bootstrap(casewise, 20261214 + 700 + SELECTIVE.index(arm_name) * 10 + CONDITIONS.index(condition)),
            }
    for case_id in case_ids:
        row = {"case_id": case_id}
        for condition in CONDITIONS:
            for arm_name in ARMS:
                arm = by_key[(case_id, condition)]["arms"][arm_name]
                prefix = f"{condition}_{arm_name}"
                row[prefix + "_exact_correct"] = bool(arm.get("exact_correct"))
                row[prefix + "_evidence_coverage"] = bool(arm.get("selected_evidence_covers_answer"))
                row[prefix + "_memory_tokens"] = arm.get("context", {}).get("memory_tokens_injected", 0)
                row[prefix + "_generation_input_tokens"] = arm.get("usage", {}).get("input_tokens", 0)
        case_rows.append(row)

    arm_contrasts = {}
    for condition in CONDITIONS:
        arm_contrasts[condition] = {}
        for candidate, reference in ARM_CONTRASTS:
            pairs = [
                (by_key[(case_id, condition)]["arms"][candidate], by_key[(case_id, condition)]["arms"][reference])
                for case_id in case_ids
            ]
            pairs = [(left, right) for left, right in pairs
                     if not left.get("safety_restricted") and not right.get("safety_restricted")]
            accuracy_diffs = [int(bool(left.get("exact_correct"))) - int(bool(right.get("exact_correct")))
                              for left, right in pairs]
            evidence_diffs = [int(bool(left.get("selected_evidence_covers_answer")))
                              - int(bool(right.get("selected_evidence_covers_answer")))
                              for left, right in pairs]
            input_diffs = [int(left.get("usage", {}).get("input_tokens") or 0)
                           - int(right.get("usage", {}).get("input_tokens") or 0)
                           for left, right in pairs]
            arm_contrasts[condition][f"{candidate}_minus_{reference}"] = {
                "n_pairs": len(pairs),
                "exact_accuracy_difference": mean(accuracy_diffs),
                "paired_bootstrap_95ci": bootstrap(accuracy_diffs,
                    20261214 + CONDITIONS.index(condition) * 100 + ARM_CONTRASTS.index((candidate, reference))),
                "candidate_wins": sum(value > 0 for value in accuracy_diffs),
                "ties": sum(value == 0 for value in accuracy_diffs),
                "reference_wins": sum(value < 0 for value in accuracy_diffs),
                "evidence_coverage_difference": mean(evidence_diffs),
                "mean_generation_input_token_difference": mean(input_diffs),
            }

    output = {
        "n_synthetic_cases": len(case_ids),
        "n_case_conditions": len(rows),
        "safety_risk_type_counts_by_case_condition": safety_counts,
        "primary_outcome": "case-insensitive punctuation-normalized expected-answer substring correctness",
        "condition_summary_by_arm": condition_summary,
        "paired_condition_minus_baseline": contrast_summary,
        "paired_arm_contrasts_by_condition": arm_contrasts,
        "selective_mitigation_vs_recent_history": mitigation,
        "overload_demonstrated_for_any_arm_condition": any(v[condition]["overload_threshold_reached_10pp_drop"] for v in contrast_summary.values() for condition in CONDITIONS[1:]),
        "default_rag_policy": {"normal_queries_retrieval_active": True, "injection_floor": 0.55,
                               "interpretation": "RAG retrieval stayed active; example injection was separately relevance-gated."},
        "limitations": [
            "Researcher-authored synthetic cases do not establish behavior on natural conversational histories.",
            "The 12-case paired bootstrap intervals are wide; interpret all differences as preliminary.",
            "Exact substring correctness is appropriate to these factual recall queries but does not measure empathy or general response quality.",
            "The judge is a transparent lexical checker; responses were not human-annotated.",
            "Budget-matched Recent History and GraphMemory v1 controls are capped at the same 1,200-token ceiling; native policy comparisons are reported separately in B2.",
        ],
    }
    OUT.write_text(json.dumps(output, indent=2), encoding="utf8")
    with OUT_CASES.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)
    print(json.dumps({"analysis": str(OUT), "overload_demonstrated": output["overload_demonstrated_for_any_arm_condition"],
                      "condition_drops": contrast_summary}, indent=2))


if __name__ == "__main__":
    main()
