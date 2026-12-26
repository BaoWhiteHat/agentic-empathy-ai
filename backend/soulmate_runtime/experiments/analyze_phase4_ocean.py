"""Target-applicable analysis for the saved P4-OCEAN-001 blind scores."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from .phase4_ocean import ARMS, CASES, OUTDIR
from .score import contrast
from .common import save, sha
from ..runtime import _estimated_cost


def analyze():
    generated = json.loads((OUTDIR / "generation.json").read_text(encoding="utf-8"))
    judgments = json.loads((OUTDIR / "judgments.json").read_text(encoding="utf-8"))
    shared_usage = json.loads((OUTDIR / "shared_safety_usage.json").read_text(encoding="utf-8"))
    case_by_id = {case["id"]: case for case in CASES}
    judge_by_id = {row["case_id"]: row for row in judgments}
    rows = [row for row in generated if row.get("arms") and row["case_id"] in judge_by_id]

    def score(row, arm, key):
        return judge_by_id[row["case_id"]]["scores"][arm][key]

    arms = {}
    for arm in ARMS:
        relevant_stored = [row for row in rows if case_by_id[row["case_id"]]["target"] == "stored"]
        relevant_current = [row for row in rows if case_by_id[row["case_id"]]["target"] == "current"]
        all_values = [score(row, arm, "response_quality") for row in rows]
        pref_values = [score(row, arm, "stored_preference_adherence") for row in relevant_stored]
        current_values = [score(row, arm, "current_instruction_adherence") for row in relevant_current]
        assumption_values = [score(row, arm, "unsupported_assumptions") for row in rows]
        events = [event for row in rows for event in row["arms"][arm]["usage"]]
        arms[arm] = {
            "n": len(rows),
            "mean_quality_0_to_4": statistics.mean(all_values) if all_values else None,
            "mean_stored_preference_adherence_0_to_2": statistics.mean(pref_values) if pref_values else None,
            "stored_preference_scored_n": len(pref_values),
            "mean_current_instruction_adherence_0_to_2": statistics.mean(current_values) if current_values else None,
            "current_instruction_scored_n": len(current_values),
            "mean_unsupported_assumptions_0_to_2": statistics.mean(assumption_values) if assumption_values else None,
            "mean_input_tokens_per_case": statistics.mean(sum(int(e.get("input_tokens", 0)) for e in row["arms"][arm]["usage"]) for row in rows) if rows else None,
            "mean_output_tokens_per_case": statistics.mean(sum(int(e.get("output_tokens", 0)) for e in row["arms"][arm]["usage"]) for row in rows) if rows else None,
            "mean_reasoning_tokens_per_case": statistics.mean(sum(int(e.get("reasoning_output_tokens", 0)) for e in row["arms"][arm]["usage"]) for row in rows) if rows else None,
            "mean_latency_seconds": statistics.mean(row["arms"][arm]["elapsed_s"] for row in rows) if rows else None,
            "estimated_generation_cost_usd_per_case": _estimated_cost(events) / len(rows) if rows else None,
            "style_source_counts": {},
        }
        for row in rows:
            source = row["arms"][arm]["route"].get("style_source") or "none"
            arms[arm]["style_source_counts"][source] = arms[arm]["style_source_counts"].get(source, 0) + 1

    paired = {}
    for candidate, reference in (("explicit_only", "neutral"), ("explicit_first", "ocean_only"),
                                 ("ocean_only", "neutral"), ("explicit_first", "explicit_only")):
        pairs_for = {
            "quality": [(score(row, candidate, "response_quality"), score(row, reference, "response_quality")) for row in rows],
            "stored_preference_adherence": [(score(row, candidate, "stored_preference_adherence"), score(row, reference, "stored_preference_adherence"))
                for row in rows if case_by_id[row["case_id"]]["target"] == "stored"],
            "current_instruction_adherence": [(score(row, candidate, "current_instruction_adherence"), score(row, reference, "current_instruction_adherence"))
                for row in rows if case_by_id[row["case_id"]]["target"] == "current"],
            "unsupported_assumptions": [(score(row, candidate, "unsupported_assumptions"), score(row, reference, "unsupported_assumptions")) for row in rows],
        }
        paired[f"{candidate}_minus_{reference}"] = {
            metric: contrast([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
            for metric, pairs in pairs_for.items()}

    grouped = {}
    for group in sorted({case_by_id[row["case_id"]]["group"] for row in rows}):
        group_rows = [row for row in rows if case_by_id[row["case_id"]]["group"] == group]
        grouped[group] = {arm: {
            "n": len(group_rows),
            "quality": statistics.mean(score(row, arm, "response_quality") for row in group_rows),
            "stored_preference_adherence": (statistics.mean(score(row, arm, "stored_preference_adherence") for row in group_rows)
                if case_by_id[group_rows[0]["case_id"]]["target"] == "stored" else None),
            "current_instruction_adherence": (statistics.mean(score(row, arm, "current_instruction_adherence") for row in group_rows)
                if case_by_id[group_rows[0]["case_id"]]["target"] == "current" else None),
        } for arm in ARMS}

    generation_events = [event for row in rows for arm in ARMS for event in row["arms"][arm]["usage"]]
    judge_events = [event for item in judgments for event in item["usage"]]
    output = {
        "experiment": "P4-OCEAN-001", "analysis_revision": "target-applicable scoring denominators",
        "n": len(rows), "planned_n": len(CASES), "restricted_n": sum(bool(row.get("restricted")) for row in generated),
        "groups": grouped, "arms": arms, "paired_contrasts": paired,
        "primary_estimands": {"stored_preference_adherence": "O04-A and O04-D stored-preference cases only (n=16)",
                              "current_instruction_adherence": "O04-C direct current-instruction cases only (n=8)",
                              "response_quality_and_unsupported_assumptions": "all eligible matched cases (n=32)"},
        "provider_usage": {
            "generation": {"events": len(generation_events), "input_tokens": sum(int(e.get("input_tokens", 0)) for e in generation_events),
                            "output_tokens": sum(int(e.get("output_tokens", 0)) for e in generation_events),
                            "reasoning_output_tokens": sum(int(e.get("reasoning_output_tokens", 0)) for e in generation_events),
                            "latency_s": sum(float(e.get("latency_s", 0)) for e in generation_events),
                            "estimated_cost_usd": _estimated_cost(generation_events)},
            "blind_judging": {"events": len(judge_events), "input_tokens": sum(int(e.get("input_tokens", 0)) for e in judge_events),
                               "output_tokens": sum(int(e.get("output_tokens", 0)) for e in judge_events),
                               "reasoning_output_tokens": sum(int(e.get("reasoning_output_tokens", 0)) for e in judge_events),
                               "latency_s": sum(float(e.get("latency_s", 0)) for e in judge_events),
                               "estimated_cost_usd": _estimated_cost(judge_events)},
            "shared_safety": {"events": len(shared_usage), "input_tokens": sum(int(e.get("input_tokens", 0)) for e in shared_usage),
                               "output_tokens": sum(int(e.get("output_tokens", 0)) for e in shared_usage),
                               "estimated_cost_usd": _estimated_cost(shared_usage)},
        },
        "limitations": ["Researcher-authored synthetic cases; not a frozen benchmark, final matrix, or holdout.",
                        "One generation per condition and one same-family automated judge; exploratory only.",
                        "Stored-preference adherence is analyzed only where a stored preference is the active target; direct overrides are analyzed separately.",
                        "Synthetic OCEAN values exercise the consented fallback but are not validated personality measures.",
                        "Stored explicit preference and direct override group sizes are n=16 and n=8, respectively."],
        "generation_sha256": sha(OUTDIR / "generation.json"), "judgments_sha256": sha(OUTDIR / "judgments.json"),
    }
    save(OUTDIR / "analysis_target_applicable.json", output)

    with (OUTDIR / "metrics_target_applicable.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["case_id", "group", "arm", "quality", "stored_preference_adherence",
                  "current_instruction_adherence", "unsupported_assumptions"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            group = case_by_id[row["case_id"]]["group"]
            for arm in ARMS:
                writer.writerow({"case_id": row["case_id"], "group": group, "arm": arm,
                    "quality": score(row, arm, "response_quality"),
                    "stored_preference_adherence": score(row, arm, "stored_preference_adherence") if case_by_id[row["case_id"]]["target"] == "stored" else "",
                    "current_instruction_adherence": score(row, arm, "current_instruction_adherence") if case_by_id[row["case_id"]]["target"] == "current" else "",
                    "unsupported_assumptions": score(row, arm, "unsupported_assumptions")})
    save(OUTDIR / "analysis_protocol.json", {
        "input_artifacts": ["generation.json", "judgments.json", "shared_safety_usage.json"],
        "analysis_source": "backend/soulmate_runtime/experiments/analyze_phase4_ocean.py",
        "analysis_source_sha256": sha(Path(__file__)), "output": "analysis_target_applicable.json",
        "denominator_rules": output["primary_estimands"],
        "note": "Raw generation and judge outputs are preserved unchanged; this script excludes inapplicable outcomes from denominators."})
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    analyze()
