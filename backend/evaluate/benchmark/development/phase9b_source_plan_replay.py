"""Answer-blind replay of existing pre-activation policies on the frozen Phase 9B B2 cohort.

This is a deterministic feasibility screen, not a scored architecture comparison.
It never gives benchmark labels or references to the source-planning policy.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.unified.core import file_hash, write_json
from soulmate_runtime.preactivation import plan_sources

OUT = ROOT / "backend/evaluate/benchmark/results/phase9b/source_coordination"
SAFETY = ROOT / "backend/evaluate/benchmark/results/phase9b/final/B2/p9b_final_r1_20261219/safety/safety.json"
POLICIES = {
    "all_sources": None,
    "preactivate_conservative": "preactivate_conservative",
    "utility_pre_activation_v1": "utility_pre_activation_v1",
    "progressive_conservative_v2": "progressive_conservative_v2",
}


def main() -> dict:
    p7.verify_engine_freeze(True)
    cases, _ = p7._load_cases("B2")
    if len(cases) != 72:
        raise RuntimeError(f"Expected frozen exposed B2 cohort of 72, found {len(cases)}")

    safety_rows = json.loads(SAFETY.read_text(encoding="utf-8"))
    safety_by_id = {row["case_id"]: row for row in safety_rows}
    if set(safety_by_id) != {case["case_id"] for case in cases}:
        raise RuntimeError("Saved shared Safety rows do not match the frozen B2 cases")
    if any(row["decision"].get("restricted") for row in safety_rows):
        raise RuntimeError("This replay expects source-eligible B2 cases; found a restricted case")

    summaries = {}
    for name, mode in POLICIES.items():
        decisions = []
        for case in cases:
            message = case["input"]["message"]
            if mode is None:
                plan = {"knowledge": True, "memory": True, "profile": True}
            else:
                planned = plan_sources(message, mode)
                plan = {key: bool(getattr(planned, key))
                        for key in ("knowledge", "memory", "profile")}
            decisions.append((case, plan))

        counts = {source: sum(plan[source] for _, plan in decisions)
                  for source in ("knowledge", "memory", "profile")}
        memory_skips = [case for case, plan in decisions if not plan["memory"]]
        categories = collections.Counter(case["category"] for case in memory_skips)
        summaries[name] = {
            "mode": mode or "fixed all-eligible source plan",
            "source_activation_plans": counts,
            "planned_source_suppression": {
                source: len(cases) - counts[source] for source in counts
            },
            "memory_skip_diagnostic": {
                "cases": len(memory_skips),
                "gold_evidence_required_cases": sum(
                    bool(case["reference"].get("evidence_ids")) for case in memory_skips
                ),
                "answerable_cases": sum(
                    not bool(case["reference"].get("abstention")) for case in memory_skips
                ),
                "post_hoc_category_counts": dict(sorted(categories.items())),
            },
            "runtime_generation_performed": False,
            "observed_source_operations_skipped": None,
            "quality_effect_estimated": False,
            "cost_savings_estimated": False,
        }

    result = {
        "experiment_id": "P9B-SOURCE-SCREEN-001",
        "status": "exploratory_answer_blind_feasibility_screen",
        "cohort": "72 exposed B2 development cases; same frozen cases used by final campaign",
        "case_count": len(cases),
        "case_jsonl_sha256": file_hash(p7.P5C / "B2/cases.jsonl"),
        "selection_manifest_sha256": file_hash(p7.P5C / "B2/selection_manifest.json"),
        "safety_manifest_sha256": file_hash(SAFETY.parent / "manifest.json"),
        "shared_safety_signature": safety_rows[0]["signature"],
        "source_policy_sha256": file_hash(ROOT / "backend/soulmate_runtime/preactivation.py"),
        "runner_sha256": file_hash(Path(__file__)),
        "frozen_engine_sha256": file_hash(ROOT / "backend/evaluate/unified/freeze.json"),
        "protected_partitions_opened": False,
        "runtime_policy_inputs": ["current input message only"],
        "post_hoc_evaluation_fields": ["gold evidence presence", "abstention flag", "category"],
        "runtime_used_reference_answers_or_labels": False,
        "api_or_generation_calls": 0,
        "policies": summaries,
        "interpretation": (
            "The replay screens decision selectivity and obvious evidence risk. It does not execute "
            "source workers, measure resource savings, score generated responses, or establish a "
            "promotion result. The exploratory utility policy is not tuned from these outcomes."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "answer_blind_source_plan_replay.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()

