"""Offline correction of Phase 1B v5 route-level provider accounting.

The original native-v5 runner imported the usage scope under a second module
name. Route-level traces remain complete, so this script derives provider
calls, cost, and latency from the canonical route records without API calls.
Quality outcomes and paired statistics are copied unchanged from analysis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from backend.evaluate.unified.core import write_json
from soulmate_runtime.runtime import _estimated_cost


OUT = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/context_use_value_native_luna_v5_16"
BASE = ROOT / "backend/evaluate/benchmark/results/phase5_phase1b"
IDS = ("r003", "r004", "r007", "r008", "r011", "r012", "r015", "r016",
       "r019", "r020", "r023", "r024", "r027", "r028", "r031", "r032")
ARMS = ("full_pipeline", "dynamic_agentic", "evidence_value_v5", "evidence_assessment_v5")


def _read(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values):
    values = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def _route_usage(generation):
    route = generation.get("route") or {}
    return route.get("provider_usage") or generation.get("provider_usage") or []


def _generation_row(arm, gen):
    route = gen.get("route") or {}
    usage = _route_usage(gen)
    cost = route.get("estimated_cost_usd")
    if cost is None:
        cost = _estimated_cost(usage)
    calls = route.get("provider_calls")
    if calls is None:
        calls = len(usage)
    latency = gen.get("elapsed_s") or 0.0
    if arm == "evidence_assessment_v5":
        extra_usage = gen.get("assessment_provider_usage") or []
        cost = float(cost or 0.0) + float(gen.get("assessment_cost_usd") or _estimated_cost(extra_usage))
        calls += len(extra_usage)
        latency += float(gen.get("assessment_latency_s") or 0.0)
    operational = route.get("operational_metrics") or {}
    trace = route.get("runtime_trace") or []
    tool_calls = sum(int(event.get("tool_calls", 0) or 0) for event in trace
                     if event.get("event") == "agent" and event.get("agent") == "dialogue")
    return {"cost_usd": cost, "provider_calls": calls, "latency_s": latency,
            "input_tokens": sum(int(event.get("input_tokens", 0) or 0) for event in usage),
            "output_tokens": sum(int(event.get("output_tokens", 0) or 0) for event in usage),
            "selected_memory_tokens": operational.get("selected_memory_tokens"),
            "tool_calls": tool_calls}


def analyze():
    old = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    control_gen = {(row["request_id"], row["configuration"]): row
                   for row in _read(BASE / "native_generations.jsonl")}
    new_gen = {(row["request_id"], row["configuration"]): row
               for row in _read(OUT / "outcomes.jsonl")}
    corrected = {}
    for arm in ARMS:
        rows = []
        for rid in IDS:
            gen = (new_gen if arm.endswith("_v5") else control_gen).get((rid, arm))
            if gen is not None:
                rows.append(_generation_row(arm, gen))
        corrected[arm] = {
            "n_generation_rows": len(rows),
            "mean_generation_cost_usd": _mean([row["cost_usd"] for row in rows]),
            "mean_generation_provider_calls": _mean([row["provider_calls"] for row in rows]),
            "mean_generation_latency_s": _mean([row["latency_s"] for row in rows]),
            "mean_generation_input_tokens": _mean([row["input_tokens"] for row in rows]),
            "mean_generation_output_tokens": _mean([row["output_tokens"] for row in rows]),
            "mean_selected_memory_tokens": _mean([row["selected_memory_tokens"] for row in rows]),
            "dialogue_tool_calls_total": sum(row["tool_calls"] for row in rows),
        }
    judgments = _read(OUT / "judgments.jsonl")
    judge_costs = {}
    for arm in ("evidence_value_v5", "evidence_assessment_v5"):
        values = [row.get("estimated_cost_usd") for row in judgments
                  if row.get("configuration") == arm]
        judge_costs[arm] = {"n_judged": len(values), "total_incremental_judge_cost_usd": sum(
            float(value or 0.0) for value in values)}
    quality_summary = {
        arm: {key: value for key, value in row.items()
              if key in {"n_expected", "n_quality_scored", "n_quality_cleared", "safety_restricted",
                         "quality_mean_0_3", "criteria_mean_0_3"}}
        for arm, row in old.get("arms", {}).items()
    }
    output = {
        "experiment": old.get("experiment"),
        "derived_from": "analysis.json, outcomes.jsonl, judgments.jsonl, and hashed historical native controls",
        "accounting_correction": "The runner's outer usage scope was imported as backend.soulmate_runtime.runtime while the canonical adapter uses soulmate_runtime.runtime. Outer provider_usage and generation cost fields were therefore zero; route.provider_usage/provider_calls/estimated_cost_usd contain the full generation trace and are used here.",
        "quality_analysis_unchanged": quality_summary,
        "paired_quality_differences_unchanged": old.get("paired_quality_differences"),
        "corrected_operational_metrics": corrected,
        "incremental_judging_costs_separate_from_per_query_generation_cost": judge_costs,
        "limitations": old.get("limitations"),
    }
    write_json(OUT / "analysis_accounting_corrected.json", output)
    return output


if __name__ == "__main__":
    print(json.dumps(analyze(), ensure_ascii=False, indent=2))
