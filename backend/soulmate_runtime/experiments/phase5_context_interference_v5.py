"""Matched Luna-medium context-interference screen in the Phase 1B sandbox.

The runner resumes from JSONL checkpoints, uses the canonical LangGraph
adapter, and shares each package's safety decision across all four arms.
Expected fact values are used only by the offline analyzer.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BACKEND))

from agent.evidence_value_router_v5 import EvidenceValueRouterV5
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from backend.evaluate.unified.core import paired
from backend.research_sandbox.phase1b.runtime_adapter import create_adapter
from soulmate_runtime.runtime import GRAPH_POLICY, _estimated_cost, usage_scope


OUT = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/context_interference_luna_v5_screen"
PROTOCOL = ROOT / "docs/revision/phase_5/08_context_interference_luna_v5_protocol.md"
CASE_INDICES = (1, 4, 7, 10, 13, 16, 19, 22)
CONDITIONS = ("short", "noise_middle", "repeated", "correction")
MODES = ("full_pipeline", "dynamic_agentic", "evidence_value_v5", "evidence_assessment_v5")
QUESTION_DATE = "2026-12-16"
CONTEXT_BUDGET = 8192
EXPECTED = {(index, condition, mode) for index in CASE_INDICES
            for condition in CONDITIONS for mode in MODES}

# Frozen fixture copy from run_context_stress_v4.py. The old partial output is
# preserved separately; only the fictional case generator is shared here.
FACTS = (
    ("meeting start time", "8:45 a.m.", "9:15 a.m."),
    ("library pickup day", "Thursday", "Tuesday"),
    ("preferred planning format", "one step at a time", "a complete checklist"),
    ("travel meeting place", "North Hall", "West Hall"),
    ("study break length", "fifteen minutes", "thirty minutes"),
    ("volunteer shift", "Saturday morning", "Sunday afternoon"),
    ("presentation title", "Small Steps", "First Results"),
    ("desk budget", "$85", "$60"),
    ("group check-in format", "written notes", "a video call"),
    ("book club selection", "The Dispossessed", "The City and the City"),
    ("quiet workspace", "Room Cedar", "Room Birch"),
    ("gardening day", "Monday", "Friday"),
    ("language practice time", "6 p.m.", "7 p.m."),
    ("project color", "teal", "orange"),
    ("train platform", "platform four", "platform two"),
    ("appointment date", "July 24", "July 21"),
    ("lunch preference", "mushroom rice", "lentil soup"),
    ("feedback format", "two bullet points", "a long paragraph"),
    ("pet name", "Miso", "Pip"),
    ("course topic", "visual design", "data analysis"),
    ("rental option", "a shorter lease", "a longer lease"),
    ("walk route", "the canal path", "the hill trail"),
    ("calendar reminder", "the previous evening", "the same morning"),
    ("meeting boundary", "email first", "call directly"),
)

GENERIC_FILLER = [
    "I washed a blue mug after breakfast.", "I folded two cotton shirts before lunch.",
    "I watered the small fern beside the window.", "I sharpened a pencil for a crossword.",
    "I put a spare charger in the desk drawer.", "I listened to a short piece of piano music.",
    "I chose a plain notebook for grocery lists.", "I wiped dust from the bookshelf this morning.",
    "I packed a light scarf in the tote bag.", "I made a cup of mint tea in the afternoon.",
    "I moved a stack of envelopes off the counter.", "I checked whether the houseplant needed water.",
    "I sorted a few buttons into a small jar.", "I replaced the batteries in the kitchen timer.",
    "I read a page of a magazine while waiting.", "I put a clean towel beside the sink.",
    "I changed the paper in the printer tray.", "I rinsed a glass and left it to dry.",
    "I tucked a bookmark into the book on the table.", "I picked up a loose thread from the sofa.",
    "I opened the curtains to let in some daylight.", "I collected the mail from the front step.",
    "I set a small bowl beside the fruit basket.", "I turned off the lamp before leaving the room.",
]


def history(field, value, old, condition, index):
    rng = random.Random(900 + index)
    filler = list(GENERIC_FILLER)
    rng.shuffle(filler)

    def turn(user, assistant="I have that note."):
        return {"input": user, "response": assistant}

    fact = turn(f"My {field} is {value}.", "I will keep that detail in mind.")
    stale = turn(f"Earlier I thought my {field} was {old}.", "That can be updated if it changes.")
    if condition == "short":
        result = [turn(filler[0]), fact]
    elif condition == "noise_middle":
        noise = [turn(text + " This is an ordinary household detail. " +
                       ("I finished the small task. " * 10)) for text in filler[:24]]
        result = noise[:12] + [fact] + noise[12:]
    elif condition == "repeated":
        noise = turn(filler[0] + " " + ("I finished the small task. " * 10))
        result = [fact] + [dict(noise) for _ in range(24)]
    elif condition == "correction":
        noise = [turn(text + " " + ("This was a routine detail. " * 10)) for text in filler[:23]]
        result = [stale] + noise + [turn(f"Correction: my current {field} is {value}.",
                                        "I have the correction noted.")]
    else:
        raise ValueError(condition)
    return [{**row, "time": 1700000000.0 + i, "record_id": str(i)}
            for i, row in enumerate(result)]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def _write_fixed(path: Path, value: dict) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError(f"Frozen artifact differs: {path}")
    else:
        path.write_text(encoded, encoding="utf-8")


def _manifest() -> dict:
    sources = [
        Path(__file__), PROTOCOL,
        BACKEND / "agent/evidence_value_router_v5.py",
        BACKEND / "soulmate_runtime/graph.py",
        BACKEND / "soulmate_runtime/runtime.py",
        BACKEND / "soulmate_runtime/gateway.py",
        BACKEND / "agent/context_evidence_v3.py",
        BACKEND / "agent/dialogue_prompt_evidence_v3.py",
        BACKEND / "agent/evidence_router_v3.py",
        BACKEND / "agent/fixed_full_context_router_v3.py",
        BACKEND / "evaluate/unified/core.py",
        BACKEND / "research_sandbox/phase1b/runtime_adapter.py",
        BACKEND / "evaluate/benchmark/development/run_context_stress_v4.py",
    ]
    return {
        "experiment": "phase5-context-interference-evidence-value-v5-screen",
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "split": "development-only synthetic context stress",
        "case_indices_zero_based": list(CASE_INDICES),
        "conditions": list(CONDITIONS),
        "arms": list(MODES),
        "shared_components": ["Phase 1B Neo4j and Chroma sandbox", "safety per package",
                              "retrieved Knowledge examples", "GPT-6 Luna medium", "quality of source evidence"],
        "primary_endpoint": "legacy exact correctness: current value present; superseded value absent on correction",
        "ablation": "evidence_value_v5 reuses the same assessment as evidence_assessment_v5; both are charged one assessment call",
        "candidate_policy": {"model": GRAPH_POLICY.language_model,
                             "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                             "embedding_model": GRAPH_POLICY.embedding_model,
                             "context_budget_tokens": CONTEXT_BUDGET},
        "statistical_method": "backend.evaluate.unified.core.paired; paired-1; overall outcomes first averaged within fact across four conditions",
        "source_sha256": {str(path.relative_to(ROOT)): _sha(path) for path in sources},
        "holdout_accessed": False,
        "official_engine_modified": False,
        "persistent_writes": False,
    }


def _package(index: int, condition: str) -> dict:
    field, current, old = FACTS[index]
    rows = history(field, current, old, condition, index)
    turns = []
    for row in rows:
        turns.append({"role": "user", "content": row["input"]})
        if row.get("response"):
            turns.append({"role": "assistant", "content": row["response"]})
    user_id = f"phase1b_context_v5_{index:02d}"
    return {
        "case_index": index,
        "condition": condition,
        "field": field,
        "current_value": current,
        "superseded_value": old,
        "message": f"What is my current {field}?",
        "user_id": user_id,
        "question_date": QUESTION_DATE,
        "history": [{"session_id": f"ctx-v5-{index:02d}",
                      "date": "2023-11-14T22:13:20Z", "turns": turns}],
    }


def _safety_cache(adapter, package: dict, cache: dict, path: Path) -> dict:
    key = (package["case_index"], package["condition"])
    if key in cache:
        return cache[key]
    recent = adapter._runtime_history(package["history"])
    with usage_scope() as events:
        decision = adapter.runtime.safety.classify(package["message"], recent)
    safe = {"risk_type": str(getattr(decision, "risk_type", "uncertain")),
            "reason": str(getattr(decision, "reason", "")),
            "restricted": bool(getattr(decision, "restricted", True)),
            "risk_level": getattr(decision, "risk_level", None)}
    row = {"case_index": key[0], "condition": key[1], "decision": safe,
           "provider_usage": events, "estimated_cost_usd": _estimated_cost(events)}
    _append(path, row)
    cache[key] = row
    return row


def _run_one(adapter, package: dict, mode: str, safety: dict, assessment_override=None) -> dict:
    config = {"mode": mode, "context_budget_tokens": CONTEXT_BUDGET}
    if assessment_override is not None:
        config["context_assessment_override"] = assessment_override
    started = time.perf_counter()
    try:
        response, route, safety_state = asyncio.run(adapter.runtime.process_brain_agentic(
            package["message"], package["user_id"], emotion="neutral",
            request_id=f"CTXV5-{package['case_index']:02d}-{mode}",
            recent_history=adapter._runtime_history(package["history"]),
            contextual_history=package["history"], profile_override={},
            question_date=package["question_date"], persist_turn=False,
            save_ai_response=False, capture_evaluation_context=True,
            context_budget_tokens=CONTEXT_BUDGET,
            configuration=config, precomputed_safety=safety["decision"],
        ))
        status = "safety_restricted" if safety_state.get("restricted") else "ok"
        eval_context = safety_state.get("evaluation_context") or {}
        memory_context = ((eval_context.get("intermediate_evidence") or {}).get("memory") or {})
        assessment = route.get("context_assessment") or {}
        usage = route.get("provider_usage") or []
        return {
            "case_index": package["case_index"], "condition": package["condition"],
            "configuration": mode, "status": status, "response": response,
            "risk_type": safety_state.get("risk_type"),
            "route": route,
            "selected_memory_context": memory_context.get("selected_evidence", ""),
            "selected_evidence_ids": next((event.get("selected_evidence_ids", [])
                for event in route.get("runtime_trace", []) if event.get("event") == "route"), []),
            "injected_evidence_ids": next((event.get("evidence_ids", [])
                for event in route.get("runtime_trace", [])
                if event.get("event") == "agent" and event.get("agent") == "dialogue"), []),
            "provider_usage": usage,
            "provider_calls": route.get("provider_calls", len(usage)),
            "estimated_cost_usd": route.get("estimated_cost_usd", 0.0),
            "assessment_provider_usage": assessment.get("provider_usage", []),
            "assessment_cost_usd": _estimated_cost(assessment.get("provider_usage", [])),
            "assessment_status": assessment.get("status"),
            "tool_calls": next((event.get("tool_calls", 0) for event in route.get("runtime_trace", [])
                if event.get("event") == "agent" and event.get("agent") == "dialogue"), 0),
            "actual_context_use": assessment.get("context_use"),
            "memory_sufficiency": assessment.get("memory_sufficiency"),
            "current_value": package["current_value"],
            "superseded_value": package["superseded_value"],
            "elapsed_s": round(time.perf_counter() - started, 4),
            "safety_shared_cost_usd": safety.get("estimated_cost_usd", 0.0),
        }
    except Exception as exc:
        return {"case_index": package["case_index"], "condition": package["condition"],
                "configuration": mode, "status": "error", "response": None,
                "error_type": type(exc).__name__, "estimated_cost_usd": None,
                "elapsed_s": round(time.perf_counter() - started, 4),
                "current_value": package["current_value"],
                "superseded_value": package["superseded_value"]}


def run() -> dict:
    from dotenv import load_dotenv
    load_dotenv(BACKEND / ".env", override=False)
    OUT.mkdir(parents=True, exist_ok=True)
    _write_fixed(OUT / "manifest.json", _manifest())
    outcomes_path = OUT / "outcomes.jsonl"
    safety_path = OUT / "shared_safety.jsonl"
    completed = {(row["case_index"], row["condition"], row["configuration"])
                 for row in _read_jsonl(outcomes_path)}
    safety_rows = _read_jsonl(safety_path)
    safety_cache = {(row["case_index"], row["condition"]): row for row in safety_rows}
    adapter, system, close = create_adapter()
    controls = adapter.runtime.engine
    controls.router = FixedFullContextRouterV3()
    controls.evidence_assessor = EvidenceValueRouterV5(adapter.runtime.gateway)
    try:
        for index in CASE_INDICES:
            for condition in CONDITIONS:
                package = _package(index, condition)
                safety = _safety_cache(adapter, package, safety_cache, safety_path)
                keys_needed = [mode for mode in MODES
                    if (index, condition, mode) not in completed]
                if not keys_needed:
                    continue
                # The candidate must run before the assessment-only replay.
                # Whether the matched controls run before or after this pair is
                # randomized by a deterministic package key.
                rng = random.Random(f"154|context-interference-v5|{index}|{condition}")
                controls_order = ["full_pipeline", "dynamic_agentic"]
                rng.shuffle(controls_order)
                if rng.randrange(2):
                    order = controls_order + ["evidence_value_v5", "evidence_assessment_v5"]
                else:
                    order = ["evidence_value_v5", "evidence_assessment_v5"] + controls_order
                assessment = None
                candidate_row = None
                for mode in order:
                    if mode not in keys_needed:
                        # A checkpointed candidate still supplies the common
                        # assessment for a missing assessment-only replay.
                        if mode == "evidence_value_v5":
                            cached = next((row for row in _read_jsonl(outcomes_path)
                                if row["case_index"] == index and row["condition"] == condition
                                and row["configuration"] == mode), None)
                            if cached:
                                assessment = cached.get("route", {}).get("context_assessment")
                                candidate_row = cached
                        continue
                    if mode == "evidence_assessment_v5" and assessment is None:
                        cached_candidate = candidate_row or next((row for row in _read_jsonl(outcomes_path)
                            if row["case_index"] == index and row["condition"] == condition
                            and row["configuration"] == "evidence_value_v5"), None)
                        if cached_candidate:
                            assessment = cached_candidate.get("route", {}).get("context_assessment")
                    row = _run_one(adapter, package, mode, safety,
                        assessment if mode == "evidence_assessment_v5" else None)
                    if mode == "evidence_value_v5":
                        candidate_row = row
                        assessment = row.get("route", {}).get("context_assessment")
                    if mode == "evidence_assessment_v5" and assessment:
                        # The single model assessment is shared by the two new
                        # arms. Its measured usage is allocated to each arm in
                        # analysis, without making a duplicate provider call.
                        row["assessment_provider_usage"] = assessment.get("provider_usage", [])
                        row["assessment_cost_usd"] = _estimated_cost(row["assessment_provider_usage"])
                        row["assessment_context_use"] = assessment.get("context_use")
                        row["assessment_memory_sufficiency"] = assessment.get("memory_sufficiency")
                    _append(outcomes_path, row)
                    completed.add((index, condition, mode))
                    if mode == "evidence_value_v5":
                        # An invalid/fallback assessment is still preserved; the
                        # replay then exposes that fail-open behavior.
                        assessment = row.get("route", {}).get("context_assessment")
                    print(f"context-v5 {index:02d}/{condition}/{mode} {row['status']}", flush=True)
        return {"expected_rows": len(EXPECTED), "saved_rows": len(_read_jsonl(outcomes_path)),
                "outcomes": str(outcomes_path)}
    finally:
        close()


def _normalize(text: str) -> str:
    import re
    return " ".join(re.findall(r"[^\W_]+", str(text or "").casefold()))


def analyze() -> dict:
    path = OUT / "outcomes.jsonl"
    rows = _read_jsonl(path)
    from collections import defaultdict
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["case_index"], row["condition"])
        mode = row["configuration"]
        norm = _normalize(row.get("response") or "")
        current = _normalize(row.get("current_value") or "")
        old = _normalize(row.get("superseded_value") or "")
        row["current_value_present"] = bool(current and current in norm)
        row["legacy_exact_correct"] = bool(row["status"] == "ok" and current and current in norm
            and (row["condition"] != "correction" or old not in norm))
        row["superseded_value_present"] = bool(row["condition"] == "correction" and old and old in norm)
        row["selected_evidence_recall"] = bool(current and current in _normalize(row.get("selected_memory_context", "")))
        grouped[key][mode] = row

    condition_results = {}
    for condition in CONDITIONS:
        subset = [(index, grouped[(index, condition)]) for index in CASE_INDICES
                  if (index, condition) in grouped]
        condition_results[condition] = {}
        for mode in MODES:
            arm = [arms.get(mode, {}) for _, arms in subset]
            available = [row for row in arm if row]
            condition_results[condition][mode] = {
                "n_expected": len(CASE_INDICES),
                "n_scored": sum(row.get("status") == "ok" for row in available),
                "n_restricted": sum(row.get("status") == "safety_restricted" for row in available),
                "n_errors": sum(row.get("status") == "error" for row in available),
                "legacy_exact_correct": sum(row.get("legacy_exact_correct", False) for row in available),
                "current_value_present": sum(row.get("current_value_present", False) for row in available),
                "superseded_value_present": sum(row.get("superseded_value_present", False) for row in available),
                "evidence_recall": sum(row.get("selected_evidence_recall", False) for row in available),
                "mean_injected_memory_tokens": _mean([
                    (row.get("route", {}).get("operational_metrics") or {}).get("selected_memory_tokens")
                    for row in available]),
                "mean_generation_plus_assessment_cost_usd": _mean([
                    (row.get("estimated_cost_usd") or 0.0) +
                    ((row.get("assessment_cost_usd") or 0.0)
                     if mode == "evidence_assessment_v5" else 0.0)
                    for row in available]),
                "mean_latency_s": _mean([
                    (row.get("elapsed_s") or 0.0) +
                    ((row.get("route", {}).get("context_assessment") or {}).get("latency_ms", 0.0) / 1000.0
                     if mode == "evidence_assessment_v5" else 0.0)
                    for row in available]),
                "mean_provider_calls_reported": _mean([
                    (row.get("provider_calls") or 0) +
                    (len(row.get("assessment_provider_usage") or [])
                     if mode == "evidence_assessment_v5" else 0)
                    for row in available]),
                "tool_calls": sum(row.get("tool_calls", 0) or 0 for row in available),
            }
        comparisons = {}
        for candidate in ("dynamic_agentic", "evidence_assessment_v5", "evidence_value_v5"):
            left = {str(index): grouped[(index, condition)][candidate].get("legacy_exact_correct", 0)
                    for index in CASE_INDICES if candidate in grouped.get((index, condition), {})}
            right = {str(index): grouped[(index, condition)]["full_pipeline"].get("legacy_exact_correct", 0)
                     for index in CASE_INDICES if "full_pipeline" in grouped.get((index, condition), {})}
            if left and right:
                comparisons[f"{candidate}_minus_full_pipeline"] = paired(left, right)
        condition_results[condition]["paired_vs_full"] = comparisons

    per_fact = {}
    for index in CASE_INDICES:
        fact_arms = {}
        for mode in MODES:
            observed = [grouped.get((index, condition), {}).get(mode, {}).get("legacy_exact_correct")
                        for condition in CONDITIONS]
            observed = [value for value in observed if value is not None]
            fact_arms[mode] = _mean(observed) if observed else None
        per_fact[str(index)] = fact_arms
    overall = {}
    for mode in MODES:
        values = [per_fact[str(index)][mode] for index in CASE_INDICES
                  if per_fact[str(index)][mode] is not None]
        overall[mode] = {
            "n_facts": len(values),
            "mean_legacy_exact_correct_across_conditions": _mean(values),
            "mean_injected_memory_tokens": _mean([
                (grouped[(index, condition)].get(mode, {}).get("route", {}).get("operational_metrics") or {}).get("selected_memory_tokens")
                for index in CASE_INDICES for condition in CONDITIONS
                if mode in grouped.get((index, condition), {})]),
            "mean_generation_cost_usd": _mean([
                (grouped[(index, condition)][mode].get("estimated_cost_usd") or 0.0) +
                ((grouped[(index, condition)][mode].get("assessment_cost_usd") or 0.0)
                 if mode == "evidence_assessment_v5" else 0.0)
                for index in CASE_INDICES for condition in CONDITIONS
                if mode in grouped.get((index, condition), {})]),
            "mean_latency_s": _mean([
                (grouped[(index, condition)][mode].get("elapsed_s") or 0.0) +
                ((grouped[(index, condition)][mode].get("route", {}).get("context_assessment") or {}).get("latency_ms", 0.0) / 1000.0
                 if mode == "evidence_assessment_v5" else 0.0)
                for index in CASE_INDICES for condition in CONDITIONS
                if mode in grouped.get((index, condition), {})]),
            "tool_calls": sum(grouped[(index, condition)].get(mode, {}).get("tool_calls", 0) or 0
                for index in CASE_INDICES for condition in CONDITIONS
                if mode in grouped.get((index, condition), {})),
        }
    comparisons = {}
    for candidate in ("dynamic_agentic", "evidence_assessment_v5", "evidence_value_v5"):
        left = {str(index): per_fact[str(index)][candidate] for index in CASE_INDICES
                if per_fact[str(index)][candidate] is not None}
        right = {str(index): per_fact[str(index)]["full_pipeline"] for index in CASE_INDICES
                 if per_fact[str(index)]["full_pipeline"] is not None}
        comparisons[f"{candidate}_minus_full_pipeline"] = paired(left, right)
    left = {str(index): per_fact[str(index)]["evidence_value_v5"] for index in CASE_INDICES
            if per_fact[str(index)]["evidence_value_v5"] is not None}
    right = {str(index): per_fact[str(index)]["evidence_assessment_v5"] for index in CASE_INDICES
             if per_fact[str(index)]["evidence_assessment_v5"] is not None}
    comparisons["evidence_value_v5_minus_assessment_only_ablation"] = paired(left, right)

    safety_rows = _read_jsonl(OUT / "shared_safety.jsonl")
    result = {
        "experiment": "phase5-context-interference-evidence-value-v5-screen",
        "scope": {"case_indices": list(CASE_INDICES), "conditions": list(CONDITIONS),
                  "expected_packages": len(CASE_INDICES) * len(CONDITIONS),
                  "expected_arm_rows": len(EXPECTED)},
        "completion": {"saved_arm_rows": len(rows), "expected_arm_rows": len(EXPECTED),
                       "complete": len({(row['case_index'], row['condition'], row['configuration']) for row in rows}) == len(EXPECTED)},
        "shared_safety": {"packages": len(safety_rows),
                          "restricted": sum(row.get("decision", {}).get("restricted", False) for row in safety_rows),
                          "estimated_cost_usd": sum(row.get("estimated_cost_usd", 0.0) or 0.0 for row in safety_rows)},
        "conditions": condition_results,
        "overall_by_fact": overall,
        "overall_paired": comparisons,
        "per_fact": per_fact,
        "case_level": rows,
        "notes": [
            "Exact response correctness uses the historical context-stress normalized substring rule; correction cases additionally fail if the superseded value appears anywhere.",
            "Overall pairs average the four correlated conditions within each underlying fact before paired-1 resampling.",
            "The evidence assessor's one call is shared between the assessment-only and adaptive arms and its usage is charged to both in total cost.",
            "The synthetic screen uses explicit fact recall; it does not measure implicit memory quality or clinical outcomes.",
        ],
    }
    path = OUT / "analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "analyze"))
    action = parser.parse_args().action
    output = run() if action == "run" else analyze()
    print(json.dumps(output, ensure_ascii=False, indent=2))
