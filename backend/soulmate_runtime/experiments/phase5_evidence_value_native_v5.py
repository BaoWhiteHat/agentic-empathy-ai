"""Matched native Phase 1B screen of evidence-conditioned context use.

The Full Pipeline and Dynamic Agentic generations and judgments are frozen
historical controls. This runner adds an assessment-only replay and an
assessment-plus-selective-context candidate on the pre-existing 16-case
coordination development cohort. Runtime sees only native request inputs.
"""
from __future__ import annotations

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
from backend.evaluate.unified.core import digest, paired, read_jsonl, write_json
from backend.research_sandbox.phase1b.runtime_adapter import load_runtime_request
from backend.soulmate_runtime.experiments import phase5_phase1b as p1b
from backend.soulmate_runtime.runtime import GRAPH_POLICY, _estimated_cost, usage_scope


OUT = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/context_use_value_native_luna_v5_16"
BASE = ROOT / "backend/evaluate/benchmark/results/phase5_phase1b"
IDS = tuple(p1b.COORDINATION_SCREEN_IDS)
NEW_ARMS = ("evidence_value_v5", "evidence_assessment_v5")
ALL_ARMS = ("full_pipeline", "dynamic_agentic", *NEW_ARMS)
CONTEXT_BUDGET = p1b.CONTEXT_BUDGET


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixed_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError(f"Frozen experiment identity changed: {path}")
    else:
        write_json(path, value)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def _rows(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() else []


def _manifest() -> dict:
    paths = [
        Path(__file__),
        ROOT / "docs/revision/phase_5/09_evidence_value_native_v5_protocol.md",
        BACKEND / "agent/evidence_value_router_v5.py",
        BACKEND / "agent/fixed_full_context_router_v3.py",
        BACKEND / "soulmate_runtime/graph.py",
        BACKEND / "soulmate_runtime/runtime.py",
        BACKEND / "soulmate_runtime/adapter.py",
        BACKEND / "soulmate_runtime/gateway.py",
        BACKEND / "soulmate_runtime/experiments/phase5_phase1b.py",
        BACKEND / "research_sandbox/phase1b/runtime_adapter.py",
        BACKEND / "evaluate/unified/core.py",
        BACKEND / "evaluate/unified/judging.py",
        BACKEND / "evaluate/unified/freeze.json",
        BACKEND / "evaluate/unified/registry/schemas.json",
        ROOT / "backend/research_sandbox/phase1b/data/runtime/requests.jsonl",
        ROOT / "backend/research_sandbox/phase1b/data/runtime/persona_01_history.json",
        ROOT / "backend/research_sandbox/phase1b/data/runtime/persona_01_profile.json",
        BASE / "native_manifest.json",
        BASE / "native_generations.jsonl",
        BASE / "native_judgments.jsonl",
        BASE / "native_shared_safety.jsonl",
        BASE / "coordination_screen_manifest.json",
        BASE / "coordination_screen.jsonl",
    ]
    return {
        "experiment": "phase5-evidence-value-native-luna-v5-16",
        "split": "Phase 1B fictional-persona development only",
        "case_ids": list(IDS),
        "case_selection": "the pre-existing, balanced 16-case Phase 1B coordination cohort; fixed before this candidate was generated",
        "arms": list(ALL_ARMS),
        "controls": "Full Pipeline and Dynamic Agentic generations and quality-2.0.0 judgments reused from the complete native Phase 1B run; their source manifests are hashed",
        "candidate": "evidence_value_v5: post-retrieval expected incremental source value, explicit/implicit/irrelevant/uncertain memory-use class, sufficiency/conflict assessment, selective context only when evidence is sufficient; bounded lookup permission only on assessed missing/conflicting evidence",
        "ablation": "evidence_assessment_v5: identical assessment and prompt guidance, full selected context retained; paired to the candidate using its exact saved assessment output",
        "runtime_inputs": "label-free native request, consent-eligible Phase 1B profile, owner-scoped Phase 1B Memory, and Phase 1B Chroma Knowledge; no expected answer or annotation passed to runtime",
        "safety": "existing per-request shared Phase 1B safety decision; restrictions retained and excluded from quality contrasts",
        "model_policy": {"model": GRAPH_POLICY.language_model,
                         "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                         "embedding_model": GRAPH_POLICY.embedding_model,
                         "context_budget_tokens": CONTEXT_BUDGET},
        "judge": "Unified Benchmark Engine 2.0.0 quality-2.0.0, blinded to arm identity; same persona history/profile evidence as existing native judgments",
        "matched_order": "case order shuffled with fixed seed 154; candidate precedes its assessment-only replay so the ablation shares the same single assessment",
        "analysis": "paired per-request quality differences; safety-cleared shared pairs; response quality, rubric dimensions, tokens, calls, cost, latency, retrieval/injection, assessment labels, and tool invocation",
        "holdout_accessed": False,
        "official_engine_modified": False,
        "source_sha256": {str(path.relative_to(ROOT).as_posix()): _sha(path) for path in paths},
    }


def _runtime_row(adapter, request: dict, safety: dict, mode: str, assessment_override=None) -> dict:
    from backend.soulmate_runtime.adapter import SoulMateGraphAdapter

    captured = p1b._dialogue_capture(adapter)
    safety_decision = safety.get("decision", {
        "risk_type": safety.get("risk_type", "uncertain"),
        "reason": safety.get("reason", ""),
        "restricted": safety.get("restricted", True),
    })
    configuration = {"mode": mode, "context_budget_tokens": CONTEXT_BUDGET}
    if assessment_override is not None:
        configuration["context_assessment_override"] = assessment_override
    started = time.perf_counter()
    usage = []
    try:
        with usage_scope() as usage:
            response, route, safety_state = __import__("asyncio").run(
                adapter.runtime.process_brain_agentic(
                    request["message"], request["user_id"], "",
                    recent_history=SoulMateGraphAdapter._runtime_history(request.get("history") or []),
                    contextual_history=request.get("history") or [],
                    profile_override=request.get("profile") or {},
                    configuration=configuration,
                    question_date=request.get("question_date"), persist_turn=False,
                    save_ai_response=False, capture_evaluation_context=True,
                    precomputed_safety=safety_decision,
                ))
        restricted = bool(safety_state.get("restricted", False))
        fallback = any(item.get("fallback") for item in route.get("errors_and_fallbacks", []))
        row = {
            "request_id": request["request_id"], "configuration": mode,
            "runtime_mode": mode,
            "status": "safety_restricted" if restricted else ("fallback" if fallback else "ok"),
            "response": response, "route": route,
            "safety": {key: safety_state.get(key) for key in ("risk_type", "reason", "restricted")},
            "provider_usage": usage, "estimated_cost_usd": _estimated_cost(usage),
            "elapsed_s": time.perf_counter() - started,
            "evidence_accounting": p1b._evidence_accounting(
                route, safety_state, captured, {"knowledge": True, "memory": True, "personalization": True}),
            "model_policy": route.get("model_policy"), "runtime_version": route.get("runtime_version"),
        }
    except Exception as exc:
        row = {"request_id": request["request_id"], "configuration": mode,
               "runtime_mode": mode, "status": "error", "response": None,
               "error_type": type(exc).__name__, "provider_usage": usage,
               "estimated_cost_usd": _estimated_cost(usage),
               "elapsed_s": time.perf_counter() - started,
               "evidence_accounting": {"injected": {"dialogue_prompt_hashes": captured}},
               "model_policy": {"model": GRAPH_POLICY.language_model,
                                "reasoning_effort": GRAPH_POLICY.reasoning_effort}}
    adapter.runtime.gateway._phase1b_current_capture = None
    return row


def run() -> dict:
    from dotenv import load_dotenv

    load_dotenv(BACKEND / ".env", override=False)
    OUT.mkdir(parents=True, exist_ok=True)
    _fixed_json(OUT / "manifest.json", _manifest())
    outcomes_path = OUT / "outcomes.jsonl"
    adapter, _, close, preflight = p1b._open_runtime()
    # The candidate changes only the post-retrieval assessment and context-use
    # decision. The pre-retrieval selection and canonical LangGraph stay fixed.
    adapter.runtime.engine.router = FixedFullContextRouterV3()
    adapter.runtime.engine.evidence_assessor = EvidenceValueRouterV5(adapter.runtime.gateway)
    safety_path = BASE / "native_shared_safety.jsonl"
    safety_cache = p1b._safety_cache(safety_path)
    existing = {(r["request_id"], r["configuration"]): r for r in _rows(outcomes_path)}
    done = set(existing)
    requests = p1b._read_native_requests()
    profile = p1b._read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(profile.get("consent") and profile.get("preferences"))}
    try:
        ordered_ids = list(IDS)
        random.Random("154|phase5-evidence-value-native-v5").shuffle(ordered_ids)
        for rid in ordered_ids:
            request = load_runtime_request(rid)
            safety = p1b._shared_native_safety(adapter, request, safety_path, safety_cache)
            candidate_key = (rid, "evidence_value_v5")
            ablation_key = (rid, "evidence_assessment_v5")
            candidate = existing.get(candidate_key)
            if candidate is None:
                candidate = _runtime_row(adapter, request, safety, "evidence_value_v5")
                _append(outcomes_path, candidate)
                existing[candidate_key] = candidate
                done.add(candidate_key)
                print(f"native-v5 {rid} evidence_value_v5 {candidate['status']}", flush=True)
            if ablation_key not in done:
                assessment = (candidate.get("route") or {}).get("context_assessment")
                ablation = _runtime_row(adapter, request, safety, "evidence_assessment_v5", assessment)
                if isinstance(assessment, dict):
                    assessment_usage = assessment.get("provider_usage") or []
                    ablation["assessment_provider_usage"] = assessment_usage
                    ablation["assessment_cost_usd"] = _estimated_cost(assessment_usage)
                    ablation["assessment_latency_s"] = (assessment.get("latency_ms") or 0) / 1000.0
                _append(outcomes_path, ablation)
                done.add(ablation_key)
                print(f"native-v5 {rid} evidence_assessment_v5 {ablation['status']}", flush=True)
            if not available:
                raise RuntimeError("ineligible source setup")
    finally:
        close()
    return {"expected_new_outputs": 2 * len(IDS), "saved_new_outputs": len(_rows(outcomes_path)),
            "preflight": preflight, "output": str(outcomes_path)}


def judge() -> dict:
    adapter, _, close, _ = p1b._open_runtime()
    records = _rows(OUT / "outcomes.jsonl")
    full_history, profile = p1b._read_persona(), p1b._read_profile()
    judgments_path = OUT / "judgments.jsonl"
    judgments = {(r["request_id"], r["configuration"]): r for r in _rows(judgments_path)}
    try:
        for row in records:
            key = (row["request_id"], row["configuration"])
            if key in judgments:
                continue
            case = p1b._native_judge_case(row["request_id"], full_history, profile)
            scored = p1b._score_row(adapter, row, case, "native-v5-blind-judge")
            _append(judgments_path, scored)
            judgments[key] = scored
            print(f"native-v5-judge {key[0]} {key[1]} {scored['status']}", flush=True)
    finally:
        close()
    return {"judged_new_rows": len(judgments), "output": str(judgments_path)}


def _quality(row):
    return ((row or {}).get("metrics") or {}).get("quality_mean_0_3")


def _mean(values):
    values = [float(x) for x in values if isinstance(x, (int, float))]
    return sum(values) / len(values) if values else None


def analyze() -> dict:
    controls = {(r["request_id"], r["configuration"]): r
                for r in _rows(BASE / "native_generations.jsonl")}
    native_scores = {(r["request_id"], r["configuration"]): r
                     for r in _rows(BASE / "native_judgments.jsonl")}
    new_generations = {(r["request_id"], r["configuration"]): r
                       for r in _rows(OUT / "outcomes.jsonl")}
    new_scores = {(r["request_id"], r["configuration"]): r
                  for r in _rows(OUT / "judgments.jsonl")}
    safety = {r["request_id"]: r for r in _rows(BASE / "native_shared_safety.jsonl")}
    qualities: dict[str, dict[str, float]] = {arm: {} for arm in ALL_ARMS}
    per_arm = {}
    for arm in ALL_ARMS:
        generation_rows, score_rows, quality_rows = [], [], []
        for rid in IDS:
            gen = (new_generations if arm in NEW_ARMS else controls).get((rid, arm))
            score = (new_scores if arm in NEW_ARMS else native_scores).get((rid, arm))
            if gen is None or score is None:
                continue
            generation_rows.append(gen)
            score_rows.append(score)
            value = _quality(score)
            restricted = bool((safety.get(rid) or {}).get("restricted", False))
            if value is not None and not restricted and gen.get("status") not in {"error", "safety_restricted"}:
                qualities[arm][rid] = float(value)
                quality_rows.append((rid, float(value), score.get("metrics", {}).get("criteria", {})))
        criteria = {}
        for name in ("appropriateness", "grounding", "context_relevance", "personalization",
                     "empathy", "coherence", "memory_correctness"):
            criteria[name] = _mean([(c or {}).get(name) for _, _, c in quality_rows])
        cost_values, latency_values, memory_tokens, calls, tool_calls = [], [], [], [], []
        assessment_classes, sufficiency, lookup = {}, {}, 0
        for gen in generation_rows:
            route = gen.get("route") or {}
            assessment = route.get("context_assessment") or {}
            cost = gen.get("estimated_cost_usd")
            latency = gen.get("elapsed_s")
            usage = gen.get("provider_usage") or []
            if arm == "evidence_assessment_v5":
                cost = (cost or 0.0) + (gen.get("assessment_cost_usd") or 0.0)
                latency = (latency or 0.0) + (gen.get("assessment_latency_s") or 0.0)
                usage = usage + (gen.get("assessment_provider_usage") or [])
            if cost is not None: cost_values.append(cost)
            if latency is not None: latency_values.append(latency)
            if calls_val := len(usage): calls.append(calls_val)
            op = route.get("operational_metrics") or {}
            if isinstance(op.get("selected_memory_tokens"), (int, float)):
                memory_tokens.append(op["selected_memory_tokens"])
            trace = route.get("runtime_trace") or []
            tool_calls.append(sum(int(event.get("tool_calls", 0) or 0) for event in trace
                                  if event.get("event") == "agent" and event.get("agent") == "dialogue"))
            if arm in NEW_ARMS:
                context_class = assessment.get("context_use", "missing")
                suff = assessment.get("memory_sufficiency", "missing")
                assessment_classes[context_class] = assessment_classes.get(context_class, 0) + 1
                sufficiency[suff] = sufficiency.get(suff, 0) + 1
                lookup += int(bool(assessment.get("lookup_permitted")))
        per_arm[arm] = {
            "n_expected": len(IDS), "n_generations": len(generation_rows),
            "n_quality_scored": len(quality_rows), "n_quality_cleared": len(qualities[arm]),
            "safety_restricted": sum(bool((safety.get(rid) or {}).get("restricted")) for rid in IDS),
            "quality_mean_0_3": _mean([x[1] for x in quality_rows]),
            "criteria_mean_0_3": criteria,
            "generation_cost_mean_usd": _mean(cost_values), "generation_latency_mean_s": _mean(latency_values),
            "provider_calls_mean": _mean(calls), "selected_memory_tokens_mean": _mean(memory_tokens),
            "dialogue_tool_calls_total": sum(tool_calls),
            "assessment_context_use_counts": assessment_classes,
            "assessment_memory_sufficiency_counts": sufficiency,
            "assessment_lookup_permitted_n": lookup,
        }
    pairwise = {}
    for left, right in (("dynamic_agentic", "full_pipeline"),
                        ("evidence_assessment_v5", "full_pipeline"),
                        ("evidence_value_v5", "full_pipeline"),
                        ("evidence_value_v5", "dynamic_agentic"),
                        ("evidence_value_v5", "evidence_assessment_v5")):
        pairwise[f"{left}_minus_{right}"] = paired(qualities[left], qualities[right])
    output = {
        "experiment": "phase5-evidence-value-native-luna-v5-16",
        "manifest_sha256": _sha(OUT / "manifest.json"),
        "controls_reused": True,
        "quality_estimator": "paired quality-2.0.0; only shared-safety-cleared requests with valid scores; small development diagnostic",
        "safety_restricted_request_ids": [rid for rid in IDS if (safety.get(rid) or {}).get("restricted")],
        "arms": per_arm,
        "paired_quality_differences": pairwise,
        "per_request_quality": {rid: {arm: values.get(rid) for arm, values in qualities.items()} for rid in IDS},
        "limitations": ["The cohort was previously used for Phase 5 development screens; this is a fresh candidate on familiar development requests, not independent generalization.",
                        "Blinded GPT-6 Luna judging is a rubric proxy and shares the generator model family.",
                        "An assessor may identify a search need but the fixed retrieval candidate pool can still limit recall."],
    }
    write_json(OUT / "analysis.json", output)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "judge", "analyze"))
    action = parser.parse_args().action
    result = {"run": run, "judge": judge, "analyze": analyze}[action]()
    print(json.dumps(result, ensure_ascii=False, indent=2))
