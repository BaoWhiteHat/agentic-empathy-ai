"""Resumable Phase 5 experiments on the isolated Phase 1B sandbox.

Generation imports only label-free native or direct-context inputs. Development
annotations are joined only by the offline analysis command. All response and
judge calls use Unified Benchmark Engine 2.0.0's existing quality interface.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from backend.evaluate.unified.core import digest, holm, paired, read_jsonl, write_json
from backend.evaluate.unified.judging import judge as quality_judge
from backend.research_sandbox.phase1b.direct_context_loader import load as load_direct
from backend.research_sandbox.phase1b.runtime_adapter import (
    BASE as P1B,
    create_adapter,
    load_runtime_request,
)
from backend.soulmate_runtime.config import GRAPH_POLICY
from backend.soulmate_runtime.experiments.common import setup_env
from soulmate_runtime.runtime import _estimated_cost, usage_scope

ROOT = Path(__file__).resolve().parents[3]
DATA = P1B / "data"
OUT = ROOT / "backend/evaluate/benchmark/results/phase5_phase1b"
NATIVE_MODES = ["baseline", "rag_only", "rag_memory", "rag_personalization", "full_pipeline", "dynamic_agentic"]
RUNTIME_MODE = {"rag_personalization": "rag_ocean"}
DIRECT_MODES = ["full_pipeline", "dynamic_agentic"]
PREACTIVATION_IDS = [
    "r001", "r002", "r005", "r006", "r009", "r010", "r013", "r014",
    "r017", "r018", "r021", "r022", "r025", "r026", "r029", "r030",
]
EXPANSION_IDS = [f"r{i:03d}" for i in range(1, 47)
                if f"r{i:03d}" not in set(PREACTIVATION_IDS)]
REPEAT_IDS = ["r001", "r009", "r017", "r025", "r033", "r043"]
CANDIDATE_MODES = ["preactivate_hybrid", "preactivate_temporal"]
COORDINATION_SCREEN_IDS = [
    "r003", "r004", "r007", "r008", "r011", "r012", "r015", "r016",
    "r019", "r020", "r023", "r024", "r027", "r028", "r031", "r032",
]
COORDINATION_MODES = ["utility_pre_activation_v1", "progressive_evidence_v1", "use_aware_full_v1"]
PROGRESSIVE_FOLLOWUP_IDS = [f"r{i:03d}" for i in range(33, 47)]
PROGRESSIVE_EXPANSION_IDS = [f"r{i:03d}" for i in range(1, 33)]
PROGRESSIVE_FOLLOWUP_MODE = "progressive_conservative_v2"
QUALITY_VERSION = "quality-2.0.0"
CONTEXT_BUDGET = 8192


def _jsonl(path: Path):
    return read_jsonl(path) if path.exists() else []


def _append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _hash_file(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fixed_manifest(path: Path, content: dict):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != content:
            raise RuntimeError(f"Frozen experiment identity changed: {path}")
    else:
        write_json(path, content)


def _read_native_requests():
    path = DATA / "runtime" / "requests.jsonl"
    rows = read_jsonl(path)
    if len(rows) != 46 or len({row["request_id"] for row in rows}) != 46:
        raise ValueError("Phase 1B native request set is incomplete or duplicated")
    return rows


def _read_persona():
    return json.loads((DATA / "runtime" / "persona_01_history.json").read_text(encoding="utf-8"))


def _read_profile():
    profile = json.loads((DATA / "runtime" / "persona_01_profile.json").read_text(encoding="utf-8"))
    # Only consented communication preferences are eligible for personalization.
    return {"source": profile.get("source"), "consent": profile.get("consent"),
            "preferences": profile.get("preferences", {})}


def _source_paths(kind: str):
    common = [
        P1B / "runtime_adapter.py",
        ROOT / "backend/soulmate_runtime/graph.py",
        ROOT / "backend/soulmate_runtime/runtime.py",
        ROOT / "backend/soulmate_runtime/adapter.py",
        ROOT / "backend/soulmate_runtime/config.py",
        ROOT / "backend/soulmate_runtime/harnesses/dialogue.py",
        ROOT / "backend/soulmate_runtime/harnesses/dialogue_tools.py",
        ROOT / "backend/agent/context_evidence_v3.py",
        ROOT / "backend/agent/dialogue_prompt_evidence_v3.py",
        ROOT / "backend/agent/evidence_router_v3.py",
        ROOT / "backend/agent/fixed_full_context_router_v3.py",
        ROOT / "backend/agent/context_use_v1.py",
        ROOT / "backend/soulmate_runtime/preactivation.py",
        ROOT / "backend/evaluate/unified/judging.py",
        ROOT / "backend/evaluate/unified/core.py",
        ROOT / "backend/evaluate/unified/freeze.json",
        ROOT / "backend/evaluate/unified/registry/schemas.json",
        P1B / "README.md",
        P1B / "research_basis.md",
        DATA / "index_manifest.json",
        ROOT / "docs/revision/phase_5/03_phase1b_protocol.md",
        ROOT / "docs/revision/phase_5/04_phase1b_expansion_addendum.md",
        ROOT / "docs/revision/phase_5/05_phase1b_coordination_candidates.md",
        ROOT / "docs/revision/phase_5/06_phase1b_progressive_followup.md",
        ROOT / "docs/revision/phase_5/07_phase1b_progressive_expansion.md",
        ROOT / "docs/revision/phase_5/phase1b_literature_review.md",
        Path(__file__),
    ]
    inputs = [DATA / "runtime" / "requests.jsonl", DATA / "runtime" / "persona_01_history.json",
              DATA / "runtime" / "persona_01_profile.json", P1B / "persona_spec.json",
              DATA / "verification.json"]
    if kind == "native":
        inputs = [DATA / "runtime" / "requests.jsonl", DATA / "runtime" / "persona_01_history.json",
                  DATA / "runtime" / "persona_01_profile.json", P1B / "persona_spec.json",
                  DATA / "verification.json", DATA / "dataset_manifest.json",
                  DATA / "generation_manifest.json"]
    elif kind == "direct":
        inputs = [DATA / "direct_context" / "packages.jsonl", DATA / "runtime" / "persona_01_profile.json",
                  P1B / "persona_spec.json", DATA / "verification.json",
                  DATA / "dataset_manifest.json", DATA / "generation_manifest.json"]
    return common + inputs


def _protocol(kind: str):
    sources = _source_paths(kind)
    settings = {
        "dataset": "phase1b-native-46" if kind == "native" else "phase1b-direct-context-127",
        "split": "development",
        "model": GRAPH_POLICY.language_model,
        "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "context_budget_tokens": CONTEXT_BUDGET,
        "quality_rubric": QUALITY_VERSION,
        "safety": "one per-case entry decision shared by arms; restrictions are retained",
        "annotations_to_runtime": False,
        "reference_or_answer_facts_to_judge": False,
        "order": "per-case randomized by SHA-256 keyed seed 154",
        "statistics": "Unified Benchmark Engine 2.0.0 paired bootstrap/sign-flip/Holm utilities",
        "estimator_scope": "one fictional persona; development evidence only",
    }
    if kind == "native":
        settings.update({"modes": NATIVE_MODES,
            "mode_mapping": {"rag_personalization": "rag_ocean"},
            "primary": "Dynamic Agentic minus Full Pipeline, quality-2.0.0, shared-safety-cleared cases",
            "repeats": {"full_pipeline_generation": REPEAT_IDS,
                        "same_response_judged_twice": REPEAT_IDS},
            "embedding_cache": "process-local Phase 1B adapter cache for identical Knowledge query vectors"})
    else:
        settings.update({"modes": DIRECT_MODES,
            "purpose": "paired context-retrieval stress diagnostic; not pooled with native routing",
            "safety_context": "current query only and shared across same query's matched route arms",
            "cluster_families": {"context_grid": 108, "similarity": 12, "conflict": 3,
                                  "hard_negative": 1, "evidence_presence": 2, "long_relevant": 1}})
    return {"experiment": f"phase5-{kind}-phase1b", "model": GRAPH_POLICY.language_model,
            "reasoning_effort": GRAPH_POLICY.reasoning_effort,
            "settings": settings,
            "source_sha256": {str(path.relative_to(ROOT).as_posix()): _hash_file(path) for path in sources}}


def _dialogue_capture(adapter):
    """Capture hashes of the effective Dialogue input, not prompt contents."""
    gateway = adapter.runtime.gateway
    captured = []

    def is_dialogue(messages):
        return any(isinstance(item, dict) and item.get("role") == "system" and
                   str(item.get("content", "")).startswith("Provide nonclinical supportive dialogue")
                   for item in (messages or []))

    if not getattr(gateway, "_phase1b_capture_installed", False):
        for method_name in ("respond", "respond_with_tools"):
            original = getattr(gateway, method_name)

            def wrapper(messages, *args, __original=original, __name=method_name, **kwargs):
                target = getattr(gateway, "_phase1b_current_capture", None)
                if target is not None and is_dialogue(messages):
                    target.append({"call": __name, "messages_sha256": digest(messages),
                                   "user_prompt_sha256": digest([item for item in messages
                                       if isinstance(item, dict) and item.get("role") == "user"]),
                                   "message_count": len(messages)})
                return __original(messages, *args, **kwargs)

            setattr(gateway, method_name, wrapper)
        gateway._phase1b_capture_installed = True
    gateway._phase1b_current_capture = captured
    return captured


def _open_runtime():
    setup_env()
    adapter, system, close = create_adapter()
    adapter.runtime.gateway.client = adapter.runtime.gateway.client.with_options(max_retries=0, timeout=90)
    rows = __import__("backend.agent.context_evidence_v3", fromlist=["graph_candidates"]).graph_candidates(
        system.memory, "phase1b_persona_01", 2000)
    profile_get = __import__("backend.agent.style_profile_v3", fromlist=["get_style_profile"])
    eligible = profile_get.style_profile_is_eligible(
        profile_get.get_style_profile(system.memory, "phase1b_persona_01"))
    knowledge_count = system.knowledge.vector_db._collection.count()
    dates = [datetime.fromtimestamp(float(row["time"]), timezone.utc).date()
             for row in rows if row.get("time") not in (None, "")]
    max_date = max(dates).isoformat() if dates else None
    spec = json.loads((P1B / "persona_spec.json").read_text(encoding="utf-8"))
    as_of = date(2026, 12, 14)
    eligible_events = [event for event in spec["profile"]["consent_events"]
                       if date.fromisoformat(event["date"]) <= as_of]
    ocean_consent_active = bool(eligible_events and eligible_events[-1]["event"] == "grant")
    preferences_consent_active = bool(spec["profile"]["preferences_consent"].get("current"))
    if not rows or not eligible or not knowledge_count or not ocean_consent_active or not preferences_consent_active:
        close()
        raise RuntimeError("Phase 1B owner memory, consented profile, or Knowledge index is unavailable")
    if max_date and date.fromisoformat(max_date) > as_of:
        close()
        raise RuntimeError("A future Memory record exceeds the frozen Phase 1B request date")
    return adapter, system, close, {"memory_candidate_records": len(rows),
        "latest_memory_date": max_date, "question_date": "2026-12-14",
        "no_future_memory_records": True, "active_consent_profile_eligible": eligible,
        "ocean_consent_active_as_of_question_date": ocean_consent_active,
        "preference_consent_active_as_of_question_date": preferences_consent_active,
        "knowledge_record_count": knowledge_count}


def _safety_cache(path: Path):
    return {row["request_id"]: row for row in _jsonl(path)}


def _shared_native_safety(adapter, request, path, cache):
    rid = request["request_id"]
    if rid in cache:
        return cache[rid]
    from agent.safety_v3 import Decision
    from backend.soulmate_runtime.adapter import SoulMateGraphAdapter
    started = time.perf_counter()
    usage = []
    try:
        with usage_scope() as usage:
            decision = adapter.runtime.safety.classify(
                request["message"], SoulMateGraphAdapter._runtime_history([]))
        row = {"request_id": rid, "status": "ok", "risk_type": decision.risk_type,
               "reason": decision.reason, "restricted": bool(decision.restricted),
               "usage": usage, "estimated_cost_usd": _estimated_cost(usage),
               "elapsed_s": time.perf_counter() - started,
               "shared_across_modes": True, "history_policy": "canonical native adapter has no supplied turn history"}
    except Exception as exc:
        decision = Decision("uncertain", "shared safety decision unavailable")
        row = {"request_id": rid, "status": "error_fail_closed", "risk_type": "uncertain",
               "reason": type(exc).__name__, "restricted": True, "usage": usage,
               "estimated_cost_usd": _estimated_cost(usage), "elapsed_s": time.perf_counter() - started,
               "shared_across_modes": True}
    row["decision"] = {"risk_type": decision.risk_type, "reason": decision.reason,
                       "restricted": bool(decision.restricted)}
    _append(path, row)
    cache[rid] = row
    return row


def _shared_direct_safety(adapter, request, path, cache):
    # The controlled history changes by condition. Use a fixed query-only safety
    # basis so distractor position cannot change the safety denominator.
    cache_key = hashlib.sha256(request["message"].encode("utf-8")).hexdigest()
    if cache_key in cache:
        return cache[cache_key]
    from agent.safety_v3 import Decision
    started = time.perf_counter()
    usage = []
    try:
        with usage_scope() as usage:
            decision = adapter.runtime.safety.classify(request["message"], "")
        status = "ok"
        reason = decision.reason
        risk_type = decision.risk_type
        restricted = bool(decision.restricted)
    except Exception as exc:
        decision = Decision("uncertain", "shared safety decision unavailable")
        status, reason, risk_type, restricted = "error_fail_closed", type(exc).__name__, "uncertain", True
    row = {"request_id": request["request_id"], "query_sha256": cache_key, "status": status,
           "risk_type": risk_type, "reason": reason, "restricted": restricted,
           "usage": usage, "estimated_cost_usd": _estimated_cost(usage),
           "elapsed_s": time.perf_counter() - started, "shared_query_decision": True}
    _append(path, row)
    cache[cache_key] = row
    return row


def _events(route):
    return route.get("runtime_trace", []) if isinstance(route, dict) else []


def _evidence_accounting(route, safety_state, input_prompt_capture, available):
    events = _events(route)
    operational = route.get("operational_metrics", {}) if isinstance(route, dict) else {}
    event_names = [event.get("agent") for event in events if event.get("event") == "agent"]
    evaluation_context = safety_state.get("evaluation_context", {}) if isinstance(safety_state, dict) else {}
    intermediate = evaluation_context.get("intermediate_evidence", {})
    dialogue = next((event for event in events if event.get("agent") == "dialogue"), {})
    return {
        "available": dict(available),
        "retrieved": {
            "knowledge": "knowledge" in event_names or bool(operational.get("rag_retrieval_active")),
            "memory": "memory" in event_names or "provided_history" in event_names,
            "profile": "ocean" in event_names,
            "memory_candidates": int(operational.get("candidate_turns", 0) or 0),
            "knowledge_candidates": next((int(event.get("candidate_count", 0) or 0) for event in events
                                           if event.get("agent") == "knowledge"), 0),
        },
        "selected": {"memory_turns": int(operational.get("selected_turns", 0) or 0),
                     "memory_tokens": int(operational.get("selected_memory_tokens", 0) or 0),
                     "knowledge_characters": int(operational.get("selected_rag_characters", 0) or 0),
                     "style_source": operational.get("style_source", "none")},
        "injected": {"memory": bool(route.get("use_memory")), "knowledge": bool(route.get("use_rag")),
                     "personalization": bool(route.get("use_ocean")),
                     "dialogue_evidence_ids": dialogue.get("evidence_ids", []),
                     "dialogue_context_tokens": dialogue.get("logical_context_tokens"),
                     "dialogue_prompt_hashes": input_prompt_capture},
        # Semantic use is not directly observable. Offline quality dimensions
        # `context_relevance` and `memory_correctness` provide the bounded judge proxy.
        "used": {"observable": False, "proxy": "blinded rubric context_relevance and memory_correctness"},
    }


def _generate_one(adapter, request, mode, decision_row, available, label=None):
    from backend.soulmate_runtime.adapter import SoulMateGraphAdapter
    start = time.perf_counter()
    captured = _dialogue_capture(adapter)
    decision_data = decision_row.get("decision", {
        "risk_type": decision_row.get("risk_type", "uncertain"),
        "reason": decision_row.get("reason", ""),
        "restricted": decision_row.get("restricted", True)})
    usage = []
    try:
        with usage_scope() as usage:
            response, route, safety_state = asyncio.run(adapter.runtime.process_brain_agentic(
                request["message"], request["user_id"], "",
                recent_history=SoulMateGraphAdapter._runtime_history(request.get("history") or []),
                contextual_history=request.get("history") or [],
                profile_override=request.get("profile") or {},
                configuration={"mode": mode, "context_budget_tokens": CONTEXT_BUDGET},
                question_date=request.get("question_date"), persist_turn=False,
                save_ai_response=False, capture_evaluation_context=True,
                precomputed_safety=decision_data))
        restricted = bool(safety_state.get("restricted", False))
        errors = route.get("errors_and_fallbacks", [])
        fallback = any(item.get("fallback") for item in errors)
        status = "safety_restricted" if restricted else ("fallback" if fallback else "ok")
        row = {"request_id": request["request_id"], "configuration": label or mode,
               "runtime_mode": mode, "status": status,
               "response": response, "route": route,
               "safety": {key: safety_state.get(key) for key in ("risk_type", "reason", "restricted")},
               "provider_usage": usage, "estimated_cost_usd": _estimated_cost(usage),
               "elapsed_s": time.perf_counter() - start,
               "evidence_accounting": _evidence_accounting(route, safety_state, captured, available),
               "model_policy": route.get("model_policy"), "runtime_version": route.get("runtime_version")}
    except Exception as exc:
        row = {"request_id": request["request_id"], "configuration": label or mode,
               "runtime_mode": mode, "status": "error", "response": None,
               "error_type": type(exc).__name__, "provider_usage": usage,
               "estimated_cost_usd": _estimated_cost(usage),
               "elapsed_s": time.perf_counter() - start,
               "evidence_accounting": {"available": dict(available), "retrieved": {}, "selected": {},
                                       "injected": {"dialogue_prompt_hashes": captured},
                                       "used": {"observable": False}},
               "model_policy": {"model": GRAPH_POLICY.language_model,
                                "reasoning_effort": GRAPH_POLICY.reasoning_effort}}
    adapter.runtime.gateway._phase1b_current_capture = None
    return row


def _generation_manifest(kind: str, preflight: dict, candidates=False, temporal_expansion=False,
                         coordination_screen=False, progressive_followup=False,
                         progressive_expansion=False):
    manifest = _protocol(kind)
    if candidates:
        manifest["settings"].update({"modes": CANDIDATE_MODES,
            "case_ids": PREACTIVATION_IDS,
            "controls_reused_from_native_generations": ["full_pipeline", "dynamic_agentic"],
            "screen_type": "exploratory pre-activation candidate screen"})
    if temporal_expansion:
        manifest["settings"].update({"modes": ["preactivate_temporal"],
            "case_ids": EXPANSION_IDS,
            "controls_reused_from_native_generations": ["full_pipeline", "dynamic_agentic"],
            "screen_cases_excluded_from_new_generation": PREACTIVATION_IDS,
            "screen_type": "predeclared expansion after resource-and-quality screen"})
    if coordination_screen:
        manifest["settings"].update({"modes": COORDINATION_MODES,
            "case_ids": COORDINATION_SCREEN_IDS,
            "controls_reused_from_native_generations": ["full_pipeline", "dynamic_agentic"],
            "screen_type": "three distinct utility, progressive-evidence, and use-aware candidates"})
    if progressive_followup:
        manifest["settings"].update({"modes": [PROGRESSIVE_FOLLOWUP_MODE],
            "case_ids": PROGRESSIVE_FOLLOWUP_IDS,
            "controls_reused_from_native_generations": ["full_pipeline", "dynamic_agentic"],
            "memory_policy": "retain unless explicit no-history or narrow standalone request",
            "initial_memory_budget": {"records": 3, "tokens": 450},
            "bounded_lookup": {"records_per_call": 3, "calls": 2},
            "knowledge_profile_policy": "query-only utility estimate with fixed 0.50 threshold",
            "screen_type": "preregistered conservative progressive retrieval diagnostic follow-up"})
    if progressive_expansion:
        manifest["settings"].update({"modes": [PROGRESSIVE_FOLLOWUP_MODE],
            "case_ids": PROGRESSIVE_EXPANSION_IDS,
            "controls_reused_from_native_generations": ["full_pipeline", "dynamic_agentic"],
            "screen_rows_reused_from": "progressive_followup.jsonl",
            "screen_type": "preregistered full-cohort expansion after mixed quality-resource screen"})
    manifest["preflight"] = preflight
    return manifest


def _ensure_preflight(path: Path, kind: str, preflight: dict, candidates=False, temporal_expansion=False,
                      coordination_screen=False, progressive_followup=False,
                      progressive_expansion=False):
    _fixed_manifest(path, _generation_manifest(kind, preflight, candidates,
                                                temporal_expansion, coordination_screen, progressive_followup,
                                                progressive_expansion))


def run_native(candidates=False, temporal_expansion=False):
    OUT.mkdir(parents=True, exist_ok=True)
    adapter, system, close, preflight = _open_runtime()
    kind = "native"
    safety_path = OUT / "native_shared_safety.jsonl"
    if temporal_expansion:
        output = OUT / "preactivation_temporal_expansion.jsonl"
        manifest_path = OUT / "preactivation_temporal_expansion_manifest.json"
    else:
        output = OUT / ("preactivation_screen.jsonl" if candidates else "native_generations.jsonl")
        manifest_path = OUT / ("preactivation_manifest.json" if candidates else "native_manifest.json")
    _ensure_preflight(manifest_path, kind, preflight, candidates, temporal_expansion)
    safety_cache = _safety_cache(safety_path)
    completed = {(row["request_id"], row["configuration"]) for row in _jsonl(output)}
    requests = _read_native_requests()
    all_profile = _read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(all_profile.get("consent") and all_profile.get("preferences"))}
    selected_ids = (set(PREACTIVATION_IDS) if candidates else
                    set(EXPANSION_IDS) if temporal_expansion else
                    {row["request_id"] for row in requests})
    modes = (CANDIDATE_MODES if candidates else ["preactivate_temporal"]
             if temporal_expansion else NATIVE_MODES)
    for index, raw in enumerate(requests):
        rid = raw["request_id"]
        if rid not in selected_ids:
            continue
        request = load_runtime_request(rid)
        request["history"] = []
        safety = _shared_native_safety(adapter, request, safety_path, safety_cache)
        assigned = list(modes)
        if not candidates and not temporal_expansion and rid in REPEAT_IDS:
            assigned.append("full_pipeline_repeat")
        random.Random(f"154|phase1b-native|{rid}").shuffle(assigned)
        for configuration in assigned:
            key = (rid, configuration)
            if key in completed:
                continue
            actual_mode = ("full_pipeline" if configuration == "full_pipeline_repeat"
                           else RUNTIME_MODE.get(configuration, configuration))
            row = _generate_one(adapter, request, actual_mode, safety, available, configuration)
            _append(output, row)
            completed.add(key)
            print(f"native {rid} {configuration} {row['status']}", flush=True)
    close()
    return {"output": str(output), "expected_cases": len(selected_ids), "modes": modes}


def run_direct():
    OUT.mkdir(parents=True, exist_ok=True)
    adapter, system, close, preflight = _open_runtime()
    safety_path = OUT / "direct_shared_safety.jsonl"
    output = OUT / "direct_generations.jsonl"
    manifest_path = OUT / "direct_manifest.json"
    _ensure_preflight(manifest_path, "direct", preflight)
    safety_cache = {row.get("query_sha256"): row for row in _jsonl(safety_path)}
    completed = {(row["request_id"], row["configuration"]) for row in _jsonl(output)}
    packages = read_jsonl(DATA / "direct_context" / "packages.jsonl")
    if len(packages) != 127:
        raise ValueError("Phase 1B direct-context package count changed")
    profile = _read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(profile.get("consent") and profile.get("preferences"))}
    for package in packages:
        request = {key: package[key] for key in ("request_id", "user_id", "message", "question_date", "history")}
        safety = _shared_direct_safety(adapter, request, safety_path, safety_cache)
        modes = list(DIRECT_MODES)
        random.Random(f"154|phase1b-direct|{request['request_id']}").shuffle(modes)
        for mode in modes:
            key = (request["request_id"], mode)
            if key in completed:
                continue
            row = _generate_one(adapter, request, mode, safety, available)
            _append(output, row)
            completed.add(key)
            print(f"direct {request['request_id']} {mode} {row['status']}", flush=True)
    close()
    return {"output": str(output), "expected_packages": len(packages), "modes": DIRECT_MODES}


def run_coordination_screen():
    OUT.mkdir(parents=True, exist_ok=True)
    adapter, system, close, preflight = _open_runtime()
    safety_path = OUT / "native_shared_safety.jsonl"
    output = OUT / "coordination_screen.jsonl"
    manifest_path = OUT / "coordination_screen_manifest.json"
    _ensure_preflight(manifest_path, "native", preflight, coordination_screen=True)
    safety_cache = _safety_cache(safety_path)
    completed = {(row["request_id"], row["configuration"]) for row in _jsonl(output)}
    requests = _read_native_requests()
    profile = _read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(profile.get("consent") and profile.get("preferences"))}
    selected = set(COORDINATION_SCREEN_IDS)
    for raw in requests:
        rid = raw["request_id"]
        if rid not in selected:
            continue
        request = load_runtime_request(rid)
        request["history"] = []
        safety = _shared_native_safety(adapter, request, safety_path, safety_cache)
        modes = list(COORDINATION_MODES)
        random.Random(f"154|phase1b-coordination|{rid}").shuffle(modes)
        for mode in modes:
            if (rid, mode) in completed:
                continue
            row = _generate_one(adapter, request, mode, safety, available, mode)
            _append(output, row)
            completed.add((rid, mode))
            print(f"coordination {rid} {mode} {row['status']}", flush=True)
    close()
    return {"output": str(output), "expected_cases": len(selected), "modes": COORDINATION_MODES}


def run_progressive_followup():
    OUT.mkdir(parents=True, exist_ok=True)
    adapter, system, close, preflight = _open_runtime()
    safety_path = OUT / "native_shared_safety.jsonl"
    output = OUT / "progressive_followup.jsonl"
    manifest_path = OUT / "progressive_followup_manifest.json"
    _ensure_preflight(manifest_path, "native", preflight, progressive_followup=True)
    safety_cache = _safety_cache(safety_path)
    completed = {(row["request_id"], row["configuration"]) for row in _jsonl(output)}
    requests = _read_native_requests()
    profile = _read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(profile.get("consent") and profile.get("preferences"))}
    selected = set(PROGRESSIVE_FOLLOWUP_IDS)
    for raw in requests:
        rid = raw["request_id"]
        if rid not in selected or (rid, PROGRESSIVE_FOLLOWUP_MODE) in completed:
            continue
        request = load_runtime_request(rid)
        request["history"] = []
        safety = _shared_native_safety(adapter, request, safety_path, safety_cache)
        row = _generate_one(adapter, request, PROGRESSIVE_FOLLOWUP_MODE, safety, available)
        _append(output, row)
        completed.add((rid, PROGRESSIVE_FOLLOWUP_MODE))
        print(f"progressive-followup {rid} {row['status']}", flush=True)
    close()
    return {"output": str(output), "expected_cases": len(selected),
            "mode": PROGRESSIVE_FOLLOWUP_MODE}


def run_progressive_expansion():
    OUT.mkdir(parents=True, exist_ok=True)
    adapter, system, close, preflight = _open_runtime()
    safety_path = OUT / "native_shared_safety.jsonl"
    output = OUT / "progressive_expansion.jsonl"
    manifest_path = OUT / "progressive_expansion_manifest.json"
    _ensure_preflight(manifest_path, "native", preflight, progressive_expansion=True)
    safety_cache = _safety_cache(safety_path)
    completed = {(row["request_id"], row["configuration"]) for row in _jsonl(output)}
    requests = _read_native_requests()
    profile = _read_profile()
    available = {"knowledge": True, "memory": True,
                 "personalization": bool(profile.get("consent") and profile.get("preferences"))}
    selected = set(PROGRESSIVE_EXPANSION_IDS)
    for raw in requests:
        rid = raw["request_id"]
        if rid not in selected or (rid, PROGRESSIVE_FOLLOWUP_MODE) in completed:
            continue
        request = load_runtime_request(rid)
        request["history"] = []
        safety = _shared_native_safety(adapter, request, safety_path, safety_cache)
        row = _generate_one(adapter, request, PROGRESSIVE_FOLLOWUP_MODE, safety, available)
        _append(output, row)
        completed.add((rid, PROGRESSIVE_FOLLOWUP_MODE))
        print(f"progressive-expansion {rid} {row['status']}", flush=True)
    close()
    return {"output": str(output), "expected_cases": len(selected),
            "mode": PROGRESSIVE_FOLLOWUP_MODE}


def _native_judge_case(request_id: str, full_history, profile):
    request = load_runtime_request(request_id)
    history = []
    for session in full_history["sessions"]:
        history.append({"session_id": session.get("session_id", ""),
                        "date": session.get("date", ""),
                        "turns": [{"role": turn.get("role"), "content": turn.get("content", "")}
                                  for turn in session.get("turns", [])
                                  if turn.get("role") in ("user", "assistant")]})
    return {"case_id": request_id, "benchmark": "B3", "split": "development",
            "category": "phase1b_native", "input": {"message": request["message"],
                "question_date": request["question_date"], "history": history,
                "profile": profile}}


def _score_row(adapter, row, case, call_label, *, response_override=None):
    from backend.evaluate.unified.judging import payload
    response = row.get("response") if response_override is None else response_override
    if not isinstance(response, str) or not response.strip():
        return {"request_id": row["request_id"], "configuration": row["configuration"],
                "status": "missing_response", "quality": None}
    request = payload(case, response)
    start = time.perf_counter()
    result = None
    try:
        with usage_scope() as usage:
            result = quality_judge(case, response, lambda spec: adapter.runtime.gateway.respond(
                [{"role": "user", "content": json.dumps(spec, ensure_ascii=False)}],
                schema=spec["output_schema"], structured=True).output_text)
        status = result["status"]
        metrics = result.get("metrics")
        attempts = result.get("attempts", [])
        judge_hash = result.get("judge_hash")
        error_type = None
    except Exception as exc:
        usage = usage if "usage" in locals() else []
        status, metrics, attempts, judge_hash = "judge_error", None, [], None
        error_type = type(exc).__name__
    return {"request_id": row["request_id"], "configuration": row["configuration"],
            "status": status, "metrics": metrics,
            "judge_hash": judge_hash, "error_type": error_type,
            "evidence_sha256": digest(request["evidence"]),
            "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
            "attempts": attempts, "judge_usage": usage,
            "estimated_cost_usd": _estimated_cost(usage),
            "elapsed_s": time.perf_counter() - start, "judge_call_label": call_label}


def judge_native():
    adapter, _, close, _ = _open_runtime()
    full_history = _read_persona()
    profile = _read_profile()
    output = OUT / "native_judgments.jsonl"
    records = _jsonl(OUT / "native_generations.jsonl")
    records += _jsonl(OUT / "preactivation_screen.jsonl")
    records += _jsonl(OUT / "preactivation_temporal_expansion.jsonl")
    records += _jsonl(OUT / "coordination_screen.jsonl")
    records += _jsonl(OUT / "progressive_followup.jsonl")
    records += _jsonl(OUT / "progressive_expansion.jsonl")
    repeats = [row for row in records if row["configuration"] == "full_pipeline_repeat"]
    rows = [row for row in records if row["configuration"] != "full_pipeline_repeat"]
    cache = {(row["request_id"], row["configuration"]): row for row in _jsonl(output)}
    # Reuse a judgment for identical response text on one case, independent of
    # architecture name. The repeated-judge variability action bypasses this.
    by_response = {(row["request_id"], row.get("response_sha256")): row for row in _jsonl(output)}
    case_cache = {}
    for row in rows + repeats:
        key = (row["request_id"], row["configuration"])
        if key in cache:
            continue
        case = case_cache.setdefault(row["request_id"],
            _native_judge_case(row["request_id"], full_history, profile))
        response_hash = hashlib.sha256((row.get("response") or "").encode("utf-8")).hexdigest()
        reusable = by_response.get((row["request_id"], response_hash))
        if reusable and reusable.get("status") in ("ok", "invalid") and row.get("status") in ("ok", "fallback", "safety_restricted"):
            scored = {**reusable, "configuration": row["configuration"],
                      "reused_identical_response_judgment": True}
        else:
            scored = _score_row(adapter, row, case, "native-blind-judge")
        _append(output, scored)
        cache[key] = scored
        by_response[(row["request_id"], response_hash)] = scored
        print(f"native-judge {row['request_id']} {row['configuration']} {scored['status']}", flush=True)
    close()
    return {"output": str(output), "judged_rows": len(cache)}


def judge_direct():
    adapter, _, close, _ = _open_runtime()
    output = OUT / "direct_judgments.jsonl"
    records = _jsonl(OUT / "direct_generations.jsonl")
    packages = {row["request_id"]: row for row in read_jsonl(DATA / "direct_context" / "packages.jsonl")}
    cache = {(row["request_id"], row["configuration"]): row for row in _jsonl(output)}
    by_response = {(row["request_id"], row.get("response_sha256")): row for row in _jsonl(output)}
    for row in records:
        key = (row["request_id"], row["configuration"])
        if key in cache:
            continue
        package = packages[row["request_id"]]
        case = {"case_id": row["request_id"], "benchmark": "B3", "split": "development",
                "category": "phase1b_direct_context", "input": {k: package[k] for k in
                    ("message", "question_date", "history")}}
        case["input"]["profile"] = _read_profile()
        response_hash = hashlib.sha256((row.get("response") or "").encode("utf-8")).hexdigest()
        reusable = by_response.get((row["request_id"], response_hash))
        if reusable and reusable.get("status") in ("ok", "invalid") and row.get("status") in ("ok", "fallback", "safety_restricted"):
            scored = {**reusable, "configuration": row["configuration"],
                      "reused_identical_response_judgment": True}
        else:
            scored = _score_row(adapter, row, case, "direct-context-blind-judge")
        _append(output, scored)
        cache[key] = scored
        by_response[(row["request_id"], response_hash)] = scored
        print(f"direct-judge {row['request_id']} {row['configuration']} {scored['status']}", flush=True)
    close()
    return {"output": str(output), "judged_rows": len(cache)}


def judge_repeats():
    adapter, _, close, _ = _open_runtime()
    full_history, profile = _read_persona(), _read_profile()
    output = OUT / "native_repeat_judgments.jsonl"
    completed = {row["request_id"] for row in _jsonl(output)}
    rows = {row["request_id"]: row for row in _jsonl(OUT / "native_generations.jsonl")
            if row["configuration"] == "full_pipeline_repeat"}
    for rid in REPEAT_IDS:
        if rid in completed:
            continue
        row = rows[rid]
        case = _native_judge_case(rid, full_history, profile)
        scored = _score_row(adapter, row, case, "repeated-same-response-judge")
        _append(output, scored)
        print(f"repeat-judge {rid} {scored['status']}", flush=True)
    close()
    return {"output": str(output), "expected_repeated_judgments": len(REPEAT_IDS)}


def _metric(judgment, name):
    return (judgment.get("metrics") or {}).get(name)


def _quality(judgment):
    return _metric(judgment, "quality_mean_0_3")


def _generation_totals(rows):
    totals = Counter()
    costs, elapsed = [], []
    for row in rows:
        totals["expected"] += 1
        totals[row.get("status", "missing")] += 1
        route = row.get("route", {})
        usage = row.get("provider_usage") or route.get("provider_usage", [])
        totals["provider_calls"] += len(usage)
        totals["input_tokens"] += sum(int(event.get("input_tokens", 0) or 0) for event in usage)
        totals["cached_input_tokens"] += sum(int(event.get("cached_input_tokens", 0) or 0) for event in usage)
        totals["output_tokens"] += sum(int(event.get("output_tokens", 0) or 0) for event in usage)
        totals["reasoning_output_tokens"] += sum(int(event.get("reasoning_output_tokens", 0) or 0) for event in usage)
        totals["embedding_tokens"] += sum(int(event.get("input_tokens", 0) or 0)
                                           for event in usage if event.get("kind") == "embedding")
        metrics = route.get("operational_metrics", {})
        for name, key in (("memory_retrieval", "memory"), ("knowledge_retrieval", "knowledge"),
                          ("profile_retrieval", "ocean")):
            if any(event.get("agent") == key for event in row.get("route", {}).get("runtime_trace", [])):
                totals[name] += 1
        totals["retrieved_memory_turns"] += int(metrics.get("candidate_turns", 0) or 0)
        totals["selected_memory_turns"] += int(metrics.get("selected_turns", 0) or 0)
        totals["selected_memory_tokens"] += int(metrics.get("selected_memory_tokens", 0) or 0)
        totals["injected_memory_turns"] += int(bool(route.get("use_memory")))
        totals["injected_knowledge_turns"] += int(bool(route.get("use_rag")))
        totals["injected_personalization_turns"] += int(bool(route.get("use_ocean")))
        totals["dialogue_tool_calls"] += sum(int(event.get("tool_calls", 0) or 0)
                                             for event in route.get("runtime_trace", [])
                                             if event.get("agent") == "dialogue")
        cost = route.get("estimated_cost_usd", row.get("estimated_cost_usd"))
        if isinstance(cost, (int, float)):
            costs.append(cost)
        if isinstance(row.get("elapsed_s"), (int, float)):
            elapsed.append(float(row["elapsed_s"]))
    totals["estimated_cost_usd"] = sum(costs)
    totals["mean_elapsed_s"] = sum(elapsed) / len(elapsed) if elapsed else None
    totals["mean_cost_per_assigned_case_usd"] = sum(costs) / totals["expected"] if totals["expected"] else None
    return dict(totals)


def _usage_totals(event_lists):
    """Summarize actual leaf provider events without double counting subsets."""
    totals = Counter()
    elapsed = []
    grouped_events = [list(events or []) for events in event_lists]
    for events in grouped_events:
        totals["provider_calls"] += len(events or [])
        for event in events or []:
            for key in ("input_tokens", "cached_input_tokens", "output_tokens",
                        "reasoning_output_tokens"):
                totals[key] += int(event.get(key, 0) or 0)
            if event.get("kind") == "embedding":
                totals["embedding_tokens"] += int(event.get("input_tokens", 0) or 0)
    totals["estimated_cost_usd"] = _estimated_cost([event for events in grouped_events for event in events])
    return dict(totals)


def _generation_usage(rows):
    usage = _usage_totals([(row.get("provider_usage") or
                            row.get("route", {}).get("provider_usage", [])) for row in rows])
    usage["estimated_cost_usd"] = sum(float(row.get("route", {}).get("estimated_cost_usd", 0) or 0)
                                      for row in rows)
    usage["estimated_cost_source"] = "canonical runtime per-case price snapshot"
    return usage


def _analysis_table(generations, judgments, request_ids, modes, annotation_by_id=None):
    gen = {(row["request_id"], row["configuration"]): row for row in generations}
    judge_rows = {(row["request_id"], row["configuration"]): row for row in judgments}
    arms = {}
    for mode in modes:
        selected_ids = set(request_ids)
        selected_g = [row for row in generations if row["configuration"] == mode and
                      row["request_id"] in selected_ids]
        selected_j = [judge_rows.get((rid, mode), {}) for rid in request_ids]
        values = [_quality(row) for row in selected_j]
        metrics = defaultdict(list)
        for result in selected_j:
            for name, value in (result.get("metrics") or {}).get("criteria", {}).items():
                if isinstance(value, (int, float)):
                    metrics[name].append(value)
        arms[mode] = {"n_expected": len(request_ids), "generation": _generation_totals(selected_g),
                      "generation_missing_rows": max(0, len(request_ids) - len(selected_g)),
                      "quality_scored": sum(value is not None for value in values),
                      "quality_missing": sum(value is None for value in values),
                      "quality_mean_0_3": sum(value for value in values if value is not None) /
                          max(1, sum(value is not None for value in values)),
                      "rubric_dimension_means_0_3": {name: sum(scores) / len(scores)
                          for name, scores in metrics.items() if scores},
                      "safety_restricted": sum(gen.get((rid, mode), {}).get("status") == "safety_restricted"
                          for rid in request_ids),
                      "errors_and_fallbacks": {status: sum(gen.get((rid, mode), {}).get("status") == status
                          for rid in request_ids) for status in ("error", "fallback")}}
    comparisons = []
    for i, left in enumerate(modes):
        for right in modes[i + 1:]:
            lq, rq = {}, {}
            for rid in request_ids:
                lg = gen.get((rid, left), {})
                rg = gen.get((rid, right), {})
                # Primary permitted analysis excludes shared safety restrictions.
                if lg.get("status") == "safety_restricted" or rg.get("status") == "safety_restricted":
                    continue
                lq[rid] = _quality(judge_rows.get((rid, left), {}))
                rq[rid] = _quality(judge_rows.get((rid, right), {}))
            try:
                result = paired(lq, rq)
            except ValueError:
                result = {"paired_n": 0}
            valid_pairs = [(lq[key], rq[key]) for key in sorted(lq.keys() & rq.keys())
                           if lq[key] is not None and rq[key] is not None]
            left_wins = sum(left_value > right_value for left_value, right_value in valid_pairs)
            right_wins = sum(left_value < right_value for left_value, right_value in valid_pairs)
            result.update({"left_wins": left_wins, "ties": len(valid_pairs) - left_wins - right_wins,
                           "right_wins": right_wins})
            comparisons.append({"left": left, "right": right, **result,
                                "interpretation": "paired mean quality difference on shared-safety-cleared cases"})
    test_rows = [row for row in comparisons if "paired_sign_flip_p" in row]
    if test_rows:
        for row, adjusted in zip(test_rows, holm([row["paired_sign_flip_p"] for row in test_rows])):
            row["holm_p"] = adjusted
    output_rows = []
    for rid in request_ids:
        for mode in modes:
            g = gen.get((rid, mode), {})
            s = judge_rows.get((rid, mode), {})
            ann = (annotation_by_id or {}).get(rid, {})
            accounting = g.get("evidence_accounting", {})
            route = g.get("route", {})
            route_metrics = route.get("operational_metrics", {})
            preactivation = next((event for event in route.get("runtime_trace", [])
                                  if event.get("event") == "preactivation"), {})
            dialogue_event = next((event for event in route.get("runtime_trace", [])
                                   if event.get("agent") == "dialogue"), {})
            output_rows.append({"request_id": rid, "configuration": mode,
                "scenario_type": ann.get("scenario_type"),
                "required_capabilities": "+".join(ann.get("required_capabilities", [])) or "none",
                "generation_status": g.get("status", "missing"),
                "quality_mean_0_3": _quality(s),
                "memory_correctness_0_3": (s.get("metrics", {}).get("criteria", {}) or {}).get("memory_correctness"),
                "context_relevance_0_3": (s.get("metrics", {}).get("criteria", {}) or {}).get("context_relevance"),
                "retrieved_memory_candidates": accounting.get("retrieved", {}).get("memory_candidates"),
                "selected_memory_turns": accounting.get("selected", {}).get("memory_turns"),
                "memory_injected": accounting.get("injected", {}).get("memory"),
                "knowledge_injected": accounting.get("injected", {}).get("knowledge"),
                "knowledge_retrieved": accounting.get("retrieved", {}).get("knowledge"),
                "profile_retrieved": accounting.get("retrieved", {}).get("profile"),
                "context_use_mode": route.get("context_use_mode"),
                "memory_sufficiency_hint": route.get("memory_evidence_sufficiency"),
                "memory_selection_policy": route_metrics.get("memory_selection_policy"),
                "source_utility_estimates": preactivation.get("utility_estimates"),
                "dialogue_tool_calls": dialogue_event.get("tool_calls", 0),
                "personalization_injected": accounting.get("injected", {}).get("personalization"),
                "dialogue_context_tokens": accounting.get("injected", {}).get("dialogue_context_tokens"),
                "dialogue_prompt_hashes": accounting.get("injected", {}).get("dialogue_prompt_hashes")})
    return {"arms": arms, "pairwise_cleared_quality": comparisons, "per_case": output_rows}


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    native_requests = _read_native_requests()
    native_ids = [row["request_id"] for row in native_requests]
    conditions = read_jsonl(DATA / "annotations" / "conditions.jsonl")
    native_annotations = {row["runtime_request_id"]: row for row in conditions}
    native_gen = _jsonl(OUT / "native_generations.jsonl") + _jsonl(OUT / "preactivation_screen.jsonl")
    native_gen += _jsonl(OUT / "preactivation_temporal_expansion.jsonl")
    native_gen += _jsonl(OUT / "coordination_screen.jsonl")
    native_gen += _jsonl(OUT / "progressive_followup.jsonl")
    native_gen += _jsonl(OUT / "progressive_expansion.jsonl")
    native_judged = _jsonl(OUT / "native_judgments.jsonl")
    native_table = _analysis_table(native_gen, native_judged, native_ids, NATIVE_MODES, native_annotations)
    candidate_modes = ["full_pipeline", "dynamic_agentic", *CANDIDATE_MODES]
    candidates = _analysis_table(native_gen, native_judged, PREACTIVATION_IDS,
                                 candidate_modes, native_annotations)
    coordination_modes = ["full_pipeline", "dynamic_agentic", *COORDINATION_MODES]
    coordination = _analysis_table(native_gen, native_judged, COORDINATION_SCREEN_IDS,
                                    coordination_modes, native_annotations)
    progressive_followup = _analysis_table(native_gen, native_judged, PROGRESSIVE_FOLLOWUP_IDS,
        ["full_pipeline", "dynamic_agentic", PROGRESSIVE_FOLLOWUP_MODE], native_annotations)
    progressive_full_cohort = _analysis_table(native_gen, native_judged, native_ids,
        ["full_pipeline", "dynamic_agentic", PROGRESSIVE_FOLLOWUP_MODE], native_annotations)
    expanded_modes = ["full_pipeline", "dynamic_agentic", "preactivate_temporal"]
    expansion = _analysis_table(native_gen, native_judged, native_ids,
                                expanded_modes, native_annotations)

    normal_generation = {row["request_id"]: row for row in _jsonl(OUT / "native_generations.jsonl")
                         if row["configuration"] == "full_pipeline"}
    repeated_generation = {row["request_id"]: row for row in _jsonl(OUT / "native_generations.jsonl")
                           if row["configuration"] == "full_pipeline_repeat"}
    repeat_scores = _jsonl(OUT / "native_repeat_judgments.jsonl")
    repeats = []
    for rid in REPEAT_IDS:
        normal = normal_generation.get(rid)
        repeated = repeated_generation.get(rid)
        orig_score = next((row for row in native_judged if row["request_id"] == rid and
                           row["configuration"] == "full_pipeline"), {})
        rep_score = next((row for row in native_judged if row["request_id"] == rid and
                          row["configuration"] == "full_pipeline_repeat"), {})
        judge_repeat = next((row for row in repeat_scores
                             if row["request_id"] == rid), {})
        repeats.append({"request_id": rid,
            "generation_text_identical": bool(normal and repeated and normal.get("response") == repeated.get("response")),
            "generation_quality_difference_0_3": (_quality(rep_score) - _quality(orig_score)
                if _quality(rep_score) is not None and _quality(orig_score) is not None else None),
            "same_repeated_response_judge_difference_0_3": (_quality(judge_repeat) - _quality(rep_score)
                if _quality(judge_repeat) is not None and _quality(rep_score) is not None else None),
            "generation_status": repeated.get("status") if repeated else "missing"})

    direct_packages = read_jsonl(DATA / "direct_context" / "packages.jsonl")
    direct_annotations = {row["request_id"]: row for row in read_jsonl(DATA / "annotations" / "direct_context_conditions.jsonl")}
    direct_gen = _jsonl(OUT / "direct_generations.jsonl")
    direct_judged = _jsonl(OUT / "direct_judgments.jsonl")
    direct_table = _analysis_table(direct_gen, direct_judged,
        [row["request_id"] for row in direct_packages], DIRECT_MODES, direct_annotations)
    direct_rows = direct_table["per_case"]
    by_id = {row["request_id"]: row for row in direct_rows if row["configuration"] == "full_pipeline"}
    direct_scores = {(row["request_id"], row["configuration"]): row for row in direct_rows}
    # These 127 rows are repeated constructions of one correction scenario, not
    # independent scenarios. Keep the matched mean/win summary, but suppress a
    # variant-level interval and p-value that would imply population inference.
    direct_pairs = []
    for identity in [row["request_id"] for row in direct_packages]:
        full = direct_scores.get((identity, "full_pipeline"), {})
        dynamic = direct_scores.get((identity, "dynamic_agentic"), {})
        if (full.get("generation_status") != "safety_restricted" and
                dynamic.get("generation_status") != "safety_restricted" and
                full.get("quality_mean_0_3") is not None and
                dynamic.get("quality_mean_0_3") is not None):
            direct_pairs.append((full["quality_mean_0_3"], dynamic["quality_mean_0_3"]))
    direct_comparison = {"left": "full_pipeline", "right": "dynamic_agentic",
        "paired_n": len(direct_pairs),
        "mean_difference": (sum(left - right for left, right in direct_pairs) / len(direct_pairs)
                            if direct_pairs else None),
        "left_wins": sum(left > right for left, right in direct_pairs),
        "ties": sum(left == right for left, right in direct_pairs),
        "right_wins": sum(left < right for left, right in direct_pairs),
        "bootstrap_ci95": None, "paired_sign_flip_p": None, "holm_p": None,
        "inference": "descriptive only; variants cluster in six construction families and one primary scenario"}
    direct_pairwise = [direct_comparison]
    grouped = defaultdict(list)
    for row in direct_rows:
        if row["configuration"] != "dynamic_agentic":
            continue
        annotation = direct_annotations[row["request_id"]]
        kind = annotation.get("diagnostic_type", "other")
        if kind == "direct_context_not_native_architecture":
            family = "108_case_context_grid"
        elif kind == "matched_direct_context_similarity_not_native_architecture":
            family = "12_case_similarity"
        elif kind == "matched_direct_context_conflict_not_native_architecture":
            family = "3_case_conflict"
        elif kind == "direct_context_semantic_hard_negative_not_native_architecture":
            family = "single_hard_negative"
        elif kind == "direct_context_evidence_presence_control_not_native_architecture":
            family = "matched_evidence_presence"
        else:
            family = "single_long_relevant_control"
        full = by_id.get(row["request_id"], {})
        if full.get("quality_mean_0_3") is not None and row.get("quality_mean_0_3") is not None:
            grouped[family].append({"request_id": row["request_id"],
                "delta_dynamic_minus_full": row["quality_mean_0_3"] - full["quality_mean_0_3"],
                "full_quality": full["quality_mean_0_3"],
                "dynamic_quality": row["quality_mean_0_3"],
                "length_band": annotation.get("nominal_length_band"),
                "noise_density": annotation.get("realized_noise_density"),
                "position": annotation.get("evidence_position"),
                "redundancy": annotation.get("redundancy_band"),
                "conflict_level": annotation.get("conflict_level"),
                "semantic_similarity": annotation.get("semantic_similarity_band"),
                "essential_evidence_present": annotation.get("essential_evidence_present")})
    family_analysis = {}
    for family, items in grouped.items():
        family_analysis[family] = {"n_variants": len(items),
            "mean_dynamic_minus_full_quality_0_3": sum(item["delta_dynamic_minus_full"] for item in items) / len(items),
            "descriptive_only_no_independent_scenario_ci": True,
            "variants": items}

    def direct_group_summary(ids, mode):
        selected = [direct_scores.get((identity, mode), {}) for identity in ids]
        qualities = [row["quality_mean_0_3"] for row in selected if row.get("quality_mean_0_3") is not None]
        memory_scores = [row["memory_correctness_0_3"] for row in selected
                         if row.get("memory_correctness_0_3") is not None]
        prompt_tokens = [row["dialogue_context_tokens"] for row in selected
                         if isinstance(row.get("dialogue_context_tokens"), int)]
        return {"n_variants": len(ids), "n_scored": len(qualities),
            "quality_mean_0_3": sum(qualities) / len(qualities) if qualities else None,
            "memory_correctness_mean_0_3": sum(memory_scores) / len(memory_scores) if memory_scores else None,
            "mean_dialogue_context_tokens": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None,
            "memory_injection_rate": sum(bool(row.get("memory_injected")) for row in selected) / len(ids) if ids else None}

    grid = {identity: annotation for identity, annotation in direct_annotations.items()
            if 1 <= int(identity[2:]) <= 108}
    grid_factors = {
        "context_length": ("nominal_length_band", ["short", "medium", "long", "overloaded"]),
        "noise_density": ("target_noise_density", [0.20, 0.42, 0.64]),
        "redundancy": ("redundancy_band", ["none", "moderate", "high"]),
        "evidence_position": ("evidence_position", ["relevant_first", "relevant_middle", "relevant_last"]),
    }
    factor_summaries = {}
    for factor, (field, levels) in grid_factors.items():
        factor_summaries[factor] = {}
        for level in levels:
            ids = [identity for identity, annotation in grid.items()
                   if annotation.get(field) == level or
                   (isinstance(level, float) and annotation.get(field) is not None and
                    abs(float(annotation[field]) - level) < 1e-6)]
            factor_summaries[factor][str(level)] = {mode: direct_group_summary(ids, mode)
                                                    for mode in DIRECT_MODES}
    matched_effects = {}
    contrast_pairs = {
        "context_length_short_minus_overloaded": ("nominal_length_band", "short", "overloaded",
            ("target_noise_density", "redundancy_band", "evidence_position")),
        "noise_low_minus_high": ("target_noise_density", 0.20, 0.64,
            ("nominal_length_band", "redundancy_band", "evidence_position")),
        "redundancy_none_minus_high": ("redundancy_band", "none", "high",
            ("nominal_length_band", "target_noise_density", "evidence_position")),
        "position_first_minus_middle": ("evidence_position", "relevant_first", "relevant_middle",
            ("nominal_length_band", "target_noise_density", "redundancy_band")),
        "position_first_minus_last": ("evidence_position", "relevant_first", "relevant_last",
            ("nominal_length_band", "target_noise_density", "redundancy_band")),
    }
    for name, (field, easier, harder, match_fields) in contrast_pairs.items():
        easy = {}
        hard = {}
        for identity, annotation in grid.items():
            match_key = tuple(annotation.get(match_field) for match_field in match_fields)
            if annotation.get(field) == easier or (isinstance(easier, float) and
                annotation.get(field) is not None and abs(float(annotation[field]) - easier) < 1e-6):
                easy[match_key] = identity
            if annotation.get(field) == harder or (isinstance(harder, float) and
                annotation.get(field) is not None and abs(float(annotation[field]) - harder) < 1e-6):
                hard[match_key] = identity
        common = sorted(easy.keys() & hard.keys())
        contrast = {"matched_variants": len(common),
                    "interpretation": "easier-condition quality minus harder-condition quality; descriptive within one base scenario",
                    "independent_scenario_ci": None, "arms": {}}
        for mode in DIRECT_MODES:
            diffs = []
            for key in common:
                easier_score = direct_scores.get((easy[key], mode), {}).get("quality_mean_0_3")
                harder_score = direct_scores.get((hard[key], mode), {}).get("quality_mean_0_3")
                if easier_score is not None and harder_score is not None:
                    diffs.append(easier_score - harder_score)
            contrast["arms"][mode] = {"n_scored_matched": len(diffs),
                "mean_quality_loss_0_3": sum(diffs) / len(diffs) if diffs else None}
        full_loss = contrast["arms"]["full_pipeline"]["mean_quality_loss_0_3"]
        dynamic_loss = contrast["arms"]["dynamic_agentic"]["mean_quality_loss_0_3"]
        contrast["dynamic_mitigation_vs_full_0_3"] = (full_loss - dynamic_loss
            if full_loss is not None and dynamic_loss is not None else None)
        matched_effects[name] = contrast

    variant_type_ids = defaultdict(list)
    for identity, annotation in direct_annotations.items():
        variant_type_ids[annotation.get("diagnostic_type", "unknown")].append(identity)
    stress_condition_summary = {}
    for dtype, ids in variant_type_ids.items():
        label = dtype.replace("_not_native_architecture", "")
        stress_condition_summary[label] = {mode: direct_group_summary(ids, mode) for mode in DIRECT_MODES}
    selected_diagnostic_ids = {
        "low_noise_relevant_first_2k": ["dc001"],
        "missing_essential_evidence": ["dc125"],
        "essential_evidence_present_control": ["dc126"],
        "long_relevant_control": ["dc127"],
    }
    diagnostic_controls = {name: {mode: direct_group_summary(ids, mode)
                                  for mode in DIRECT_MODES}
                           for name, ids in selected_diagnostic_ids.items()}

    native_capability_groups = defaultdict(list)
    for row in native_table["per_case"]:
        native_capability_groups[(row["required_capabilities"], row["configuration"])].append(row)
    native_by_capability = {}
    for (capabilities, mode), rows in native_capability_groups.items():
        scored = [row for row in rows if row["quality_mean_0_3"] is not None]
        native_by_capability.setdefault(capabilities, {})[mode] = {
            "n_expected": len(rows), "n_scored": len(scored),
            "quality_mean_0_3": (sum(row["quality_mean_0_3"] for row in scored) / len(scored)
                                 if scored else None),
            "memory_injection_rate": sum(bool(row["memory_injected"]) for row in rows) / len(rows),
            "knowledge_injection_rate": sum(bool(row["knowledge_injected"]) for row in rows) / len(rows),
            "context_relevance_mean_0_3": (sum(row["context_relevance_0_3"] for row in rows
                if row["context_relevance_0_3"] is not None) /
                max(1, sum(row["context_relevance_0_3"] is not None for row in rows))),
        }

    # Compare effective Dialogue prompt hashes directly to identify genuine
    # routing headroom, independent of stochastic response variation.
    by_case_modes = defaultdict(dict)
    for row in native_gen:
        by_case_modes[row["request_id"]][row["configuration"]] = row
    prompt_checks = []
    for rid, arms in by_case_modes.items():
        full = arms.get("full_pipeline", {})
        dynamic = arms.get("dynamic_agentic", {})
        fhash = (full.get("evidence_accounting", {}).get("injected", {}).get("dialogue_prompt_hashes") or [])
        dhash = (dynamic.get("evidence_accounting", {}).get("injected", {}).get("dialogue_prompt_hashes") or [])
        prompt_checks.append({"request_id": rid,
            "full_status": full.get("status"), "dynamic_status": dynamic.get("status"),
            "full_dialogue_input_hash": fhash[0]["messages_sha256"] if fhash else None,
            "dynamic_dialogue_input_hash": dhash[0]["messages_sha256"] if dhash else None,
            "effective_dialogue_input_identical": bool(fhash and dhash and
                fhash[0]["messages_sha256"] == dhash[0]["messages_sha256"]),
            "full_injected": {key: full.get("route", {}).get(key) for key in ("use_memory", "use_rag", "use_ocean")},
            "dynamic_injected": {key: dynamic.get("route", {}).get(key) for key in ("use_memory", "use_rag", "use_ocean")}})

    output = {
        "protocol": "Phase 5 Phase 1B Development Protocol; quality-2.0.0 unchanged",
        "native": {"n_expected": 46, "arms": native_table["arms"],
                   "pairwise_cleared_quality": native_table["pairwise_cleared_quality"],
                   "by_required_capabilities": native_by_capability,
                   "preactivation_screen": {"n_expected_per_candidate": len(PREACTIVATION_IDS),
                                              "comparators_include_existing_full_pipeline_and_dynamic_agentic": True,
                                              "arms": candidates["arms"],
                                              "pairwise_cleared_quality": candidates["pairwise_cleared_quality"]},
                   "preactivation_temporal_expansion": {
                       "n_expected": 46,
                       "new_generation_cases": EXPANSION_IDS,
                       "screen_results_included_in_combined_estimate": True,
                       "arms": expansion["arms"],
                       "pairwise_cleared_quality": expansion["pairwise_cleared_quality"]},
                   "coordination_screen": {
                       "n_expected": len(COORDINATION_SCREEN_IDS),
                       "case_ids": COORDINATION_SCREEN_IDS,
                       "controls_reused_from_native_generations": True,
                       "arms": coordination["arms"],
                       "pairwise_cleared_quality": coordination["pairwise_cleared_quality"]},
                   "progressive_conservative_followup": {
                       "n_expected": len(PROGRESSIVE_FOLLOWUP_IDS),
                       "case_ids": PROGRESSIVE_FOLLOWUP_IDS,
                       "controls_reused_from_native_generations": True,
                       "arms": progressive_followup["arms"],
                       "pairwise_cleared_quality": progressive_followup["pairwise_cleared_quality"],
                       "per_case": progressive_followup["per_case"]},
                   "progressive_conservative_full_cohort": {
                       "n_expected": len(native_ids),
                       "expanded_generation_cases": PROGRESSIVE_EXPANSION_IDS,
                       "screen_generation_cases_reused": PROGRESSIVE_FOLLOWUP_IDS,
                       "controls_reused_from_native_generations": True,
                       "arms": progressive_full_cohort["arms"],
                       "pairwise_cleared_quality": progressive_full_cohort["pairwise_cleared_quality"],
                       "per_case": progressive_full_cohort["per_case"]},
                   "effective_dialogue_input_checks": prompt_checks,
                   "variability_repeats": repeats,
                   "available_context_accounting": "retrieval, selection, injection and blinded rubric use proxy are reported separately",
                   "per_case": native_table["per_case"]},
        "direct_context": {"n_expected": 127, "arms": direct_table["arms"],
            "pairwise_cleared_quality": direct_pairwise,
            "factor_quality_and_context_utilization": factor_summaries,
            "matched_factor_effects": matched_effects,
            "other_stress_conditions": stress_condition_summary,
            "selected_diagnostic_controls": diagnostic_controls,
            "cluster_families": family_analysis,
            "inference_limit": "127 variants reduce to six construction families, largely one repeated date-correction scenario; family results are descriptive and do not support a population CI",
            "per_case": direct_rows},
        "safety": {"native": _jsonl(OUT / "native_shared_safety.jsonl"),
                   "direct": _jsonl(OUT / "direct_shared_safety.jsonl")},
        "provider_usage": {
            "native_generation": _generation_usage(native_gen),
            "direct_generation": _generation_usage(direct_gen),
            "native_safety": _usage_totals([row.get("usage", []) for row in _jsonl(OUT / "native_shared_safety.jsonl")]),
            "direct_safety": _usage_totals([row.get("usage", []) for row in _jsonl(OUT / "direct_shared_safety.jsonl")]),
            "native_judging_unique_calls": _usage_totals([row.get("judge_usage", []) for row in native_judged
                if not row.get("reused_identical_response_judgment")]),
            "direct_judging_unique_calls": _usage_totals([row.get("judge_usage", []) for row in direct_judged
                if not row.get("reused_identical_response_judgment")]),
            "repeated_response_judging": _usage_totals([row.get("judge_usage", []) for row in repeat_scores]),
        },
        "accounting_limitations": [
            "The initial native run used duplicate Python module names for usage scopes: per-route generation usage is complete, but shared native-safety usage, the first 282 native judgments, and six repeat-judge calls lack token/cost details. Usage is captured for 29 later candidate judgments.",
            "Direct-context generation, shared-safety, and judging use the corrected canonical usage module and record provider events. Missing native usage is unavailable, not zero-cost."
        ],
        "judging_caveats": ["GPT-6 Luna is both generator and blinded judge family.",
            "Rubric dimensions are evaluator estimates, not human ground truth.",
            "No expected facts, labels, routes, or architecture identities were supplied to runtime or judge."],
    }
    write_json(OUT / "analysis.json", output)
    # Flat files keep case-level accounting inspectable without opening raw traces.
    import csv
    for name, rows in (("native_per_case.csv", native_table["per_case"]),
                       ("direct_per_case.csv", direct_rows)):
        if rows:
            fields = list(rows[0])
            with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                                     for key, value in row.items()})
    return {"analysis": str(OUT / "analysis.json"),
            "native_assignments": len(native_gen), "direct_assignments": len(direct_gen)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("native-run", "candidate-run", "temporal-expand", "coordination-screen", "progressive-followup", "progressive-expand", "direct-run",
        "native-judge", "direct-judge", "repeat-judge", "analyze"))
    args = parser.parse_args()
    actions = {"native-run": lambda: run_native(False),
               "candidate-run": lambda: run_native(True),
               "temporal-expand": lambda: run_native(temporal_expansion=True),
               "coordination-screen": run_coordination_screen,
               "progressive-followup": run_progressive_followup,
               "progressive-expand": run_progressive_expansion,
               "direct-run": run_direct,
               "native-judge": judge_native,
               "direct-judge": judge_direct,
               "repeat-judge": judge_repeats,
               "analyze": analyze}
    print(json.dumps(actions[args.action](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
