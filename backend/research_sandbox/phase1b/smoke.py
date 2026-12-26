"""Small, non-scoring integration smoke for the populated Phase 1B sandbox."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def _event(result, name):
    return next((row for row in result.get("trace", {}).get("decisions", [])
                 if row.get("agent") == name or row.get("event") == name), {})


def run(request_id="r021") -> dict:
    import os
    from dotenv import load_dotenv
    from .runtime_adapter import BASE as SANDBOX, DB, create_adapter, load_runtime_request
    from soulmate_runtime.harnesses.ocean import OCEANHarness
    from agent.context_evidence_v3 import graph_candidates, select_hybrid_memory
    from agent.listwise_memory_v3b import lexical_order
    from agent.style_profile_v3 import get_style_profile, set_style_profile
    from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4
    load_dotenv(SANDBOX.parents[1] / ".env", override=False)
    from backend.research_sandbox.phase1b.runtime_adapter import BACKEND
    load_dotenv(BACKEND / ".env", override=False)

    adapter, system, close = create_adapter()
    memory = system.memory
    request = load_runtime_request(request_id)
    user_id = request["user_id"]
    profile = get_style_profile(memory, user_id)
    if not profile:
        close()
        raise AssertionError("consented Phase 1B profile was not available through canonical GraphMemory")

    with memory.driver.session() as session:
        before = session.run("MATCH (u:ResearchSandboxUser {id:$uid,sandbox_id:$sid})-[:HAS_TURN]->(t:Turn) "
                             "RETURN count(t) AS n", uid=user_id, sid="soulmate-phase1b-v1").single()["n"]
        dates = session.run("MATCH (u:ResearchSandboxUser {id:$uid,sandbox_id:$sid})-[:HAS_TURN]->(t:Turn) "
                            "WHERE t.record_id IN ['fixture-class_sunday_old','fixture-class_tuesday_correction'] "
                            "RETURN t.record_id AS id,t.timestamp AS time ORDER BY t.timestamp", uid=user_id,
                            sid="soulmate-phase1b-v1").data()
    rows = graph_candidates(memory, user_id, 2000)
    query = "Which day is my current printmaking class on?"
    bm25 = lexical_order(query, [f"{row.get('input','')} {row.get('response','')}" for row in rows], rows)
    hybrid = select_hybrid_memory(query, rows, [], limit=8, token_budget=1200)
    selector = LexicalShortlistListwiseV4(adapter.runtime.gateway, shortlist_size=80)
    memory_checks = {
        "owner_scoped_candidate_count": len(rows),
        "bm25_has_current_correction": bool(bm25 and "tuesday" in (rows[bm25[0]].get("input", "") + rows[bm25[0]].get("response", "")).casefold()),
        "hybrid_selected_current_day": any("tuesday" in (row.get("input", "") + row.get("response", "")).casefold() for row in hybrid),
        "chronological_old_then_correction": len(dates) == 2 and dates[0]["time"] < dates[1]["time"],
        "top80_shortlist_eligible": selector.shortlist_size == 80 and selector.should_rank(rows),
    }

    explicit = OCEANHarness(allow_ocean_fallback=True).select(
        "Could you help me plan a practical next step?", profile)
    traits_only = {"source": profile["source"], "consent": profile["consent"],
                   "traits": profile.get("traits", {}), "preferences": {}}
    ocean = OCEANHarness(allow_ocean_fallback=True).select(
        "Could you help me plan a practical next step?", traits_only)
    revoked = OCEANHarness(allow_ocean_fallback=True).select(
        "Could you help me plan a practical next step?", {**traits_only, "consent": False})
    consent_checks = {
        "explicit_preferences_stored": explicit.used and explicit.source == "explicit_preference",
        "self_reported_ocean_path_eligible": ocean.used and ocean.source == "user_supplied_ocean_fallback",
        "ocean_rejected_without_consent": not revoked.used,
    }
    try:
        traits, preferences = profile.get("traits", {}), profile.get("preferences", {})
        set_style_profile(memory, user_id, {}, False, {})
        consent_checks["graph_revocation_removes_profile"] = not bool(get_style_profile(memory, user_id))
    finally:
        set_style_profile(memory, user_id, traits, True, preferences)
    consent_checks["graph_reconsent_restores_profile"] = bool(get_style_profile(memory, user_id))

    # Same request, data stores, owner, model policy, tools and context budget;
    # only the already-existing runtime mode changes. No annotations are loaded.
    trace_input = {"user_id": request["user_id"], "message": request["message"],
                   "question_date": request["question_date"]}
    full = adapter.generate(trace_input, {"mode": "full_pipeline", "context_budget_tokens": 8192})
    dynamic = adapter.generate(trace_input, {"mode": "dynamic_agentic", "context_budget_tokens": 8192})

    def summarize(result):
        route = result.get("trace", {}).get("route", {})
        metrics = route.get("operational_metrics", {})
        knowledge = _event(result, "knowledge")
        mem_event = _event(result, "memory")
        dialogue = _event(result, "dialogue")
        return {
            "response_present": bool(str(result.get("response", "")).strip()),
            "runtime_version": result.get("trace", {}).get("runtime_version"),
            "model_policy": route.get("model_policy"),
            "safety_restricted": bool(result.get("trace", {}).get("safety", {}).get("restricted")),
            "available": {"knowledge": knowledge.get("candidate_count", 0) > 0,
                          "memory": mem_event.get("candidate_count", 0) > 0,
                          "consented_profile": bool(profile)},
            "retrieved": {"knowledge_candidates": knowledge.get("candidate_count", 0),
                          "knowledge_examples": knowledge.get("selected_count", 0),
                          "knowledge_top_relevance": metrics.get("rag_top_relevance"),
                          "memory_candidates": metrics.get("candidate_turns", 0),
                          "semantic_memory_candidates": metrics.get("semantic_candidates", 0)},
            "selected": {"memory_records": metrics.get("selected_turns", 0),
                         "memory_ranking": metrics.get("memory_ranking"),
                         "use_memory": route.get("use_memory"), "use_knowledge": route.get("use_rag"),
                         "use_personalization": route.get("use_ocean"),
                         "style_source": metrics.get("style_source")},
            "injected": {"memory_tokens": route.get("trace_context", {}).get("injected_memory_tokens",
                                                                             metrics.get("selected_memory_tokens", 0)),
                         "knowledge_characters": metrics.get("selected_rag_characters", 0),
                         "dialogue_context_tokens": dialogue.get("logical_context_tokens"),
                         "tool_calls": dialogue.get("tool_calls", 0), "tools": dialogue.get("tools", [])},
            "provider_calls": result.get("trace", {}).get("provider_calls", 0),
            "provider_errors": sum(str(call.get("kind", "")).endswith("_error")
                                    for call in result.get("calls", [])),
            "persistence_disabled": True,
        }

    full_summary, dynamic_summary = summarize(full), summarize(dynamic)
    with memory.driver.session() as session:
        after = session.run("MATCH (u:ResearchSandboxUser {id:$uid,sandbox_id:$sid})-[:HAS_TURN]->(t:Turn) "
                            "RETURN count(t) AS n", uid=user_id, sid="soulmate-phase1b-v1").single()["n"]
    summary = {"sandbox_id": "soulmate-phase1b-v1", "request_id": request_id,
               "annotations_passed_to_runtime": False,
               "same_underlying_owner_and_request": True,
               "model": "gpt-6-luna", "reasoning_effort": "medium",
               "runtime_modes": {"full_pipeline": full_summary, "dynamic_agentic": dynamic_summary},
               "memory_checks": memory_checks, "consent_checks": consent_checks,
               "owner_turn_count_before": before, "owner_turn_count_after": after,
               "writes_or_persistence": before != after,
               "success": (all(memory_checks.values()) and all(consent_checks.values())
                           and full_summary["response_present"] and dynamic_summary["response_present"]
                           and full_summary["provider_errors"] == 0 and dynamic_summary["provider_errors"] == 0
                           and before == after)}
    close()
    out = BASE / "data" / "smoke_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["success"]:
        raise SystemExit(1)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", default="r021")
    args = parser.parse_args()
    run(args.request)


if __name__ == "__main__":
    main()
