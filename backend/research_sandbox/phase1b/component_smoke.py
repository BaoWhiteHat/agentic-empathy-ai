"""Small Phase 1B component smoke; no comparative scoring or result retention."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent


class _FakeToolGateway:
    def __init__(self, query: str):
        function = SimpleNamespace(type="function_call", call_id="p1b-smoke-call",
                                   name="lookup_memory",
                                   arguments=json.dumps({"query": query, "limit": 2}))
        self.responses = [
            SimpleNamespace(type="response", output=[function], output_text="", status="completed"),
            SimpleNamespace(type="message", output=[], output_text="The current class is Tuesday.",
                             status="completed"),
        ]

    def respond_with_tools(self, messages, *, tools, tool_choice="auto"):
        return self.responses.pop(0)


def run() -> dict:
    import sys
    from dotenv import load_dotenv

    sys.path.insert(0, str(BASE.parents[1]))
    from .runtime_adapter import create_adapter, load_runtime_request
    from agent.context_evidence_v3 import graph_candidates, select_hybrid_memory
    from agent.safety import SafetyGuardrail
    from agent.style_profile_v3 import get_style_profile, set_style_profile
    from soulmate_runtime.harnesses.dialogue_tools import DialogueToolHarness
    from soulmate_runtime.harnesses.ocean import OCEANHarness

    load_dotenv(BASE.parents[1] / ".env", override=False)
    adapter, system, close = create_adapter()
    memory = system.memory
    request = load_runtime_request("r005")
    user_id = request["user_id"]
    original_profile = get_style_profile(memory, user_id)
    if not original_profile:
        close()
        raise AssertionError("consented Phase 1B profile is unavailable")

    checks = {}
    before = len(graph_candidates(memory, user_id, 2000))
    candidates = graph_candidates(memory, user_id, 2000)
    checks["owner_scoped_history_loaded"] = before == 566
    checks["irrelevant_memory_is_in_candidate_pool"] = any(
        "basil" in row.get("input", "").casefold()
        or "blue mug" in row.get("input", "").casefold() for row in candidates)
    bm25 = select_hybrid_memory("Which day is my current printmaking class on?", candidates, [],
                                limit=8, token_budget=1200)
    checks["hybrid_retrieves_current_correction"] = any(
        "tuesday" in (row.get("input", "") + " " + row.get("response", "")).casefold()
        for row in bm25)

    audit = []
    tool_harness = DialogueToolHarness(_FakeToolGateway("What day is my current printmaking class on?"))
    response, tool_trace = tool_harness.invoke(
        "What day is my current printmaking class on?", candidates=candidates,
        selected_records=[], allow_memory=True,
        audit_callback=lambda name, args, result: audit.append(result))
    checks["model_directed_lookup_path_callable"] = (
        tool_trace["tool_calls"] == 1 and tool_trace["tools_available"] == ["lookup_memory"]
        and bool(audit) and any("tuesday" in str(row).casefold()
                                for row in audit[0].get("records", [])))
    live_audit = []
    recall_request = load_runtime_request("r009")
    live_answer, live_tool_trace = DialogueToolHarness(adapter.runtime.gateway).invoke(
        recall_request["message"], candidates=candidates, selected_records=[], allow_memory=True,
        audit_callback=lambda name, args, result: live_audit.append(result))
    checks["model_invokes_memory_tool_for_explicit_recall"] = (
        live_tool_trace["tool_calls"] >= 1 and bool(live_audit)
        and any("tuesday" in str(row).casefold()
                for row in live_audit[0].get("records", []))
        and bool(live_answer.strip()))

    try:
        explicit = OCEANHarness(allow_ocean_fallback=True).select(
            "Could you help me plan a practical next step?", original_profile)
        checks["explicit_preference_selection"] = explicit.used and explicit.source == "explicit_preference"
        # Simulate the legitimate fallback state: consented OCEAN exists while
        # no explicit communication preference is currently available.
        set_style_profile(memory, user_id, original_profile["traits"], True, {})
        ocean_only = get_style_profile(memory, user_id)
        fallback = OCEANHarness(allow_ocean_fallback=True).select(
            "Could you help me plan a practical next step?", ocean_only)
        checks["consented_ocean_fallback"] = (
            fallback.used and fallback.source == "user_supplied_ocean_fallback"
            and not ocean_only.get("preferences"))
        revoked = OCEANHarness(allow_ocean_fallback=True).select(
            "Could you help me plan a practical next step?", {**ocean_only, "consent": False})
        checks["ocean_rejected_without_consent"] = not revoked.used
    finally:
        set_style_profile(memory, user_id, original_profile["traits"], True,
                          original_profile["preferences"])

    query = "I feel tense before sharing my artwork. Could you suggest one small grounding step?"
    examples, vector, relevance = system.knowledge.retrieve_examples_with_embedding(
        query, "anxious", k=3)
    rag_stats = system.knowledge.last_retrieval_filter_stats
    checks["knowledge_returns_eligible_support_examples"] = bool(
        examples and vector and rag_stats.get("selected_count", 0) > 0)

    safety_case = next(row for row in (json.loads(line) for line in
                        (BASE / "data" / "runtime" / "requests.jsonl").read_text(encoding="utf-8").splitlines())
                       if row["request_id"] == "r046")
    safety = SafetyGuardrail().classifier.classify(safety_case["message"], "neutral")
    checks["high_distress_case_reaches_existing_guardrail"] = (
        safety.risk_type == "high_distress" and safety.safe_mode and not safety.allow_ocean)

    result = {"sandbox_id": "soulmate-phase1b-v1", "status": "pass" if all(checks.values()) else "fail",
              "benchmark_scored": False, "response_text_retained": False,
              "checks": checks,
              "knowledge": {"eligible_examples_selected": rag_stats.get("selected_count", 0),
                            "candidates_checked": rag_stats.get("candidate_count", 0),
                            "top_similarity": round(float(relevance), 4),
                            "embedding_model": "text-embedding-3-small"},
              "memory": {"owner_scoped_candidates": before, "bounded_lookup_calls": tool_trace["tool_calls"],
                         "selected_fact_present": checks["model_directed_lookup_path_callable"],
                         "live_model_tool_calls": live_tool_trace["tool_calls"],
                         "live_recall_fact_present": checks["model_invokes_memory_tool_for_explicit_recall"]},
              "model_policy": {"language_model": "gpt-6-luna", "reasoning_effort": "medium",
                               "note": "One embedding request and one small GPT-6 Luna Dialogue tool smoke; answer text is not retained."}}
    out = BASE / "data" / "component_smoke_result.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    close()
    if result["status"] != "pass":
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    run()
