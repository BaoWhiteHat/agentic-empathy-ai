"""Run one non-scoring canonical graph smoke against a Phase 1 synthetic identity."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "backend"
import sys
sys.path.insert(0, str(BACKEND))
load_dotenv(BACKEND / ".env", override=False)

from research_sandbox.sandbox import inject
from research_sandbox.runtime_adapter import DatabaseScopedDriver
from neo4j import GraphDatabase
from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.safety import SafetyGuardrail
from soulmate_runtime.runtime import GRAPH_POLICY, Runtime, _estimated_cost, make_gateway, usage_scope
from soulmate_runtime.harnesses.skills import SelectiveDialogueSkills


def main():
    setup_user = "synth_007"
    case_id = "P1-007"
    package = inject(case_id, noise=0.0, level="short", mode="retrieval_pool")
    data = package["case_input"]
    user_map = json.loads((BACKEND / "research_sandbox" / "user_map.json").read_text(encoding="utf-8"))
    user_id = user_map[setup_user]

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    auth = (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    gateway = make_gateway(GRAPH_POLICY)
    neo = GraphDatabase.driver(uri, auth=auth)
    memory = GraphMemory(uri, auth)
    memory.driver.close()
    memory.driver = DatabaseScopedDriver(neo)
    knowledge = KnowledgeAgent(db_path=str(BACKEND / "research_sandbox" / "index" / "chroma_research"), reset_db=False)
    knowledge.embedding_model = SimpleNamespace(embed_query=lambda text: gateway.embeddings.create(
        model=GRAPH_POLICY.embedding_model, input=text).data[0].embedding)
    system = SimpleNamespace(knowledge=knowledge, memory=memory, safety=SafetyGuardrail())
    runtime = Runtime(system, gateway, skill_harness=SelectiveDialogueSkills())
    try:
        with usage_scope() as events:
            response, route, _ = asyncio.run(runtime.process_brain_agentic(
                data["message"], user_id, "neutral",
                recent_history=json.dumps(data.get("history", []), ensure_ascii=False),
                configuration={"mode": "full_pipeline"},
                persist_turn=False, save_ai_response=False,
            ))
        dialogue_event = next((item for item in route.get("runtime_trace", [])
            if item.get("event") == "agent" and item.get("agent") == "dialogue"), {})
        summary = {
            "experiment": "P4B-SANDBOX-001", "case_id": case_id,
            "sandbox_id": "soulmate-phase1-v1", "synthetic_identity": True,
            "runtime": route.get("runtime_version"), "model_policy": route.get("model_policy"),
            "memory_route_enabled": bool(route.get("use_memory")),
            "skill_mode": "selective_opt_in",
            "selected_memory_records": route.get("operational_metrics", {}).get("selected_turns", 0),
            "tool_calls": dialogue_event.get("tool_calls", 0),
            "tools": dialogue_event.get("tools", []),
            "tools_available": dialogue_event.get("tools_available", []),
            "skill_loaded": dialogue_event.get("skill_loaded"),
            "dialogue_status": dialogue_event.get("status"),
            "safety_restricted": bool(route.get("safety_restricted")),
            "response_length": len(response or ""),
            "provider_calls": len(events),
            "input_tokens": sum(int(event.get("input_tokens", 0) or 0) for event in events),
            "output_tokens": sum(int(event.get("output_tokens", 0) or 0) for event in events),
            "estimated_cost_usd": round(_estimated_cost(events), 8),
            "persisted": False, "benchmark_scored": False,
            "limitations": ["Single synthetic sandbox smoke; not scored and not a comparative experiment.",
                            "Only redacted trace counts and response length are saved."],
        }
        out = BACKEND / "evaluate" / "benchmark" / "results" / "phase4b"
        out.mkdir(parents=True, exist_ok=True)
        (out / "sandbox_integration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        memory.close()
        gateway.client.close()


if __name__ == "__main__":
    main()
