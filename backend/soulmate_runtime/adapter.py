"""Benchmark Engine 2.0.0 adapter for the canonical graph runtime."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from .config import GRAPH_POLICY
from .runtime import Runtime


class SoulMateGraphAdapter:
    """Implements ``generate(input, configuration) -> {response, calls, trace}``."""

    def __init__(self, runtime: Runtime):
        if runtime.graph is None:
            raise ValueError("The benchmark adapter requires the canonical LangGraph runtime")
        self.runtime = runtime

    @staticmethod
    def _runtime_history(history: Any) -> str:
        if not isinstance(history, list):
            return ""
        turns = []
        for session in history:
            if not isinstance(session, dict):
                continue
            session_id = str(session.get("session_id", ""))
            # Phase 1 can append retrieved corpus candidates as a pseudo-session.
            # Those are untrusted evidence for routing/dialogue, not conversation
            # history for the safety screen.
            if "research-knowledge-context" in session_id:
                continue
            for turn in session.get("turns", []):
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role", turn.get("speaker"))
                content = str(turn.get("content", turn.get("text", "")))
                if role not in {"user", "assistant"} or not content.strip():
                    continue
                if content.lstrip().startswith("[Research context candidate;"):
                    continue
                turns.append({"role": role, "content": content[:400]})
        # A short chronological window limits safety input to recent dialogue
        # and keeps long-context experiments from smuggling the whole state in.
        return json.dumps(turns[-4:], ensure_ascii=False)

    def generate(self, input: dict[str, Any], configuration: dict[str, Any]) -> dict[str, Any]:
        config = dict(configuration or {})
        if config.get("model") not in (None, GRAPH_POLICY.language_model):
            raise ValueError("Runtime model substitution is disabled by project policy")
        if config.get("reasoning_effort") not in (None, GRAPH_POLICY.reasoning_effort):
            raise ValueError("Runtime reasoning policy override is disabled")
        history = input.get("history") or []
        mode = str(config.get("mode", config.get("configuration", "dynamic_agentic")))
        runtime_state = {
            "message": str(input.get("message") or ""),
            "user_id": str(input.get("user_id") or "research-anonymous"),
            "emotion": str(input.get("emotion") or ""),
            "recent_history": self._runtime_history(history),
            "contextual_history": history,
            "profile_override": input.get("profile") or {},
            "configuration": {**config, "mode": mode},
            "question_date": input.get("question_date"),
            "persist_turn": False,
            "save_ai_response": False,
            "capture_evaluation_context": True,
            "context_budget_tokens": config.get("context_budget_tokens", 8192),
        }
        started = time.perf_counter()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            response, route, safety = asyncio.run(self.runtime.process_brain_agentic(
                runtime_state.pop("message"), runtime_state.pop("user_id"),
                runtime_state.pop("emotion"), **runtime_state))
        else:
            raise RuntimeError("generate() is synchronous; call it outside an active event loop")
        return {
            "response": response,
            "calls": route.get("provider_usage", []),
            "trace": {
                "runtime_version": route.get("runtime_version"),
                "activated_agents": route.get("activated_agents", []),
                "decisions": route.get("runtime_trace", []),
                "route": {k: v for k, v in route.items()
                          if k not in {"provider_usage", "runtime_trace", "price_snapshot"}},
                "safety": safety,
                "provider_calls": route.get("provider_calls", 0),
                "estimated_cost_usd": route.get("estimated_cost_usd"),
                "price_snapshot": route.get("price_snapshot"),
                "latency_ms": round((time.perf_counter()-started)*1000, 2),
            },
        }

    async def astream(self, input: dict[str, Any], configuration: dict[str, Any]):
        config = dict(configuration or {})
        if config.get("model") not in (None, GRAPH_POLICY.language_model):
            raise ValueError("Runtime model substitution is disabled by project policy")
        async for update in self.runtime.astream(
            str(input.get("message") or ""), str(input.get("user_id") or "research-anonymous"),
            emotion=str(input.get("emotion") or ""), recent_history=self._runtime_history(input.get("history") or []),
            contextual_history=input.get("history") or [], configuration=config,
            persist_turn=False, save_ai_response=False):
            yield {"graph_update": update}
