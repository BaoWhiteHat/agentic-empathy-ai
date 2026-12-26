"""Canonical SoulMate runtime: LangGraph orchestration over existing components."""
import asyncio
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace

from openai import OpenAI

from agent.adaptive_memory_v3 import AdaptiveMemorySelectorV3

from .config import GRAPH_POLICY, LEGACY_POLICY, LEGACY_VERSION, VERSION
from .gateway import LunaDialogue, LunaGateway, USAGE
from .harnesses.memory import LexicalShortlistListwiseV4
from .harnesses.perception import ConfidenceAwarePerceptionHarness
from .harnesses.safety import SelectiveSafetyHarness
from .harnesses.dialogue import EvidenceAwareDialogueHarness
from .harnesses.dialogue_tools import DialogueToolHarness
from .safety import LunaSafety
from .graph import GraphControls, build_soulmate_graph


PRICE_SNAPSHOT = {
    "currency": "USD", "effective_date": "2026-12-16",
    "source": "https://developers.openai.com/api/docs/pricing",
    "gpt_6_luna_input_per_million": 0.10,
    "gpt_6_luna_cached_input_per_million": 0.01,
    "gpt_6_luna_cache_write_per_million": 0.125,
    "gpt_6_luna_output_per_million": 0.50,
    "text_embedding_3_small_input_per_million": 0.02,
}


def make_gateway(policy=LEGACY_POLICY):
    """Create the official OpenAI Responses gateway under an explicit policy."""
    return LunaGateway(OpenAI(api_key=os.environ.get("OPENAI_API_KEY"),
                              base_url="https://api.openai.com/v1", timeout=120, max_retries=2),
                       policy=policy)


@contextmanager
def usage_scope():
    events = []
    token = USAGE.set(events)
    try:
        yield events
    finally:
        USAGE.reset(token)


def _estimated_cost(events):
    rates = PRICE_SNAPSHOT
    total = 0.0
    for event in events:
        if event.get("kind") == "embedding":
            total += int(event.get("input_tokens", 0) or 0) * rates["text_embedding_3_small_input_per_million"]
            continue
        if event.get("kind") != "language":
            continue
        inputs = int(event.get("input_tokens", 0) or 0)
        cached = int(event.get("cached_input_tokens", 0) or 0)
        writes = int(event.get("cache_write_tokens", 0) or 0)
        output = int(event.get("output_tokens", 0) or 0)
        total += max(0, inputs - cached - writes) * rates["gpt_6_luna_input_per_million"]
        total += cached * rates["gpt_6_luna_cached_input_per_million"]
        total += writes * rates["gpt_6_luna_cache_write_per_million"]
        total += output * rates["gpt_6_luna_output_per_million"]
    return total / 1_000_000


class Runtime:
    """One request graph; legacy orchestration is available only by explicit injection."""

    def __init__(self, system, gateway=None, engine_factory=None, *, checkpointer=None,
                 safety_harness=None, dialogue_harness=None, skill_harness=None,
                 dialogue_tool_harness=None):
        self.system = system
        self.gateway = gateway or getattr(system, "gateway", None) or make_gateway(policy=GRAPH_POLICY)
        if engine_factory is None:
            # A caller-supplied gateway is still bound to the canonical Luna
            # model and medium reasoning for this new runtime version.
            self.gateway.policy = GRAPH_POLICY
            knowledge = getattr(system, "knowledge", None)
            if knowledge is not None and hasattr(knowledge, "embedding_model"):
                knowledge.embedding_model = SimpleNamespace(embed_query=lambda text: self.gateway.embeddings.create(
                    model=GRAPH_POLICY.embedding_model, input=text).data[0].embedding)
        self.safety = safety_harness or LunaSafety(self.gateway)
        self.selector = AdaptiveMemorySelectorV3(self.gateway)
        self.dialogue = LunaDialogue(self.gateway)
        self._legacy_engine = None
        if engine_factory is not None:
            # A versioned reproduction seam for luna-runtime-1 only.
            self.system_proxy = SimpleNamespace(knowledge=system.knowledge, memory=system.memory,
                dialogue=self.dialogue, safety=system.safety)
            self._legacy_engine = engine_factory(self.system_proxy,
                safety=self.safety, memory_selector=self.selector)
            self.engine = self._legacy_engine
            self.graph = None
        else:
            # Phase 4 reduced cold ranking work with a deterministic lexical
            # shortlist; the explicitly versioned legacy path above retains
            # AdaptiveMemorySelectorV3 for historical reproduction.
            self.selector = LexicalShortlistListwiseV4(self.gateway, shortlist_size=80)
            base_perception = getattr(system, "perception", None)
            perception = (ConfidenceAwarePerceptionHarness(base_perception, self.gateway)
                          if base_perception is not None else None)
            selected_dialogue_harness = (dialogue_harness if dialogue_harness is not None
                                         else EvidenceAwareDialogueHarness())
            # Skills remain opt-in: the repeated controlled probe did not show
            # a stable enough quality gain to justify a new default prompt cost.
            selected_skill_harness = skill_harness
            selected_tool_harness = (dialogue_tool_harness if dialogue_tool_harness is not None
                                     else DialogueToolHarness(self.gateway))
            self.engine = GraphControls(self.selector, perception=perception,
                                        dialogue_harness=selected_dialogue_harness,
                                        skill_harness=selected_skill_harness,
                                        dialogue_tool_harness=selected_tool_harness)
            self.graph = build_soulmate_graph(system=system, gateway=self.gateway,
                safety=self.safety, dialogue=self.dialogue, controls=self.engine,
                checkpointer=checkpointer)

    async def process_brain_agentic(self, user_input, user_id, emotion="", **kwargs):
        started = time.perf_counter()
        if self._legacy_engine is not None:
            decision = kwargs.get("precomputed_safety")
            if decision is None:
                decision = await asyncio.to_thread(self.safety.classify, user_input,
                                                   kwargs.get("recent_history", ""))
            if decision.restricted:
                from dataclasses import asdict
                from core.engine_safety_v4 import restricted_response
                return restricted_response(decision, self.system, user_input, emotion), {
                    "use_memory": False, "use_ocean": False, "use_rag": False,
                    "rag_retrieval_active": False, "rag_examples_injected": False,
                    "version": LEGACY_VERSION}, asdict(decision)
            kwargs["precomputed_safety"] = decision
            response, route, state = await self._legacy_engine.process_brain_agentic(
                user_input, user_id, emotion, **kwargs)
            route["runtime_version"] = LEGACY_VERSION
            route["runtime_elapsed_s"] = time.perf_counter() - started
            return response, route, state

        parent_events = USAGE.get()
        with usage_scope() as events:
            result = await self.graph.ainvoke({
                "request_id": kwargs.get("request_id"), "user_id": user_id,
                "message": user_input, "emotion": emotion or "",
                "recent_history": kwargs.get("recent_history", ""),
                "contextual_history": kwargs.get("contextual_history", []),
                "profile_override": kwargs.get("profile_override", {}),
                "mode": kwargs.get("mode", "runtime_default"),
                "configuration": kwargs.get("configuration", {}),
                "question_date": kwargs.get("question_date"),
                "persist_turn": kwargs.get("persist_turn", True),
                "save_ai_response": kwargs.get("save_ai_response", True),
                "capture_evaluation_context": kwargs.get("capture_evaluation_context", False),
                "context_budget_tokens": kwargs.get("context_budget_tokens", 8192),
                "precomputed_safety": kwargs.get("precomputed_safety"),
            })
        if parent_events is not None:
            parent_events.extend(events)
        route = dict(result.get("route", {}))
        evaluation_context = route.pop("evaluation_context", None)
        route.update({
            "runtime_version": VERSION,
            "runtime_elapsed_s": round(time.perf_counter() - started, 4),
            "emotion": result.get("emotion", "neutral"),
            "perception": result.get("perception", {}),
            "safety_restricted": bool((result.get("safety") or {}).get("restricted")),
            "runtime_trace": ([result["safety_event"]] if result.get("safety_event") else []) + result.get("trace_events", []),
            "activated_agents": list(dict.fromkeys(
                (["safety"] if result.get("safety_event") else []) + result.get("activated_agents", [])
            )),
            "errors_and_fallbacks": ([result["safety_error"]] if result.get("safety_error") else []) + result.get("errors", []),
            "provider_usage": events,
            "provider_calls": len(events),
            "estimated_cost_usd": _estimated_cost(events),
            "price_snapshot": PRICE_SNAPSHOT,
            "model_policy": {"model": GRAPH_POLICY.language_model,
                             "embedding_model": GRAPH_POLICY.embedding_model,
                             "reasoning_effort": GRAPH_POLICY.reasoning_effort},
        })
        safety_state = dict(result.get("safety", {}))
        if evaluation_context is not None:
            safety_state["evaluation_context"] = evaluation_context
        return result.get("response", ""), route, safety_state

    async def astream(self, user_input, user_id, **kwargs):
        if self.graph is None:
            raise RuntimeError("Streaming is supported by the canonical LangGraph runtime only")
        input_state = {
            "user_id": user_id, "message": user_input,
            "emotion": kwargs.get("emotion", ""),
            "recent_history": kwargs.get("recent_history", ""),
            "contextual_history": kwargs.get("contextual_history", []),
            "profile_override": kwargs.get("profile_override", {}),
            "configuration": kwargs.get("configuration", {}),
            "precomputed_safety": kwargs.get("precomputed_safety"),
            "persist_turn": kwargs.get("persist_turn", True),
            "save_ai_response": kwargs.get("save_ai_response", True),
        }
        async for update in self.graph.astream(input_state):
            yield update


def create_runtime(system, *, gateway=None, checkpointer=None, skill_harness=None,
                   dialogue_tool_harness=None):
    """Build the canonical graph runtime using GPT-6 Luna / medium reasoning."""
    return Runtime(system, gateway or getattr(system, "gateway", None), checkpointer=checkpointer,
                   skill_harness=skill_harness, dialogue_tool_harness=dialogue_tool_harness)


def create_legacy_runtime(system, *, gateway=None):
    """Explicitly reproduce the legacy low-reasoning AdaptiveV3 orchestrator."""
    from core.engine_adaptive_v3 import SoulMateAdaptiveV3
    legacy_gateway = gateway or make_gateway(policy=LEGACY_POLICY)
    legacy_gateway.policy = LEGACY_POLICY
    return Runtime(system, legacy_gateway, engine_factory=SoulMateAdaptiveV3)
