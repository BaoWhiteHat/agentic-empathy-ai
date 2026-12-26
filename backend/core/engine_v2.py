"""Isolated SoulMate v2 orchestration adapter.

It reuses the production component instances but does not modify or replace the
v1 AgenticEmpathySystem. Instantiate explicitly for development/authorized v2
evaluation only.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
from typing import Any

from agent.router_v2 import ContextUtilityRouterV2


class ContextUtilityOrchestratorV2:
    def __init__(self, system: Any, router: ContextUtilityRouterV2 | None = None):
        self.system = system
        self.router = router or ContextUtilityRouterV2()

    async def process_brain_agentic(
        self,
        user_input: str,
        user_id: str,
        emotion: str,
        save_ai_response: bool = True,
        mode: str = "messaging",
    ):
        system = self.system
        safety = system.safety.classifier.classify(user_input, emotion, mode)

        # Preserve the v1 critical-safety response and safe-memory write path.
        if safety.risk_type == "self_harm_or_suicide":
            return await system.process_brain_agentic(
                user_input=user_input, user_id=user_id, emotion=emotion,
                save_ai_response=save_ai_response, mode=mode,
            )

        memory_context = ""
        profile = {"openness": .5, "conscientiousness": .5, "extraversion": .5,
                   "agreeableness": .5, "neuroticism": .5}
        narrative = ""
        memory = getattr(system, "memory", None)
        if memory and memory.driver:
            if safety.allow_memory:
                # Retrieve once. The same candidate text is assessed by the Router
                # and, if selected, reused by Dialogue rather than fetched again.
                memory_context = await asyncio.to_thread(
                    memory.get_context, user_id,
                    current_emotion=emotion, current_message=user_input,
                )
            profile = await asyncio.to_thread(memory.get_user_profile, user_id)
            if memory_context:
                try:
                    narrative = await asyncio.to_thread(memory.get_narrative_profile, user_id)
                except Exception:
                    narrative = "No narrative yet."

        route = await asyncio.to_thread(
            self.router.decide,
            current_message=user_input,
            emotion=emotion,
            memory_context=memory_context if safety.allow_memory else "",
            ocean_profile=profile if safety.allow_ocean else {},
            narrative=narrative,
        )
        effective_memory = bool(route.use_memory and safety.allow_memory and memory_context)
        effective_ocean = bool(
            route.use_ocean and safety.allow_ocean and route.ocean_assessment.available
        )
        effective_rag = bool(route.use_rag and safety.allow_rag)
        effective_memory_context = memory_context if effective_memory else ""
        if effective_memory and route.memory_assessment.caution:
            effective_memory_context += (
                "\n[Context reliability note: " + route.memory_assessment.caution
                + " Ask a brief clarification if the prior detail may be stale or conflicting.]")

        rag_context = ""
        if effective_rag:
            rag_context = await asyncio.to_thread(system.knowledge.retrieve_examples, user_input, emotion)
        ocean_profile = profile if effective_ocean else {}
        profile_str = ", ".join(f"{key}: {value}" for key, value in ocean_profile.items())
        long_term_profile = f"OCEAN: {profile_str} | SUMMARY: {narrative if effective_memory else 'No narrative yet.'}"

        response = await asyncio.to_thread(
            system.dialogue.generate_response,
            user_input=user_input,
            emotion=emotion,
            response_time="normal",
            memory=effective_memory_context,
            rag_examples=rag_context,
            long_term_profile=long_term_profile,
            safe_mode=safety.safe_mode,
            risk_type=safety.risk_type,
            safety_instruction=system.safety.policy.safe_instruction(safety.risk_type),
            **ocean_profile,
        )

        # Storage permission is separate from whether this turn needs Memory
        # as an input source. Otherwise, a cold-start user routed RAG-only never
        # builds any GraphMemory history and can remain cold-start indefinitely.
        if memory and memory.driver and safety.allow_memory:
            stored_input = user_input
            raw_stored = True
            if not safety.store_raw_turn:
                stored_input = system.safety.sanitizer.build_safe_summary(
                    user_input=user_input, emotion=emotion, risk_type=safety.risk_type, ai_response=response)
                raw_stored = False
            await asyncio.to_thread(
                memory.add_turn,
                user_id, stored_input, emotion, response if save_ai_response else "",
                risk_level=safety.risk_level, risk_type=safety.risk_type, raw_stored=raw_stored,
            )

        decisions = route.as_dict()
        decisions.update({"use_rag": effective_rag, "use_memory": effective_memory,
                          "use_ocean": effective_ocean,
                          "effective_context_sources": {"rag": effective_rag, "memory": effective_memory,
                                                        "ocean": effective_ocean},
                          "safety_override": any((route.use_rag != effective_rag,
                                                  route.use_memory != effective_memory,
                                                  route.use_ocean != effective_ocean))})
        safety_record = asdict(safety) if is_dataclass(safety) else vars(safety)
        return response, decisions, safety_record

