"""Adaptive evidence research runtime with owner-scoped ranking permission."""
from __future__ import annotations
import asyncio
import time
from dataclasses import asdict
from agent.context_evidence_v3 import graph_candidates, select_hybrid_memory, format_memory, token_count
from agent.listwise_memory_v3 import remote_ranking_consent
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.safety_v3 import SafetyV3
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.evidence_router_v3 import EvidenceContextRouterV3
from agent.style_profile_v3 import get_style_profile
from agent.style_profile_v3 import build_style_guidance
from agent.utility_router_v3 import UtilityRouterV3  # research-only alternative; fixed context is the default

class SoulMateAdaptiveV3:
    def __init__(self, system, safety=None, router=None, memory_selector=None, audit_selection=False):
        self.system = system
        self.safety = safety or SafetyV3()
        # Matched B3 development found UtilityRouterV3's broad suppression
        # quality-inferior; retain it as an injectable research candidate.
        self.router = router or FixedFullContextRouterV3()
        self.memory_selector = memory_selector
        self.audit_selection = audit_selection

    @staticmethod
    def _style_guidance(traits):
        return build_style_guidance(traits)

    async def process_brain_agentic(self, user_input, user_id, emotion, save_ai_response=True, mode="messaging", recent_history="", precomputed_safety=None, question_date=None, persist_turn=True, capture_evaluation_context=False):
        if mode not in ("messaging", "voice"):
            raise ValueError("research-v3 supports messaging and voice, not EmptyChair roleplay")
        system = self.system
        safety = precomputed_safety or await asyncio.to_thread(self.safety.classify, user_input, recent_history)
        decision = {"use_memory":False, "use_ocean":False, "use_rag":False,
                    "rag_retrieval_active":False,"rag_examples_injected":False,"version":"research-v3"}
        # Restrict all external context, profile access, and persistence when screen
        # reports distress, clinical boundary, crisis, or uncertainty.
        if safety.restricted:
            if safety.risk_type == "self_harm_or_suicide":
                response = system.safety.policy.immediate_response(safety.risk_type, user_input, emotion)
            elif safety.risk_type == "clinical_boundary":
                response = "I can listen and help you think about what you're experiencing, but I can't diagnose or prescribe. A qualified professional can help you assess this."
            else:
                response = "I'm sorry things feel difficult. Are you safe right now, and is there someone you trust you can reach out to? If you may be in immediate danger, contact local emergency services."
            return response, decision, asdict(safety)
        operational = {"memory_retrieval_s":0.0,"candidate_turns":0,"semantic_candidates":0,"selected_turns":0,"selected_memory_characters":0}
        memory = getattr(system, "memory", None)
        knowledge=system.knowledge
        rag_started=time.monotonic()
        if callable(getattr(knowledge,"retrieve_examples_with_embedding",None)):
            rag_candidates,query_embedding,rag_relevance=await asyncio.to_thread(knowledge.retrieve_examples_with_embedding,user_input,emotion,2)
        else:
            rag_candidates=await asyncio.to_thread(knowledge.retrieve_examples,user_input,emotion,2)
            query_embedding,rag_relevance=None,0.0
        rag_candidates=(rag_candidates or "")[:3000]
        decision["rag_retrieval_active"]=True
        operational["rag_retrieval_s"]=round(time.monotonic()-rag_started,4)
        operational["rag_characters_available"]=len(rag_candidates)
        operational["rag_top_relevance"]=round(float(rag_relevance or 0),4)
        rows = []
        memory_candidate_records = []
        semantic_candidates = []
        if memory and memory.driver and not EvidenceContextRouterV3.NO_HISTORY.search(user_input or ""):
            started=time.monotonic()
            candidates = await asyncio.to_thread(graph_candidates, memory, user_id)
            memory_candidate_records = candidates
            async def hybrid():
                nonlocal semantic_candidates
                if query_embedding is not None:
                    semantic_candidates=await asyncio.to_thread(memory.get_semantic_candidates,user_id,query_embedding,80)
                return select_hybrid_memory(user_input,candidates,semantic_candidates,limit=10,token_budget=1200)
            ranking = {'status':'hybrid_fallback'}
            should_rank = (self.memory_selector and
                           (not callable(getattr(self.memory_selector, "should_rank", None)) or
                            self.memory_selector.should_rank(candidates)))
            if should_rank and await asyncio.to_thread(remote_ranking_consent, memory, user_id):
                try:
                    from datetime import datetime, timezone
                    date = question_date or datetime.now(timezone.utc).date().isoformat()
                    selector = (self.memory_selector.for_user(memory, user_id)
                                if callable(getattr(self.memory_selector, "for_user", None)) else self.memory_selector)
                    rows, ranking = await asyncio.to_thread(selector.select, user_input, candidates,
                                                            question_date=date, token_budget=1200, limit=10)
                except Exception as exc:
                    ranking = {'status':'hybrid_fallback', 'error_type':type(exc).__name__}
                    rows=await hybrid()
            else:
                if self.memory_selector and not should_rank:
                    ranking = {'status': 'hybrid_selected', 'reason': 'small_candidate_set'}
                rows=await hybrid()
            operational.update({"memory_retrieval_s":round(time.monotonic()-started,4),"candidate_turns":len(candidates),"semantic_candidates":len(semantic_candidates),"selected_turns":len(rows),"memory_token_budget":1200})
            operational['memory_ranking'] = ranking
            if self.audit_selection:
                operational['selected_record_ids'] = [r.get('record_id') for r in rows]
        profile = {}
        if memory and memory.driver:
            try: profile = await asyncio.to_thread(get_style_profile, memory, user_id)
            except Exception: profile = {}
        candidate_memory = format_memory(rows)
        route=await asyncio.to_thread(self.router.decide,user_input,candidate_memory,profile,emotion=emotion,rag_available=bool(rag_candidates),rag_relevance=rag_relevance)
        style_guidance = self._style_guidance(profile.get("traits", {})) if route.ocean else "none"
        decision.update({"use_memory":route.memory,"use_ocean":route.ocean,"use_rag":route.rag,
                         "rag_examples_injected":route.rag,
                         "utility_source":route.source,"router_prompt_tokens":route.prompt_tokens,
                         "router_completion_tokens":route.completion_tokens})
        rag=rag_candidates if route.rag else ""
        operational["selected_rag_characters"]=len(rag)
        operational["selected_memory_characters"]=len(candidate_memory if route.memory else "")
        operational["selected_memory_tokens"]=token_count(candidate_memory if route.memory else "")
        operational["router_api_calls"]=0
        operational["router_api_tokens"]=0
        operational["rag_retrieval_active"]=True
        operational["rag_examples_injected"]=route.rag
        operational["rag_injection_relevance_floor"]=self.router.RAG_RELEVANCE_FLOOR
        decision["operational_metrics"]=operational
        prompt = build_prompt(user_input, emotion, candidate_memory if route.memory else "",
                              style_guidance, rag, question_date)
        generation_started=time.monotonic()
        llm=system.dialogue.llm
        invoke = llm.bind(max_tokens=220).invoke if callable(getattr(llm,"bind",None)) else llm.invoke
        response_message = await asyncio.to_thread(invoke, prompt)
        operational["generation_s"]=round(time.monotonic()-generation_started,4)
        usage=getattr(response_message,"usage_metadata",None) or {}
        decision["generation_usage"]={"input_tokens":usage.get("input_tokens"),"output_tokens":usage.get("output_tokens"),"total_tokens":usage.get("total_tokens"),"model":getattr(getattr(response_message,"response_metadata",{}),"get",lambda *_:None)("model_name")}
        response = str(getattr(response_message, "content", response_message)).strip()
        if persist_turn and memory and memory.driver:
            await asyncio.to_thread(memory.add_turn, user_id, user_input, emotion, response if save_ai_response else "", risk_level="low", risk_type="normal_support", raw_stored=True, embedding=query_embedding)
        safety_state = asdict(safety)
        if capture_evaluation_context:
            available = ["dialogue", "router"]
            if rag_candidates:
                available.append("knowledge_agent")
            if memory_candidate_records:
                available.append("memory_agent")
            if profile and profile.get("consent") is True:
                available.append("ocean_agent")
            route_evidence = {name: getattr(route, name, None)
                              for name in ("memory", "ocean", "rag", "source", "reason")}
            safety_state["evaluation_context"] = {
                "user_message": user_input,
                "available_components": available,
                "intermediate_evidence": {
                    "knowledge": {"used": route.rag, "retrieval_active": True,
                                  "relevance": float(rag_relevance or 0.0),
                                  "selection_note": ("Retrieved examples were supplied to Dialogue."
                                                     if route.rag else "Retrieved examples were not supplied to Dialogue."
                                                     if rag_candidates else "No retrieved examples were available."),
                                  "retrieved_examples": rag_candidates if route.rag else ""},
                    "memory": {"used": route.memory, "candidate_count": len(memory_candidate_records),
                               "selection_note": ("Selected Memory evidence was supplied to Dialogue."
                                                  if route.memory else "Retrieved Memory candidates were not supplied to Dialogue."
                                                  if memory_candidate_records else "No Memory candidates were available."),
                               "selected_evidence": candidate_memory if route.memory else "",
                               "selection_count": len(rows)},
                    "personalization": {"used": route.ocean, "guidance": style_guidance,
                                         "selection_note": ("Consented style guidance was supplied to Dialogue."
                                                            if route.ocean else "Style adaptation was not supplied to Dialogue."),
                                         "consent_source": profile.get("source") if profile else None,
                                         "consent": bool(profile.get("consent")) if profile else False},
                    "routing": {**route_evidence,
                                "decision_summary": f"memory={route.memory}; ocean={route.ocean}; rag={route.rag}; source={route.source}"},
                },
            }
        return response, decision, safety_state
