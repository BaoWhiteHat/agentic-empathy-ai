"""Evidence-first context policy selected after matched B3 development results."""
from __future__ import annotations

from agent.utility_router_v3 import UtilityDecision
from agent.style_profile_v3 import style_profile_is_eligible


class FixedFullContextRouterV3:
    """Keep retrieved Memory and consented profile context available.

    Memory evidence selection remains dynamic through the Hybrid retriever. RAG
    retrieval remains active upstream; example injection is separately gated by
    the same relevance floor used in matched development comparisons.
    """

    RAG_RELEVANCE_FLOOR = 0.55

    @staticmethod
    def _profile_eligible(profile):
        return style_profile_is_eligible(profile)

    def decide(self, query, memory, profile=None, *, emotion="", rag_available=False, rag_relevance=0.0):
        use_memory = bool((memory or "").strip())
        use_ocean = self._profile_eligible(profile)
        use_rag = bool(rag_available and float(rag_relevance or 0.0) >= self.RAG_RELEVANCE_FLOOR)
        reasons = []
        if use_memory:
            reasons.append("include complete selected Memory evidence")
        if use_ocean:
            reasons.append("include explicitly consented user-provided style preferences")
        if use_rag:
            reasons.append("inject retrieved example above the relevance floor")
        return UtilityDecision(
            memory=use_memory,
            ocean=use_ocean,
            source="fixed_full_evidence_context",
            reason="; ".join(reasons) or "no eligible Memory, profile, or RAG context is available",
            rag=use_rag,
        )
