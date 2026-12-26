"""Conservative source selection for research-v3.

Retrieval remains active upstream. Suppression requires an explicit instruction
or a clearly standalone request. Ambiguous requests retain selected evidence.
"""
from __future__ import annotations

import re

from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.style_profile_v3 import normalize_communication_preferences
from agent.utility_router_v3 import UtilityDecision


class EvidenceContextRouterV3(FixedFullContextRouterV3):
    NO_HISTORY = re.compile(r"\b(?:do not|don't|dont|without)\s+(?:use|refer to|mention|include|using|referring to)\s+(?:my |our |any |the )?(?:past|previous|prior|earlier|history|memories|conversation)", re.I)
    EXPLICIT_STYLE = re.compile(r"\b(?:keep (?:it|your (?:answer|reply|response)) (?:short|brief|concise)|be (?:brief|concise|direct)|(?:no|less) advice|(?:just|only) listen|step.by.step|use (?:a |an )?(?:gentle|direct|warm|formal|casual) (?:tone|style))\b", re.I)
    STANDALONE = re.compile(r"^\s*(?:please\s+)?(?:define\b|translate\b|what does .{1,100} mean\??\s*$|what is the capital of\b|convert\b|calculate\b)", re.I)
    RECALL = re.compile(r"\b(?:remember|earlier|previously|last time|as (?:i|we) (?:said|discussed)|you (?:said|told)|my (?:plan|preference|appointment|boundary))\b", re.I)

    def decide(self, query, memory, profile=None, *, emotion="", rag_available=False, rag_relevance=0.0):
        base = super().decide(query, memory, profile, emotion=emotion, rag_available=rag_available,
                              rag_relevance=rag_relevance)
        no_history = bool(self.NO_HISTORY.search(query or ""))
        standalone = bool(self.STANDALONE.search(query or "")) and not self.RECALL.search(query or "")
        use_memory = base.memory and not (no_history or standalone)
        has_explicit_profile = bool(normalize_communication_preferences((profile or {}).get("preferences", {})))
        use_style = base.ocean and not self.EXPLICIT_STYLE.search(query or "") and (
            has_explicit_profile or not standalone)
        return UtilityDecision(memory=use_memory, ocean=use_style, rag=base.rag,
                               source="conservative_evidence_context",
                               reason="Explicit preferences and standalone requests take precedence. Uncertain context is retained.")
