"""Exploratory bounded pre-activation policies; legacy modes remain unchanged."""
from dataclasses import dataclass, field
import re
from agent.evidence_router_v3 import EvidenceContextRouterV3 as Legacy


@dataclass(frozen=True)
class SourcePlan:
    knowledge: bool = True
    memory: bool = True
    profile: bool = True
    reason: str = "uncertain: retain all sources"
    utility_estimates: dict[str, float] = field(default_factory=dict)


def plan_sources(message: str, mode: str) -> SourcePlan:
    """Only suppress sources on explicit, narrowly defined signals.

    The aggressive candidate is a research comparator, not a validated default.
    Neither policy uses evaluation annotations or private history contents.
    """
    text = message or ""
    standalone = bool(Legacy.STANDALONE.search(text)) and not Legacy.RECALL.search(text)
    no_history = bool(Legacy.NO_HISTORY.search(text))
    if mode == "progressive_conservative_v2":
        no_history = no_history or bool(re.search(
            r"\b(?:do not|don't|dont|without)\s+(?:use|refer to|mention|include|rely on|consider)"
            r"\b.{0,50}\b(?:past|previous|prior|earlier|history|memories|conversation|chats?)\b",
            text, re.I))
    explicit_style = bool(Legacy.EXPLICIT_STYLE.search(text))
    if mode in {"utility_pre_activation_v1", "progressive_evidence_v1",
                "progressive_conservative_v2"}:
        memory_cues = bool(re.search(
            r"\b(remember|remind me|what did i|what did we|what date|which day|when did i|"
            r"where did i|who did i|as i said|last time|earlier|previously|still|again|"
            r"usual|continuing|continue|ongoing|next step|follow up|we discussed|we talked|"
            r"my plan|my boundary|my preference|update|updated|changed|correction|instead)\b", text, re.I))
        no_history = bool(Legacy.NO_HISTORY.search(text))
        if mode == "progressive_conservative_v2":
            no_history = no_history or bool(re.search(
                r"\b(?:do not|don't|dont|without)\s+(?:use|refer to|mention|include|rely on|consider)"
                r"\b.{0,50}\b(?:past|previous|prior|earlier|history|memories|conversation|chats?)\b",
                text, re.I))
        standalone = bool(Legacy.STANDALONE.search(text)) and not Legacy.RECALL.search(text)
        advice_task = bool(re.search(
            r"\b(advice|suggest|suggestion|what should|how can i|how do i|strategy|coping|"
            r"give me a step|help me plan|options|explain|recommend)\b", text, re.I))
        explicit_style = bool(Legacy.EXPLICIT_STYLE.search(text))
        style_task = bool(re.search(
            r"\b(plan|planning|decide|decision|advice|options|suggest|help me|what should|"
            r"how can i|figure out|brainstorm|organize|prioritize)\b", text, re.I))
        utility = {
            "memory": (0.12 + (0.78 if memory_cues else 0.0)
                       - (0.68 if no_history or standalone else 0.0)),
            "knowledge": (0.08 + (0.74 if advice_task else 0.0)
                          - (0.30 if memory_cues else 0.0)),
            "profile": (0.05 + (0.70 if style_task and not explicit_style else 0.0)
                        - (0.50 if explicit_style else 0.0)),
        }
        utility = {key: round(max(0.0, min(1.0, value)), 2) for key, value in utility.items()}
        threshold = 0.50
        if mode == "progressive_conservative_v2":
            # The earlier screen showed that query-only lexical cues have poor
            # recall for implicit continuity needs. Preserve Memory except for
            # explicit no-history or narrowly standalone requests.
            memory = not (no_history or standalone)
            reason_prefix = "conservative progressive; retain Memory absent explicit opt-out"
        else:
            memory = utility["memory"] >= threshold
            reason_prefix = "query-only expected context utility"
        knowledge = utility["knowledge"] >= threshold
        profile = utility["profile"] >= threshold
        reason = (f"{reason_prefix}; utility threshold={threshold:.2f}; "
                  f"memory={utility['memory']:.2f}, knowledge={utility['knowledge']:.2f}, "
                  f"profile={utility['profile']:.2f}; no-history={no_history}; standalone={standalone}")
        return SourcePlan(knowledge, memory, profile, reason, utility)
    factorial = {"factorial_none": (False, False), "factorial_k": (True, False),
                 "factorial_m": (False, True), "factorial_km": (True, True)}
    if mode in factorial:
        knowledge, memory = factorial[mode]
        return SourcePlan(knowledge, memory, False, "fixed factorial source ablation")
    if mode == "preactivate_temporal":
        current_event = bool(re.search(r"\b(?:today|this morning|this afternoon|this evening|tonight|yesterday)\b", text, re.I))
        continuity = bool(re.search(r"\b(?:remember|recall|previous|earlier|before|again|still|usual|as we|as i|last time|we discussed|you said|i told|my plan|my preference|which|what did i|update)\b", text, re.I))
        skip_memory = standalone or no_history or (current_event and not continuity)
        return SourcePlan(True, not skip_memory, not explicit_style,
                          "skip memory for a time-specific current event without continuity cues")
    if mode == "preactivate_conservative":
        return SourcePlan(True, not (standalone or no_history), not explicit_style,
                          "explicit standalone/history/style constraints; otherwise retain")
    if mode == "preactivate_selective":
        return SourcePlan(not standalone, not (standalone or no_history),
                          not (standalone or explicit_style),
                          "suppress contextual sources for narrowly standalone requests")
    return SourcePlan()
