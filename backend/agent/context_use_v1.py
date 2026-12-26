"""Query-only context-use policy for matched routing experiments."""
from __future__ import annotations

import re

from agent.context_evidence_v3 import tokens
from agent.evidence_router_v3 import EvidenceContextRouterV3


EXPLICIT_RECALL = re.compile(
    r"\b(remember|remind me|what did i|what did we|what was my|what date|which day|"
    r"when did i|where did i|who did i|what did you tell me|as i said|last time|"
    r"earlier|previously|previous conversation)\b", re.I)
CORRECTION = re.compile(
    r"\b(actually|correction|instead|i changed|update|updated|no longer|that changed|"
    r"the new plan|the current plan|i meant|not anymore)\b", re.I)
CONTINUITY = re.compile(
    r"\b(still|again|usual|continuing|continue|ongoing|next step|follow up|"
    r"we discussed|we talked|my plan|my boundary|my preference|this week|last week)\b", re.I)
EXPLICIT_NO_HISTORY = re.compile(
    r"\b(?:do not|don't|dont|without)\s+(?:use|refer to|mention|include|rely on|consider)"
    r"\b.{0,50}\b(?:past|previous|prior|earlier|history|memories|conversation|chats?)\b", re.I)


def context_use_mode(query: str) -> str:
    text = query or ""
    if (EvidenceContextRouterV3.NO_HISTORY.search(text) or EXPLICIT_NO_HISTORY.search(text) or
            EvidenceContextRouterV3.STANDALONE.search(text)):
        return "ignore_unneeded_history"
    if CORRECTION.search(text):
        return "check_for_current_correction"
    if EXPLICIT_RECALL.search(text):
        return "explicit_recall"
    if CONTINUITY.search(text):
        return "implicit_continuity"
    return "no_clear_history_need"


def memory_sufficiency(query: str, memory_text: str) -> dict:
    """Return a bounded routing hint; never supplies a fact or answer label."""
    mode = context_use_mode(query)
    query_terms = set(tokens(query))
    evidence_terms = set(tokens(memory_text))
    coverage = len(query_terms & evidence_terms) / max(1, len(query_terms))
    recall_needed = mode in {"explicit_recall", "check_for_current_correction"}
    if not recall_needed:
        status = "not_required_by_query"
    elif not memory_text.strip():
        status = "insufficient_no_evidence"
    elif coverage >= 0.14:
        status = "possibly_sufficient_verify_support"
    else:
        status = "uncertain_consider_bounded_lookup"
    return {"status": status, "context_use_mode": mode,
            "query_term_coverage": round(coverage, 3),
            "is_automatic_answer_authorization": False}


def add_context_use_policy(prompt: str, query: str, sufficiency: dict | None = None) -> str:
    mode = context_use_mode(query)
    instructions = {
        "explicit_recall": (
            "The user explicitly asks about prior conversation. State only the detail supported by the supplied history. "
            "If the compact evidence is insufficient or conflicting, use the bounded owner-scoped lookup when available."),
        "implicit_continuity": (
            "Use relevant history quietly to understand the continuing situation. Mention a past detail only when it materially helps."),
        "check_for_current_correction": (
            "Check whether the current message updates past information. Prefer a clear current correction; do not revive an outdated detail."),
        "ignore_unneeded_history": (
            "Ignore past conversation for this request unless the user explicitly reconnects it to the current message."),
        "no_clear_history_need": (
            "Use personal history only if it clearly changes what would be helpful. Do not introduce unrelated facts."),
    }[mode]
    suff = (sufficiency or {}).get("status", "not_assessed")
    section = ("\n\nContext-use routing: " + instructions +
               " Assess whether the selected history answers the memory need; search at most when a missing fact would materially change the reply. "
               "Never guess a missing fact. Current explicit instructions take precedence over inferred preferences. "
               f"Runtime sufficiency hint: {suff} (heuristic only; not an answer label).")
    marker = "\nCurrent message: "
    boundary = prompt.rfind(marker)
    return prompt + section if boundary < 0 else prompt[:boundary] + section + prompt[boundary:]
