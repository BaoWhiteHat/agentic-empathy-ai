"""Phase 8 experimental gate for expensive consented Memory reranking.

The gate always returns local Hybrid evidence on easy requests and escalates to
the frozen listwise selector for difficult or weak-evidence requests. It never
changes whether Memory is eligible, the owner scope, or remote-ranking consent.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from agent.context_evidence_v3 import format_memory, select_hybrid_memory
from agent.context_use_v1 import memory_sufficiency
from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4


GATE_VERSION = "adaptive-rerank-v1"
MIN_RANKING_SIZE = 20
MIN_QUERY_TERM_COVERAGE = 0.50

# Preserve the higher-cost ranker for cases where order, aggregation, updates,
# multiple sessions, missing evidence, or changing facts are likely to matter.
COMPLEX_QUERY = re.compile(
    r"\b(when|date|day|year|month|before|after|since|until|latest|recent|previous|earlier|"
    r"first|last|current|changed|change|update|updated|correction|actually|instead|used to|"
    r"no longer|compare|compared|difference|versus|both|across|multiple|each|every|"
    r"how many|count|list|several|session|sessions|not mentioned|cannot tell|do not know|"
    r"unknown|abstain|favorite|favourite|prefer|preference|preferred|like best|enjoy most|"
    r"remember|remind me|what did i|what was my|what have i|as i said|last time|"
    r"my usual|my typical|my go-to|my routine|my style|my taste|what kind of|what type of|"
    r"what do i (?:like|love|enjoy|prefer|want)|what did i (?:like|love|enjoy|prefer|want)|"
    r"you told me|you suggested|you recommended|suggestions?|recommend(?:ation)?s?|"
    r"advice|tips?|ideas?|tonight|tomorrow|weekend|lately|"
    r"i(?:'|’)m thinking|i(?:'|’)ve been thinking|thinking about)\b",
    re.IGNORECASE,
)


def gate_decision(query: str, records: list[dict[str, Any]], *, token_budget: int = 1200,
                  limit: int = 10) -> dict[str, Any]:
    """Return a private-text-free decision using only the message and history."""
    local = select_hybrid_memory(query, records, (), limit=limit, token_budget=token_budget)
    sufficiency = memory_sufficiency(query, format_memory(local))
    complex_query = bool(COMPLEX_QUERY.search(query or ""))
    supported = bool(local) and sufficiency["query_term_coverage"] >= MIN_QUERY_TERM_COVERAGE
    escalate = complex_query or not supported
    reason = ("query_complexity_requires_reranking" if complex_query else
              "local_evidence_missing_or_weak" if not supported else
              "direct_hybrid_evidence_sufficient")
    return {
        "gate_version": GATE_VERSION,
        "escalate": escalate,
        "reason": reason,
        "query_complexity_cue": complex_query,
        "query_term_coverage": sufficiency["query_term_coverage"],
        "local_selected_count": len(local),
        "local_selected_evidence_sha256": hashlib.sha256(
            format_memory(local).encode("utf-8")).hexdigest(),
        "local_rows": local,
    }


class AdaptiveRankerGateV1:
    """Memory selector that skips only expensive listwise ranking on clear cases."""

    def __init__(self, client, shortlist_size: int = 80):
        self.client = client
        self.listwise = LexicalShortlistListwiseV4(client, shortlist_size=shortlist_size)

    def should_rank(self, records):
        return len(records) > MIN_RANKING_SIZE

    def for_user(self, memory, user_id):
        listwise = self.listwise.for_user(memory, user_id)

        class Scoped:
            def select(self, query, rows, *, question_date, token_budget=1200, limit=10):
                decision = gate_decision(query, rows, token_budget=token_budget, limit=limit)
                if not decision["escalate"]:
                    selected = decision.pop("local_rows")
                    decision.update({
                        "status": "hybrid_selected",
                        "candidate_count": len(rows),
                        "preselection_count": len(selected),
                        "preselection": "phase8_local_hybrid",
                        "ranker_escalated": False,
                    })
                    return selected, decision

                selected, metrics = listwise.select(query, rows, question_date=question_date,
                                                     token_budget=token_budget, limit=limit)
                metrics.update({
                    "gate_version": GATE_VERSION,
                    "ranker_escalated": True,
                    "ranker_escalation_reason": decision["reason"],
                    "gate_query_complexity_cue": decision["query_complexity_cue"],
                    "gate_query_term_coverage": decision["query_term_coverage"],
                    "gate_local_evidence_sha256": decision["local_selected_evidence_sha256"],
                })
                return selected, metrics

        return Scoped()
