"""Phase 9 V3: local evidence-sufficiency gate for Memory listwise ranking.

V3 removes the V2 lexical/semantic set-agreement requirement. It skips the
unchanged listwise selector only when the local hybrid selection is concise,
directly query-supported, semantically strong, and temporally compact. The
candidate remains research-runner-only and preserves the production runtime.
"""
from __future__ import annotations

import hashlib

from agent.context_evidence_v3 import format_memory, select_hybrid_memory
from agent.listwise_memory_v3 import remote_ranking_consent
from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4

from backend.evaluate.benchmark.development.phase9_adaptive_ranker import (
    _evidence_agreement,
)


GATE_VERSION = "phase9-evidence-sufficiency-v3"
MIN_CANDIDATES = 20
MIN_QUERY_COVERAGE = 0.40
MIN_TOP_SIMILARITY = 0.70
MAX_EVIDENCE_TIME_SPAN_SECONDS = 14 * 24 * 60 * 60
MAX_LOCAL_SELECTED_COUNT = 5


def _evidence_sufficiency(query: str, rows: list[dict], semantic_rows: list[dict],
                          *, token_budget: int, limit: int) -> dict:
    """Assess local evidence without requiring lexical/dense set agreement."""
    # Reuse the exact local hybrid selection and signal calculations. V2's
    # agreement signal is diagnostic only here and is not part of the decision.
    base = _evidence_agreement(query, rows, semantic_rows,
                               token_budget=token_budget, limit=limit)
    signals = base["signals"]
    selected = base["selected"]
    checks = {
        "direct_evidence_coverage": signals["query_term_coverage"] >= MIN_QUERY_COVERAGE,
        "semantic_strength": signals["top_semantic_similarity"] >= MIN_TOP_SIMILARITY,
        "bounded_temporal_spread": signals["evidence_time_span_seconds"] <= MAX_EVIDENCE_TIME_SPAN_SECONDS,
        "nonempty_evidence": 0 < signals["local_selected_count"] <= MAX_LOCAL_SELECTED_COUNT,
        "lexical_and_semantic_views_available": (
            signals["lexical_top_k_count"] >= 1 and signals["semantic_top_k_count"] >= 5
        ),
    }
    return {"signals": signals, "checks": checks, "selected": selected,
            "skip_listwise": all(checks.values())}


class AdaptiveRankerGateV3:
    """Skip listwise ranking only with concise, supported local evidence."""

    requires_semantic_signal = True

    def __init__(self, client, shortlist_size: int = 80):
        self.client = client
        self.listwise = LexicalShortlistListwiseV4(client, shortlist_size=shortlist_size)

    def should_rank(self, records):
        return len(records) > MIN_CANDIDATES

    def for_user(self, memory, user_id):
        listwise = self.listwise.for_user(memory, user_id)
        class Scoped:
            def select(self, query, rows, *, question_date, token_budget=1200,
                       limit=10, semantic_records=None):
                if not remote_ranking_consent(memory, user_id):
                    selected = select_hybrid_memory(query, rows, (), limit=limit,
                                                    token_budget=token_budget)
                    return selected, {"status": "consent_local_fallback",
                                      "gate_version": GATE_VERSION,
                                      "ranker_escalated": False}
                semantic_rows = list(semantic_records or [])
                if not semantic_rows:
                    vectors = getattr(memory, "_phase9_query_vectors", {})
                    key = hashlib.sha256(query.encode("utf-8")).hexdigest()
                    vector = vectors.pop(key, None)
                    if vector is not None:
                        semantic_rows = memory.get_semantic_candidates(user_id, vector, limit=80)
                decision = _evidence_sufficiency(
                    query, rows, semantic_rows, token_budget=token_budget, limit=limit)
                if decision["skip_listwise"]:
                    selected = decision.pop("selected")
                    return selected, {
                        "status": "hybrid_selected",
                        "gate_version": GATE_VERSION,
                        "ranker_escalated": False,
                        "escalation_reason": "local_evidence_sufficient",
                        **decision,
                    }
                selected, metrics = listwise.select(
                    query, rows, question_date=question_date,
                    token_budget=token_budget, limit=limit)
                decision.pop("selected")
                metrics.update({
                    "gate_version": GATE_VERSION,
                    "ranker_escalated": True,
                    "escalation_reason": "local_evidence_not_sufficient",
                    **decision,
                })
                return selected, metrics
        return Scoped()

