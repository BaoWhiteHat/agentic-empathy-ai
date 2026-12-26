"""Phase 9 experimental evidence-agreement gate for Memory listwise ranking.

This selector is injected only by the Phase 9 research runner. It never changes
Safety, Memory eligibility, owner scope, or the remote-ranking consent boundary.
The fast path uses the existing owner-index vectors (user-input representation)
only to compare lexical and semantic evidence. Listwise rank embeddings continue
to use the separate full-turn representation in cached_listwise_memory_v3.
"""
from __future__ import annotations

import hashlib
from datetime import datetime

from agent.context_evidence_v3 import format_memory, select_hybrid_memory, tokens
from agent.context_use_v1 import memory_sufficiency
from agent.listwise_memory_v3 import remote_ranking_consent
from agent.listwise_memory_v3b import document, lexical_order
from soulmate_runtime.harnesses.memory import LexicalShortlistListwiseV4


GATE_VERSION = "phase9-evidence-agreement-v2"
MIN_CANDIDATES = 20
TOP_K = 10
MIN_RANK_AGREEMENT = 0.70
MIN_QUERY_COVERAGE = 0.40
MIN_TOP_SIMILARITY = 0.70
MAX_EVIDENCE_TIME_SPAN_SECONDS = 14 * 24 * 60 * 60


def _key(row: dict) -> tuple[str, str, str]:
    return (str(row.get("input") or ""), str(row.get("response") or ""),
            str(row.get("time") or ""))


def _seconds(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError):
            return None
    return None


def _evidence_agreement(query: str, rows: list[dict], semantic_rows: list[dict],
                        *, token_budget: int, limit: int) -> dict:
    """Compute answer-blind confidence signals from independent local rankings."""
    docs = [document(row) for row in rows]
    query_terms = set(tokens(query))
    lexical_ordered = [index for index in lexical_order(query, docs, rows)
                       if query_terms.intersection(tokens(docs[index]))][:TOP_K]
    lexical = {_key(rows[index]) for index in lexical_ordered}
    semantic_ordered = semantic_rows[:TOP_K]
    semantic = {_key(row) for row in semantic_ordered}
    # Overlap coefficient is more appropriate than Jaccard when exact lexical
    # retrieval yields one decisive record and the semantic top-k contains a
    # broader neighborhood. Missing lexical evidence still forces escalation.
    agreement = len(lexical & semantic) / max(1, min(len(lexical), len(semantic)))
    selected = select_hybrid_memory(query, rows, semantic_rows, limit=limit,
                                    token_budget=token_budget)
    coverage = memory_sufficiency(query, format_memory(selected))["query_term_coverage"]
    similarities = [float(row.get("similarity", 0) or 0) for row in semantic_ordered]
    top_similarity = max(similarities, default=0.0)
    time_values = [_seconds(row.get("time")) for row in semantic_ordered]
    time_values = [value for value in time_values if value is not None]
    time_span = max(time_values) - min(time_values) if len(time_values) > 1 else 0.0
    signals = {
        "candidate_count": len(rows),
        "semantic_candidate_count": len(semantic_rows),
        "lexical_top_k_count": len(lexical),
        "semantic_top_k_count": len(semantic),
        "rank_agreement_overlap_coefficient": round(agreement, 4),
        "query_term_coverage": round(float(coverage), 4),
        "top_semantic_similarity": round(top_similarity, 4),
        "evidence_time_span_seconds": round(time_span, 2),
        "local_selected_count": len(selected),
        "local_selected_evidence_sha256": hashlib.sha256(
            format_memory(selected).encode("utf-8")).hexdigest(),
    }
    checks = {
        "independent_rank_agreement": agreement >= MIN_RANK_AGREEMENT,
        "direct_evidence_coverage": coverage >= MIN_QUERY_COVERAGE,
        "semantic_strength": top_similarity >= MIN_TOP_SIMILARITY,
        "bounded_temporal_spread": time_span <= MAX_EVIDENCE_TIME_SPAN_SECONDS,
        "nonempty_evidence": bool(selected),
        "two_rankers_available": len(lexical) >= 1 and len(semantic) >= 5,
    }
    return {"signals": signals, "checks": checks, "selected": selected,
            "skip_listwise": all(checks.values())}


class AdaptiveRankerGateV2:
    """Skip listwise ranking only when lexical and semantic evidence agree."""

    requires_semantic_signal = True

    def __init__(self, client, shortlist_size: int = 80):
        self.client = client
        self.listwise = LexicalShortlistListwiseV4(client, shortlist_size=shortlist_size)

    def should_rank(self, records):
        return len(records) > MIN_CANDIDATES

    def for_user(self, memory, user_id):
        listwise = self.listwise.for_user(memory, user_id)
        parent = self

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
                    # The frozen graph already obtains this exact query vector
                    # from Knowledge for the same request. The Phase 9 adapter
                    # exposes it ephemerally on the in-memory owner object; it
                    # is never written to Neo4j or to an experiment artifact.
                    vectors = getattr(memory, "_phase9_query_vectors", {})
                    vector = vectors.pop(hashlib.sha256(query.encode("utf-8")).hexdigest(), None)
                    if vector is not None:
                        semantic_rows = memory.get_semantic_candidates(user_id, vector, limit=80)
                signals = _evidence_agreement(query, rows, semantic_rows,
                                              token_budget=token_budget, limit=limit)
                # The semantic signal is a local user-index vector lookup. It is
                # not the listwise rank vector and never substitutes for it.
                if signals["skip_listwise"]:
                    selected = signals.pop("selected")
                    return selected, {
                        "status": "hybrid_selected",
                        "gate_version": GATE_VERSION,
                        "ranker_escalated": False,
                        "escalation_reason": "independent_retrievers_agree",
                        **signals,
                    }

                selected, metrics = listwise.select(
                    query, rows, question_date=question_date,
                    token_budget=token_budget, limit=limit)
                signals.pop("selected")
                metrics.update({
                    "gate_version": GATE_VERSION,
                    "ranker_escalated": True,
                    "escalation_reason": "insufficient_evidence_agreement",
                    **signals,
                })
                return selected, metrics

        return Scoped()

