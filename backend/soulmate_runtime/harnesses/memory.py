"""Bounded lexical preselection for consented long-history reranking."""
from __future__ import annotations

import re

from agent.cached_listwise_memory_v3 import CachedOwnerListwiseV3
from agent.listwise_memory_v3b import document, lexical_order


class LexicalShortlistListwiseV4:
    """Rerank at most ``shortlist_size`` lexical candidates per request.

    The existing listwise ranker and owner-scoped cache remain responsible for
    dense ranking, Luna ordering, and the final context budget. If BM25 has no
    lexical signal, raise so the LangGraph node can use its existing local
    Hybrid fallback instead of pruning the history arbitrarily.
    """

    MIN_RANKING_SIZE = 20

    def __init__(self, client, shortlist_size: int = 80):
        if type(shortlist_size) is not int or shortlist_size <= self.MIN_RANKING_SIZE:
            raise ValueError("shortlist_size must be an integer greater than 20")
        self.client = client
        self.shortlist_size = shortlist_size

    def should_rank(self, records):
        return len(records) > self.MIN_RANKING_SIZE

    def for_user(self, memory, user_id):
        parent = self
        cached = CachedOwnerListwiseV3(self.client).for_user(memory, user_id)

        class Scoped:
            def select(self, query, rows, **kwargs):
                if len(rows) <= parent.shortlist_size:
                    selected, metrics = cached.select(query, rows, **kwargs)
                    return selected, {**metrics, "candidate_count": len(rows),
                                      "preselection_count": len(rows), "preselection": "none_below_cap"}

                docs = [document(row) for row in rows]
                query_terms = set(re.findall(r"\w+", query.casefold()))
                has_overlap = any(query_terms.intersection(re.findall(r"\w+", doc.casefold()))
                                  for doc in docs)
                if not has_overlap:
                    raise ValueError("No lexical overlap; use Hybrid fallback")

                order = lexical_order(query, docs, rows)
                candidate_indices = order[:parent.shortlist_size]
                candidates = [rows[index] for index in candidate_indices]
                selected, metrics = cached.select(query, candidates, **kwargs)
                return selected, {**metrics, "candidate_count": len(rows),
                                  "preselection_count": len(candidates),
                                  "preselection": "bm25_top_k"}

        return Scoped()
