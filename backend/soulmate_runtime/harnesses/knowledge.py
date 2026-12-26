"""Bounded, local retrieval tools for the Knowledge agent.

The corrective strategy probes emotion-scoped Chroma first and widens to the
same local collection only when that first result set is below the runtime's
existing evidence threshold. No network search or extra language-model call is
made by the harness.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from soulmate_runtime.extensions import LocalTool, ToolRegistry


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vector: list[float] = Field(min_length=1)
    limit: int = Field(ge=1, le=30)
    emotion: str | None = Field(default=None, max_length=40)


class RetrievedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    similarity: float = Field(ge=0.0, le=1.0)
    situation: str
    emotion: str
    response: str
    record_id: str


class SearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[RetrievedItem]
    raw_count: int = Field(ge=0)


@dataclass(frozen=True)
class SearchResult:
    text: str
    vector: list[float]
    relevance: float
    items: list[dict[str, Any]]
    trace: dict[str, Any]


class KnowledgeHarness:
    """A Knowledge-only registry with a bounded progressive retrieval policy."""

    SEARCH_SCOPED = "knowledge.search_emotion_scoped"
    SEARCH_ALL = "knowledge.search_unfiltered"
    GRANTS = (SEARCH_SCOPED, SEARCH_ALL)

    def __init__(self, agent: Any, *, relevance_floor: float = 0.55):
        if not 0.0 <= relevance_floor <= 1.0:
            raise ValueError("relevance_floor must be between 0 and 1")
        self.agent = agent
        self.relevance_floor = relevance_floor
        self.registry = ToolRegistry()
        self.registry.register(LocalTool(
            self.SEARCH_SCOPED,
            "Search local Knowledge examples matching the current emotion label.",
            self._scoped_search,
        ))
        self.registry.register(LocalTool(
            self.SEARCH_ALL,
            "Search all local Knowledge examples after scoped evidence is insufficient.",
            self._unfiltered_search,
        ))

    def _search(self, raw: dict[str, Any], *, filtered: bool) -> tuple[list[dict[str, Any]], int]:
        args = SearchArguments.model_validate(raw)
        kwargs: dict[str, Any] = {"k": args.limit}
        if filtered and args.emotion:
            kwargs["filter"] = {"emotion": args.emotion.lower()}
        matches = self.agent.vector_db.similarity_search_by_vector_with_relevance_scores(
            args.vector, **kwargs
        )
        rows = []
        for document, distance in matches:
            response = (document.metadata.get("response") or "").strip()
            if not self.agent._usable_support_example(response):
                continue
            rows.append({
                "similarity": max(0.0, min(1.0, 1.0 - max(0.0, float(distance)) / 2.0)),
                "situation": document.metadata.get("original_transcript") or "",
                "emotion": document.metadata.get("emotion") or "",
                "response": response,
                "record_id": str(document.metadata.get("id") or document.id or ""),
            })
        return rows, len(matches)

    def _scoped_search(self, raw: dict[str, Any]) -> dict[str, Any]:
        items, raw_count = self._search(raw, filtered=True)
        return SearchOutput(items=items, raw_count=raw_count).model_dump()

    def _unfiltered_search(self, raw: dict[str, Any]) -> dict[str, Any]:
        items, raw_count = self._search(raw, filtered=False)
        return SearchOutput(items=items, raw_count=raw_count).model_dump()

    @staticmethod
    def _render(items: list[dict[str, Any]]) -> str:
        return "\n\n".join(
            f"Example {i + 1}:\n- Situation: {item['situation']}\n"
            f"- User Emotion: {item['emotion']}\n- Ideal Response: {item['response']}"
            for i, item in enumerate(items)
        )

    def retrieve(
        self,
        query: str,
        emotion: str,
        *,
        k: int = 2,
        strategy: Literal["baseline", "corrective"] = "corrective",
        query_vector: list[float] | None = None,
    ) -> SearchResult:
        """Retrieve at most ``k`` usable examples with one or two local searches.

        ``baseline`` reproduces the current scoped-search behavior for a matched
        experiment. ``corrective`` broadens once if no usable scoped item clears
        the unchanged 0.55 relevance floor. The same query vector is reused.
        """
        if not 1 <= k <= 10:
            raise ValueError("k must be between 1 and 10")
        started = perf_counter()
        normalized_emotion = (emotion or "neutral").lower()
        vector = query_vector
        embedding_seconds = 0.0
        if vector is None:
            embedding_started = perf_counter()
            vector = self.agent.embedding_model.embed_query(
                f"{(query or '').strip() or 'User is silent'} (Emotion: {normalized_emotion})"
            )
            embedding_seconds = perf_counter() - embedding_started
        if not vector:
            return SearchResult("", [], 0.0, [], {
                "strategy": strategy, "actions": [], "search_calls": 0,
                "embedding_seconds": embedding_seconds,
                "retrieval_seconds": round(perf_counter() - started, 6),
                "fallback_reason": "embedding_unavailable",
            })

        search_args = {"vector": vector, "limit": max(k * 3, 6), "emotion": normalized_emotion}
        actions = [self.SEARCH_SCOPED]
        scoped_result = self.registry.invoke(self.SEARCH_SCOPED, search_args, grants=self.GRANTS)
        scoped = scoped_result.get("items", [])
        chosen_pool = scoped
        fallback_reason = None
        if strategy == "corrective":
            best_scoped = max((item["similarity"] for item in scoped), default=0.0)
            if best_scoped < self.relevance_floor:
                actions.append(self.SEARCH_ALL)
                fallback_reason = "scoped_evidence_below_relevance_floor"
                widened = self.registry.invoke(self.SEARCH_ALL, search_args, grants=self.GRANTS).get("items", [])
                merged = {item["record_id"] or (item["situation"], item["response"]): item
                          for item in [*scoped, *widened]}
                chosen_pool = sorted(merged.values(), key=lambda item: item["similarity"], reverse=True)
        elif scoped_result.get("raw_count", 0) == 0:
            actions.append(self.SEARCH_ALL)
            fallback_reason = "no_emotion_scoped_rows"
            widened = self.registry.invoke(self.SEARCH_ALL, search_args, grants=self.GRANTS).get("items", [])
            chosen_pool = widened
        selected = chosen_pool[:k]
        relevance = max((item["similarity"] for item in chosen_pool), default=0.0)
        trace = {
            "strategy": strategy,
            "actions": actions,
            "search_calls": len(actions),
            "scoped_candidates": len(scoped),
            "selected_count": len(selected),
            "fallback_reason": fallback_reason,
            "relevance_floor": self.relevance_floor,
            "embedding_seconds": round(embedding_seconds, 6),
            "retrieval_seconds": round(perf_counter() - started, 6),
        }
        self.agent.last_retrieval_items = selected
        self.agent.last_retrieval_filter_stats = {
            "candidate_count": len(scoped), "selected_count": len(selected),
            "search_calls": len(actions),
        }
        return SearchResult(self._render(selected), vector, relevance, selected, trace)
