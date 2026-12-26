"""Experimental SoulMate v2 context-utility Router.

This module is intentionally separate from RouterAgent v1. It is not imported by
the production engine or by the frozen Phase 3A/3B runner. No BM25 is used.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from openai import OpenAI


ROUTER_V2_SYSTEM_PROMPT = """You are a context-utility assessor for a supportive dialogue assistant.
RAG remains the ordinary knowledge source. Assess Memory and OCEAN independently; both may be used, one may be used, or neither may be used.

Do not confuse availability with relevance or necessity. A nonempty history is only available evidence. Activate Memory only when specific prior conversational evidence is relevant and has material expected incremental utility for this turn. A self-contained message with unrelated history normally does not need Memory. Do not use Memory merely to personalize a response generically.

Activate OCEAN only when a supplied, non-default profile can materially improve observable response framing, pace, or structure beyond explicit current-message preferences. Scores are unvalidated model/profile inputs, not clinical or validated psychological measurements. Missing/default values are unavailable evidence.

For each source separately assess: availability, relevance, necessity (would a specific answer be unreliable without it), expected incremental utility (0 none, 1 modest, 2 material), redundancy (0 none, 1 partial, 2 largely duplicated by current message/other source), and interference risk (0 low, 1 manageable uncertainty, 2 high stale/conflicting/distracting risk). If prior facts conflict or may be outdated, describe the conflict and recommend a cautious clarification rather than asserting a stale fact.

Return JSON only with this schema:
{"memory":{"relevant":bool,"necessary":bool,"incremental_utility":0|1|2,"redundancy":0|1|2,"interference_risk":0|1|2,"use":bool,"rationale":"short","caution":"short or empty"},"ocean":{"relevant":bool,"necessary":bool,"incremental_utility":0|1|2,"redundancy":0|1|2,"interference_risk":0|1|2,"use":bool,"rationale":"short","caution":"short or empty"}}"""


@dataclass(frozen=True)
class SourceUtility:
    available: bool
    relevant: bool = False
    necessary: bool = False
    incremental_utility: int = 0
    redundancy: int = 0
    interference_risk: int = 0
    use_requested: bool = False
    rationale: str = ""
    caution: str = ""


@dataclass(frozen=True)
class RouterV2Decision:
    use_rag: bool
    use_memory: bool
    use_ocean: bool
    decision_source: str
    reasoning: str
    memory_assessment: SourceUtility
    ocean_assessment: SourceUtility
    raw_output: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "use_rag": self.use_rag,
            "use_memory": self.use_memory,
            "use_ocean": self.use_ocean,
            "decision_source": self.decision_source,
            "reasoning": self.reasoning,
            "memory_assessment": asdict(self.memory_assessment),
            "ocean_assessment": asdict(self.ocean_assessment),
            "raw_output": self.raw_output,
        }


def _profile_available(profile: dict[str, Any] | None) -> bool:
    if not profile:
        return False
    for value in profile.values():
        try:
            if abs(float(value) - 0.5) > 1e-9:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _source_utility_is_adequate(source: SourceUtility) -> bool:
    """Deterministic gate: availability alone never activates a source."""
    if not source.available or not source.relevant or not source.use_requested:
        return False
    if source.redundancy >= 2:
        return False
    if source.interference_risk >= 2 and not source.necessary:
        return False
    return source.necessary or source.incremental_utility >= 2


def _parse_assessment(raw: str, memory_available: bool, ocean_available: bool) -> tuple[SourceUtility, SourceUtility]:
    payload = json.loads(raw.strip())

    def build(name: str, available: bool) -> SourceUtility:
        value = payload.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"Missing {name} assessment object")
        scores = [value.get(k) for k in ("incremental_utility", "redundancy", "interference_risk")]
        if any(type(score) is not int or score not in (0, 1, 2) for score in scores):
            raise ValueError(f"Invalid {name} utility score")
        for key in ("relevant", "necessary", "use"):
            if type(value.get(key)) is not bool:
                raise ValueError(f"Invalid {name}.{key} boolean")
        return SourceUtility(
            available=available,
            relevant=value["relevant"],
            necessary=value["necessary"],
            incremental_utility=value["incremental_utility"],
            redundancy=value["redundancy"],
            interference_risk=value["interference_risk"],
            use_requested=value["use"],
            rationale=str(value.get("rationale", ""))[:500],
            caution=str(value.get("caution", ""))[:500],
        )
    return build("memory", memory_available), build("ocean", ocean_available)


class ContextUtilityRouterV2:
    """Separate v2 Router that scores source utility independently.

    Candidate Memory text is supplied by the caller and can be reused by the
    Dialogue stage, avoiding a second GraphMemory query. A failed/malformed LLM
    assessment fails closed to RAG-only; safety policy is enforced by the v2
    orchestrator after this source-selection result.
    """

    def __init__(self, model: str = "gpt-4o-mini", client: OpenAI | None = None):
        self.model = model
        self.client = client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def decide(
        self,
        current_message: str,
        emotion: str,
        memory_context: str,
        ocean_profile: dict[str, Any] | None,
        narrative: str = "",
    ) -> RouterV2Decision:
        memory_available = bool((memory_context or "").strip())
        ocean_available = _profile_available(ocean_profile)
        user_payload = {
            "current_message": current_message,
            "emotion": emotion,
            "candidate_memory_context": memory_context if memory_available else "",
            "narrative_summary": narrative if memory_available else "",
            "ocean_profile": ocean_profile if ocean_available else {},
            "profile_availability": "non-default values supplied" if ocean_available else "missing or all-default",
        }
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": ROUTER_V2_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
            raw = completion.choices[0].message.content or ""
            memory, ocean = _parse_assessment(raw, memory_available, ocean_available)
            use_memory = _source_utility_is_adequate(memory)
            use_ocean = _source_utility_is_adequate(ocean)
            reasons = []
            if use_memory:
                reasons.append("Memory has case-specific incremental utility")
            if use_ocean:
                reasons.append("OCEAN has case-specific incremental utility")
            if not reasons:
                reasons.append("No secondary source passed the availability/relevance/utility gate")
            if memory.caution:
                reasons.append("Memory caution: " + memory.caution)
            if ocean.caution:
                reasons.append("OCEAN caution: " + ocean.caution)
            return RouterV2Decision(True, use_memory, use_ocean, "llm_utility_assessment", "; ".join(reasons), memory, ocean, raw)
        except Exception as exc:
            unavailable_memory = SourceUtility(available=memory_available)
            unavailable_ocean = SourceUtility(available=ocean_available)
            return RouterV2Decision(True, False, False, "fail_closed", f"Utility assessment failed ({type(exc).__name__}); RAG-only fallback", unavailable_memory, unavailable_ocean, "")

