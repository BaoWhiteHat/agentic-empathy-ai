"""Typed agent contracts shared by the canonical LangGraph runtime."""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentName(StrEnum):
    PERCEPTION = "perception"
    KNOWLEDGE = "knowledge"
    MEMORY = "memory"
    OCEAN = "ocean"
    DIALOGUE = "dialogue"
    SAFETY = "safety"
    ROUTER = "router"
    EVALUATION = "evaluation"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="allow")
    evidence_id: str
    source: str
    text: str
    trust: str = "untrusted"
    timestamp: str | None = None
    relevance: float | None = None


class AgentInput(BaseModel):
    """Narrow prompt-facing view; store candidates and graph state are excluded."""
    model_config = ConfigDict(extra="forbid")
    request_id: str
    user_id: str = ""
    message: str
    recent_history: str = ""
    emotion: str = "unknown"
    perception: dict[str, Any] = Field(default_factory=dict)
    safety_status: str = "not_assessed"
    selected_evidence: list[Evidence] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    reasoning_config: dict[str, str] = Field(default_factory=dict)
    context_budget_tokens: int = 0


class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: AgentName
    status: str = "ok"
    content: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    structured: dict[str, Any] = Field(default_factory=dict)
    fallback_used: bool = False


class AgentCapability(BaseModel):
    agent: AgentName
    version: str = "1"
    input_fields: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    requires_model: bool = False
    sensitive_data: tuple[str, ...] = ()
