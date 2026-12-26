"""Consent-aware, explicit-first communication-style selection."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from agent.style_profile_v3 import (build_style_guidance, normalize_communication_preferences,
                                    normalize_traits, style_profile_is_eligible)


@dataclass(frozen=True)
class StyleSelection:
    used: bool
    source: str
    guidance: str
    reason: str

    def as_dict(self):
        return asdict(self)


class OCEANHarness:
    """Use direct user choices first and self-reported OCEAN only as fallback.

    This component performs no model call. It never infers preferences from
    dialogue and emits only compact, allowlisted style instructions.
    """

    DIRECT_STYLE_REQUEST = re.compile(
        r"\b(?:brief|concise|short(?:er)?|detailed|step.by.step|numbered steps|"
        r"no questions?|avoid questions?|without (?:asking|questions)|one question|"
        r"warm|gentle|direct|formal|casual|less advice|more listening|just listen|"
        r"use bullet points|no bullet points|plain language)\b", re.I)
    STYLE_TASK = re.compile(
        r"\b(?:plan|planning|decide|decision|suggest|advice|options|think through|"
        r"help me|what should|how can i|figure out|brainstorm|organize|prioritize|"
        r"explain|recommend|write|draft)\b", re.I)
    TRAIT_THRESHOLD = 0.20

    def __init__(self, *, allow_ocean_fallback: bool = False):
        self.allow_ocean_fallback = bool(allow_ocean_fallback)

    @staticmethod
    def eligible(profile) -> bool:
        return style_profile_is_eligible(profile)

    @staticmethod
    def render_explicit(preferences: dict) -> str:
        values = normalize_communication_preferences(preferences)
        instructions = []
        if values.get("verbosity") == "brief":
            instructions.append("Keep replies concise and focused.")
        elif values.get("verbosity") == "detailed":
            instructions.append("Include useful detail when it helps answer the request.")
        elif values.get("verbosity") == "balanced":
            instructions.append("Use a moderate amount of detail.")
        if values.get("format") == "prose":
            instructions.append("Prefer short paragraphs over lists.")
        elif values.get("format") == "steps":
            instructions.append("Use numbered steps for plans and instructions.")
        if values.get("follow_up_questions") == "avoid":
            instructions.append("Avoid follow-up questions unless one is needed to answer.")
        elif values.get("follow_up_questions") == "one":
            instructions.append("Ask at most one useful follow-up question.")
        elif values.get("follow_up_questions") == "open":
            instructions.append("A conversational follow-up is welcome when useful.")
        if values.get("tone") == "warm":
            instructions.append("Use a warm, collaborative tone.")
        elif values.get("tone") == "direct":
            instructions.append("Use a direct, practical tone.")
        elif values.get("tone") == "neutral":
            instructions.append("Keep the tone neutral and factual.")
        return " ".join(instructions)

    def select(self, query: str, profile: dict | None) -> StyleSelection:
        if not self.eligible(profile):
            return StyleSelection(False, "none", "none", "profile missing, invalid, or not consented")
        if self.DIRECT_STYLE_REQUEST.search(query or ""):
            return StyleSelection(False, "current_request", "none", "current request takes precedence")

        preferences = normalize_communication_preferences(profile.get("preferences"))
        if preferences:
            guidance = self.render_explicit(preferences)
            return StyleSelection(bool(guidance), "explicit_preference", guidance,
                                  "compact, allowlisted user preference")

        if not self.allow_ocean_fallback:
            return StyleSelection(False, "none", "none",
                                  "OCEAN fallback is disabled; no explicit preference is available")

        traits = normalize_traits(profile.get("traits"))
        if (traits and self.STYLE_TASK.search(query or "")
                and any(abs(value - 0.5) >= self.TRAIT_THRESHOLD for value in traits.values())):
            guidance = build_style_guidance(traits)
            if guidance:
                return StyleSelection(True, "user_supplied_ocean_fallback", guidance,
                                      "self-reported style signal used only when no explicit preference applies")
        return StyleSelection(False, "none", "none", "no explicit preference or relevant OCEAN cue")
