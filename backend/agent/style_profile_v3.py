"""User-supplied, revocable style preferences; never inferred from dialogue."""
from __future__ import annotations

import json
from collections.abc import Mapping

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")
COMMUNICATION_PREFERENCES = {
    "verbosity": frozenset({"brief", "balanced", "detailed"}),
    "format": frozenset({"prose", "steps", "flexible"}),
    "follow_up_questions": frozenset({"avoid", "one", "open"}),
    "tone": frozenset({"warm", "direct", "neutral"}),
}


def normalize_traits(values):
    if not isinstance(values, Mapping):
        return {}
    return {key: value for key, value in values.items()
            if key in TRAITS and type(value) in (int, float) and 0 <= value <= 1}


def normalize_communication_preferences(values):
    if not isinstance(values, Mapping):
        return {}
    return {key: value for key, value in values.items()
            if key in COMMUNICATION_PREFERENCES and type(value) is str
            and value in COMMUNICATION_PREFERENCES[key]}


def style_profile_is_eligible(profile):
    if (not isinstance(profile, Mapping) or profile.get("source") != "user_provided"
            or profile.get("consent") is not True):
        return False
    return bool(normalize_traits(profile.get("traits"))
                or normalize_communication_preferences(profile.get("preferences")))


def build_style_guidance(traits):
    """Render user-supplied numeric traits as cautious, non-diagnostic hints."""
    guidance = []
    for trait, value in normalize_traits(traits).items():
        if trait == "conscientiousness" and value >= .7:
            guidance.append("prefers clear steps when planning")
        elif trait == "conscientiousness" and value <= .3:
            guidance.append("prefers flexible, low-pressure plans")
        elif trait == "openness" and value >= .7:
            guidance.append("may appreciate exploring more than one perspective")
        elif trait == "openness" and value <= .3:
            guidance.append("may appreciate concrete, practical options")
        elif trait == "extraversion" and value >= .7:
            guidance.append("may appreciate a conversational follow-up")
        elif trait == "extraversion" and value <= .3:
            guidance.append("may prefer a measured reply without many questions")
        elif trait == "agreeableness" and value >= .7:
            guidance.append("may appreciate a warm, collaborative tone")
        elif trait == "agreeableness" and value <= .3:
            guidance.append("may prefer concise directness")
        elif trait == "neuroticism" and value >= .7:
            guidance.append("may appreciate gentle reassurance when discussing uncertainty")
        elif trait == "neuroticism" and value <= .3:
            guidance.append("may prefer a matter-of-fact tone")
    return "; ".join(guidance)


def get_style_profile(memory, user_id):
    with memory.driver.session() as session:
        row = session.run("""MATCH (u:User {id:$user_id})
            RETURN u.style_consent AS consent, u.style_traits_json AS traits,
                   u.style_preferences_json AS preferences""", user_id=user_id).single()
    if not row or row["consent"] is not True:
        return {}
    try:
        traits = normalize_traits(json.loads(row["traits"] or "{}"))
        preferences = normalize_communication_preferences(json.loads(row["preferences"] or "{}"))
    except (TypeError, ValueError):
        return {}
    if not traits and not preferences:
        return {}
    return {"source": "user_provided", "consent": True,
            "traits": traits, "preferences": preferences}


def set_style_profile(memory, user_id, traits, consent, preferences=None):
    safe_traits = normalize_traits(traits)
    safe_preferences = normalize_communication_preferences(preferences)
    if type(consent) is not bool:
        raise ValueError("Style consent must be a boolean")
    with memory.driver.session() as session:
        if consent:
            if not safe_traits and not safe_preferences:
                raise ValueError("Provide at least one supported style value")
            session.run("""MERGE (u:User {id:$user_id})
                SET u.style_consent=true, u.style_traits_json=$traits,
                    u.style_preferences_json=$preferences""", user_id=user_id,
                    traits=json.dumps(safe_traits), preferences=json.dumps(safe_preferences)).consume()
        else:
            session.run("""MATCH (u:User {id:$user_id})
                REMOVE u.style_consent, u.style_traits_json, u.style_preferences_json""",
                user_id=user_id).consume()
