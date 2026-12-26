import asyncio
from fastapi import APIRouter, Depends
from core.dependencies import get_system
from core.engine import AgenticEmpathySystem

router = APIRouter()

@router.get("/api/v1/profile/{user_id}")
async def get_radar_data(user_id: str, system: AgenticEmpathySystem = Depends(get_system)):
    if system and system.memory and system.memory.driver:
        profile = await asyncio.to_thread(system.memory.get_user_profile, user_id)
        return {"user_id": user_id, "traits": profile}
    return {"error": "Memory DB chưa sẵn sàng"}

# Ví dụ API trả về điểm OCEAN từ Neo4j
@router.get("/profile/ocean/{user_id}")
async def get_ocean_scores(user_id: str, system = Depends(get_system)):
    try:
        # Lấy chỉ số từ bộ nhớ đồ thị
        scores = system.memory.get_user_profile(user_id)
        return scores
        # API phải trả về JSON dạng:
        # {"openness": 0.52, "conscientiousness": 0.5, "extraversion": 0.47, "agreeableness": 0.51, "neuroticism": 0.51}
    except Exception:
        return {"error": "Profile unavailable"}


# OCEAN scores + narrative reflection in one payload (consumed by the Insights/Today screens).
@router.get("/api/ocean/{user_id}")
async def get_ocean_profile(user_id: str, system: AgenticEmpathySystem = Depends(get_system)):
    default = {
        "openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.5,
        "agreeableness": 0.5, "neuroticism": 0.5, "narrative": "",
    }
    if not (system and system.memory and system.memory.driver):
        return default
    try:
        scores = await asyncio.to_thread(system.memory.get_user_profile, user_id)
        narrative = await asyncio.to_thread(system.memory.get_narrative_profile, user_id)
        # reflect_on_history() only runs after ~10 turns; until then surface an empty
        # string so the frontend can show its "not enough conversations yet" state.
        if not narrative or narrative.strip() == "No narrative yet.":
            narrative = ""
        return {**scores, "narrative": narrative}
    except Exception:
        return {**default, "error": "Profile unavailable"}

# Separate, explicit opt-in style inputs; never expose inferred OCEAN as validated personality.
from pydantic import BaseModel, Field
from typing import Optional
from fastapi import HTTPException
from agent.style_profile_v3 import get_style_profile, set_style_profile
from agent.memory_ranking_consent_v3 import get_remote_ranking_permission, set_remote_ranking_permission

class MemoryRankingPermission(BaseModel):
    consent: bool = Field(strict=True)

@router.get("/api/memory-ranking/{user_id}")
async def get_memory_ranking_permission(user_id: str, system: AgenticEmpathySystem = Depends(get_system)):
    if not system.memory or not system.memory.driver: raise HTTPException(503, "Memory unavailable")
    consent = await asyncio.to_thread(get_remote_ranking_permission, system.memory, user_id)
    return {"consent": consent}

@router.put("/api/memory-ranking/{user_id}")
async def put_memory_ranking_permission(user_id: str, payload: MemoryRankingPermission,
                                        system: AgenticEmpathySystem = Depends(get_system)):
    """Opt in to sending conversation passages to the external ranking provider.

    Revocation stops subsequent remote ranking requests. Existing provider requests
    and provider-side retention are governed by the provider's terms.
    """
    if not system.memory or not system.memory.driver: raise HTTPException(503, "Memory unavailable")
    await asyncio.to_thread(set_remote_ranking_permission, system.memory, user_id, payload.consent)
    return {"consent": payload.consent}

class StyleProfileUpdate(BaseModel):
    consent: bool = Field(strict=True)
    openness: Optional[float] = Field(default=None, ge=0, le=1)
    conscientiousness: Optional[float] = Field(default=None, ge=0, le=1)
    extraversion: Optional[float] = Field(default=None, ge=0, le=1)
    agreeableness: Optional[float] = Field(default=None, ge=0, le=1)
    neuroticism: Optional[float] = Field(default=None, ge=0, le=1)
    preferences: dict[str, str] = Field(default_factory=dict)

@router.get("/api/style/{user_id}")
async def get_style(user_id: str, system: AgenticEmpathySystem = Depends(get_system)):
    if not system.memory or not system.memory.driver: raise HTTPException(503, "Memory unavailable")
    return await asyncio.to_thread(get_style_profile, system.memory, user_id)

@router.put("/api/style/{user_id}")
async def put_style(user_id: str, payload: StyleProfileUpdate, system: AgenticEmpathySystem = Depends(get_system)):
    if not system.memory or not system.memory.driver: raise HTTPException(503, "Memory unavailable")
    values=payload.model_dump(exclude={"consent", "preferences"}, exclude_none=True)
    preferences=payload.preferences
    if payload.consent and not values and not preferences:
        raise HTTPException(422, "Provide at least one supported trait or communication preference")
    await asyncio.to_thread(set_style_profile, system.memory, user_id, values,
                            payload.consent, preferences)
    return {"consent":payload.consent}
