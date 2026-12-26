"""Luna API entry point. Run from backend with uvicorn soulmate_runtime.app:app."""
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=False)

from api import profile, voice_monitor, reflections
from core.auth import AuthenticationMiddleware, configured_origins, router as auth_router
from core.dependencies import get_system as legacy_dependency
from . import chat, companion_control
from .system import get_system


@asynccontextmanager
async def lifespan(app):
    system = get_system()
    try: yield
    finally:
        system.close()
        get_system.cache_clear()


app = FastAPI(title='SoulMate Luna Research API', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=configured_origins(), allow_credentials=True,
                   allow_methods=['*'], allow_headers=['*'])
app.add_middleware(AuthenticationMiddleware)
app.dependency_overrides[legacy_dependency] = get_system
for router in (auth_router, chat.router, profile.router, voice_monitor.router, reflections.router, companion_control.router):
    app.include_router(router)
