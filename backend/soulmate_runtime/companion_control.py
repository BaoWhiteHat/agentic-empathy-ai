"""Start and stop the local voice companion for an authenticated account."""

import os
import subprocess
import sys

from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel


class StartRequest(BaseModel):
    user_id: str

router = APIRouter()

# Module-level handle to the running companion subprocess (None when offline).
_process: subprocess.Popen | None = None
_process_user: str | None = None

# voice_companion.py lives in backend/ (one level up from backend/api/).
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT = os.path.join(_BACKEND_DIR, "soulmate_voice.py")


def _is_running() -> bool:
    """True only if the subprocess exists and hasn't exited on its own.

    poll() returns None while the process is alive and the exit code once it
    has terminated (e.g. serial disconnect). When it has died, clear the
    handle so a fresh start can spawn a new one.
    """
    global _process
    if _process is None:
        return False
    if _process.poll() is not None:
        _process = None
        return False
    return True


@router.get("/api/companion/status")
async def companion_status(request: Request):
    return {"running": _is_running() and _process_user == request.state.principal}


@router.post("/api/companion/start")
async def companion_start(request: Request, body: StartRequest):
    if body.user_id != request.state.principal:
        raise HTTPException(status_code=403, detail="Forbidden")
    global _process, _process_user
    if _is_running():
        if _process_user != request.state.principal:
            raise HTTPException(status_code=409, detail="Companion is owned by another account")
        return {"ok": True}
    # Reuse this process environment and bind the device session to the caller.
    _process_user = request.state.principal
    _process = subprocess.Popen(
        [sys.executable, _SCRIPT],
        cwd=_BACKEND_DIR,
        env={**os.environ, "USE_ESP32": "True", "COMPANION_USER_ID": body.user_id},
    )
    return {"ok": True}


@router.post("/api/companion/stop")
async def companion_stop(request: Request):
    global _process, _process_user
    if _process is not None and _process_user == request.state.principal:
        if _process.poll() is None:
            _process.terminate()
        _process = None
        _process_user = None
    return {"ok": True}
