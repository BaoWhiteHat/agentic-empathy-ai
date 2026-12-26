"""Local research authentication boundary. Configure independent high-entropy tokens.

Not a hosted identity provider: sessions expire on token rotation, no account
recovery, rate limiting, TLS termination or production deployment is supplied.
"""
from __future__ import annotations
import hmac
import json
import os
import re
from http.cookies import SimpleCookie
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel
from starlette.responses import JSONResponse

COOKIE = "soulmate_session"
router = APIRouter(prefix="/auth")

def accounts():
    try:
        value = json.loads(os.getenv("SOULMATE_AUTH_TOKENS", "{}"))
        if not isinstance(value, dict): return {}
        return {str(k):v for k,v in value.items() if isinstance(k,str) and re.fullmatch(r"[A-Za-z0-9._-]{1,80}",k) and isinstance(v,str) and len(v)>=32}
    except (ValueError, TypeError): return {}

def principal_for(token):
    if not token: return None
    matches=[user for user, secret in accounts().items() if hmac.compare_digest(secret, token)]
    # Duplicate credentials must never authenticate two users.
    return matches[0] if len(matches)==1 else None

def configured_origins():
    origins = os.getenv("SOULMATE_ALLOWED_ORIGINS", "http://localhost:3000")
    return [origin.strip() for origin in origins.split(",") if origin.strip()]


def allowed_origin(origin):
    return origin in configured_origins()

class Login(BaseModel):
    user_id: str
    token: str

@router.post("/login")
async def login(payload: Login, request: Request, response: Response):
    if not allowed_origin(request.headers.get("origin")): raise HTTPException(403, "Origin not allowed")
    principal=principal_for(payload.token)
    if principal is None or not hmac.compare_digest(principal,payload.user_id): raise HTTPException(401, "Invalid credentials")
    response.set_cookie(COOKIE,payload.token,httponly=True,samesite="strict",secure=os.getenv("SOULMATE_COOKIE_SECURE", "false").lower()=="true",max_age=28800,path="/")
    return {"user_id":principal}

@router.get("/me")
async def me(request: Request):
    principal = principal_for(request.cookies.get(COOKIE, ""))
    if principal is None: raise HTTPException(401, "Unauthorized")
    return {"user_id":principal}

@router.post("/logout")
async def logout(request: Request, response: Response):
    if not allowed_origin(request.headers.get("origin")): raise HTTPException(403,"Origin not allowed")
    response.delete_cookie(COOKIE,path="/")
    return {"ok":True}

def owned_path(path):
    parts=path.strip("/").split("/")
    if len(parts)>=3 and parts[:2] in (["ws","chat"],["ws","voice-monitor"],["api","ocean"],["api","style"],["api","memory-ranking"],["api","reflections"],["api","voice-monitor"],["profile","ocean"]): return parts[2]
    if len(parts)>=4 and parts[:3]==["api","v1","profile"]: return parts[3]
    return None

class AuthenticationMiddleware:
    def __init__(self, app): self.app=app
    async def __call__(self,scope,receive,send):
        if scope["type"] not in ("http","websocket"):
            return await self.app(scope,receive,send)
        path=scope.get("path","")
        if not (path.startswith("/api/") or path.startswith("/profile/") or path.startswith("/ws/")):
            return await self.app(scope,receive,send)
        headers={k.lower():v for k,v in scope.get("headers",[])}
        bearer=headers.get(b"authorization",b"").decode("latin1")
        bearer_token=bearer[7:] if bearer.lower().startswith("bearer ") else ""
        cookie=SimpleCookie()
        try: cookie.load(headers.get(b"cookie",b"").decode("latin1"))
        except Exception: pass
        token=bearer_token or (cookie[COOKIE].value if COOKIE in cookie else "")
        principal=principal_for(token)
        origin=headers.get(b"origin",b"").decode("latin1")
        unsafe=scope["type"]=="websocket" or scope.get("method") not in ("GET","HEAD","OPTIONS")
        if scope.get("method")=="OPTIONS": return await self.app(scope,receive,send)
        # Cookie-authenticated mutations and websockets require a trusted Origin.
        origin_bad=not bearer_token and unsafe and not allowed_origin(origin)
        owner=owned_path(path)
        status=401 if principal is None else (403 if origin_bad or (owner is not None and owner!=principal) else 0)
        if status:
            if scope["type"]=="websocket": return await send({"type":"websocket.close","code":1008})
            return await JSONResponse({"detail":"Unauthorized" if status==401 else "Forbidden"},status_code=status)(scope,receive,send)
        scope.setdefault("state",{})["principal"]=principal
        return await self.app(scope,receive,send)
