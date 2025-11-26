from __future__ import annotations

import logging
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging_config import setup_logging  # noqa: F401
from app.routes import llm_routes, media_routes, search_routes, transcription_routes

logger = logging.getLogger(__name__)
settings = get_settings()

EXEMPT_PATHS: List[str] = ["/docs", "/redoc", "/openapi.json"]


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="Recall MAX – Local LLM + Coding + Writing + SD1.5 + Whisper",
)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    # Allow docs without API key
    if request.url.path in EXEMPT_PATHS:
        return await call_next(request)

    if settings.api_key and settings.api_key != "CHANGE_ME":
        api_key = request.headers.get("X-API-Key")
        if api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    response = await call_next(request)
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(llm_routes.router)
app.include_router(media_routes.router)
app.include_router(search_routes.router)
app.include_router(transcription_routes.router)


@app.get("/", tags=["health"])
async def root():
    return {"status": "ok", "name": "Recall MAX", "version": settings.api_version}
