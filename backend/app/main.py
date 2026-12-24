"""FastAPI entry point for EcoSage AI – Beyond the Canopy."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Load local .env BEFORE importing app/ai modules, without overriding host/Render env vars
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)
except Exception:
    pass

from backend.app.database.db import init_db
from backend.app.routes.api import router as api_router
from backend.app.utils.file_utils import UPLOAD_ROOT
from ghost.services.router import router as ghost_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="EcoSage AI – Beyond the Canopy",
    description="Multimodal AI for Biodiversity Discovery and Unknown Species Recognition (Ooty Hacks 2026 Mission 02).",
    version="1.0.0",
    lifespan=lifespan,
)

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://ecosage-ai-beyond-the-canopy.netlify.app",
]


def parse_cors_origins(raw_value: Optional[str]) -> List[str]:
    """Parse and normalize CORS origins from CORS_ORIGINS env var.

    Handles surrounding quotes, trailing slashes, accidental 'CORS_ORIGINS=' prefix,
    extra whitespace, uppercase scheme/host, and duplicates while preserving defaults.
    """
    origins: List[str] = []
    if raw_value:
        cleaned_raw = raw_value.strip()
        if cleaned_raw.upper().startswith("CORS_ORIGINS="):
            cleaned_raw = cleaned_raw.split("=", 1)[1].strip()
        cleaned_raw = cleaned_raw.strip().strip('"').strip("'")
        for item in cleaned_raw.split(","):
            origin = item.strip().strip('"').strip("'").rstrip("/").strip()
            if not origin:
                continue
            if origin == "*":
                if "*" not in origins:
                    origins.append("*")
                continue
            if origin.lower().startswith(("http://", "https://")):
                origin = origin.lower()
            if origin not in origins:
                origins.append(origin)

    if "*" not in origins:
        for default_origin in DEFAULT_CORS_ORIGINS:
            if default_origin not in origins:
                origins.append(default_origin)
    return origins


origins = parse_cors_origins(os.getenv("CORS_ORIGINS"))
cors_allow_all = "*" in origins
logger.info("Configured CORS origins: %s", origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if cors_allow_all else origins,
    allow_credentials=not cors_allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve safely stored uploads for preview/playback in the frontend
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_ROOT)), name="uploads")

app.include_router(api_router)
app.include_router(ghost_router)


@app.get("/")
def root():
    return {
        "name": "EcoSage AI – Beyond the Canopy",
        "docs": "/docs",
        "health": "/api/health",
    }

