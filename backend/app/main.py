"""FastAPI entry point for EcoSage AI – Beyond the Canopy."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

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

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
)
origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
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

