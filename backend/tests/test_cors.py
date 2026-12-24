"""Tests for CORS origin parsing, preflight OPTIONS handling, and deployed Netlify access."""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

import backend.app.main as app_main
import backend.main as root_main

NETLIFY_ORIGIN = "https://ecosage-ai-beyond-the-canopy.netlify.app"


@pytest.mark.parametrize(
    "raw_value",
    [
        None,
        "",
        "   ",
        NETLIFY_ORIGIN,
        f"{NETLIFY_ORIGIN}/",
        f'"{NETLIFY_ORIGIN}/"',
        f"'{NETLIFY_ORIGIN}'",
        f"CORS_ORIGINS={NETLIFY_ORIGIN}/",
        "HTTPS://ECOSAGE-AI-BEYOND-THE-CANOPY.NETLIFY.APP/",
        f"https://example.com, {NETLIFY_ORIGIN}/ ,",
    ],
)
def test_parse_cors_origins_normalizes_and_includes_netlify(raw_value):
    parsed = app_main.parse_cors_origins(raw_value)
    assert NETLIFY_ORIGIN in parsed
    assert "http://localhost:5173" in parsed
    assert all(not o.endswith("/") for o in parsed if o != "*")
    assert parsed == root_main.parse_cors_origins(raw_value)


def test_parse_cors_origins_wildcard():
    parsed = app_main.parse_cors_origins("*")
    assert parsed == ["*"]


def test_preflight_options_and_get_health_allow_netlify(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", f'"{NETLIFY_ORIGIN}/"')
    mod = importlib.reload(app_main)
    try:
        with TestClient(mod.app) as client:
            # OPTIONS preflight for multipart POST /api/audio/analyze
            preflight = client.options(
                "/api/audio/analyze",
                headers={
                    "Origin": NETLIFY_ORIGIN,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert preflight.status_code == 200, preflight.text
            assert preflight.headers.get("access-control-allow-origin") == NETLIFY_ORIGIN
            assert preflight.headers.get("access-control-allow-credentials") == "true"

            # Actual GET /api/health with Origin header
            health = client.get("/api/health", headers={"Origin": NETLIFY_ORIGIN})
            assert health.status_code == 200
            assert health.headers.get("access-control-allow-origin") == NETLIFY_ORIGIN
            assert health.headers.get("access-control-allow-credentials") == "true"

            # Unknown origin must still be rejected
            bad = client.options(
                "/api/audio/analyze",
                headers={
                    "Origin": "https://untrusted.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert bad.status_code == 400
    finally:
        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        importlib.reload(app_main)
