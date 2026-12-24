"""Tests for ENABLE_HF_AUDIO_MODEL environment variable handling and /api/health reflection."""
from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

import ai.audio.classifier as audio_classifier
import ai.config as ai_config
from backend.app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("val", ["false", "FALSE", " false ", '"false"', "'false'", "0", "no", "off"])
def test_enable_hf_audio_model_false_disables_ast_and_health(client, monkeypatch, val):
    monkeypatch.setenv("ENABLE_HF_AUDIO_MODEL", val)
    assert ai_config.is_hf_audio_model_enabled() is False

    # /api/health must dynamically reflect enabled=False
    resp = client.get("/api/health")
    assert resp.status_code == 200
    audio_status = resp.json()["models"]["audio"]
    assert audio_status["enabled"] is False
    assert audio_status["model_name"] == ai_config.AUDIO_MODEL_NAME

    # Reset singleton state safely for isolated load check
    orig_model, orig_ext, orig_err, orig_att = (
        audio_classifier._AST_MODEL,
        audio_classifier._AST_EXTRACTOR,
        audio_classifier._AST_LOAD_ERROR,
        audio_classifier._AST_ATTEMPTED,
    )
    try:
        audio_classifier._AST_MODEL = None
        audio_classifier._AST_EXTRACTOR = None
        audio_classifier._AST_LOAD_ERROR = None
        audio_classifier._AST_ATTEMPTED = False

        # classify_audio must fall back to acoustic heuristic WITHOUT touching transformers
        with patch("builtins.__import__", wraps=__import__) as mock_imp:
            res = audio_classifier.classify_audio(
                waveform_raw=np.zeros(16000, dtype=np.float32),
                sample_rate=16000,
                bioacoustic_heuristic={"signal_type": "Structured Bio-Acoustic Candidate", "bio_score": 0.72, "noise_score": 0.28},
                is_silent=False,
            )
            imported_names = [call.args[0] for call in mock_imp.call_args_list if call.args]
            assert "transformers" not in imported_names

        assert res["is_fallback"] is True
        assert res["model_status"] == "fallback_heuristic_only"
        assert "disabled" in res["limitation_note"].lower()
        # _AST_ATTEMPTED must remain False so flipping env back to true still works
        assert audio_classifier._AST_ATTEMPTED is False
    finally:
        audio_classifier._AST_MODEL = orig_model
        audio_classifier._AST_EXTRACTOR = orig_ext
        audio_classifier._AST_LOAD_ERROR = orig_err
        audio_classifier._AST_ATTEMPTED = orig_att


@pytest.mark.parametrize("val", ["true", "TRUE", " true ", '"true"', "1", "yes", "on"])
def test_enable_hf_audio_model_true_enables_ast_in_health(client, monkeypatch, val):
    monkeypatch.setenv("ENABLE_HF_AUDIO_MODEL", val)
    assert ai_config.is_hf_audio_model_enabled() is True

    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["models"]["audio"]["enabled"] is True


def test_enable_hf_audio_model_unset_defaults_true(client, monkeypatch):
    monkeypatch.delenv("ENABLE_HF_AUDIO_MODEL", raising=False)
    assert ai_config.is_hf_audio_model_enabled() is True

    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["models"]["audio"]["enabled"] is True


def test_env_precedence_host_env_beats_dotenv(tmp_path: Path, monkeypatch):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("ENABLE_HF_AUDIO_MODEL=true\n", encoding="utf-8")

    # When host/Render env sets false, load_dotenv(override=False) MUST NOT overwrite it
    monkeypatch.setenv("ENABLE_HF_AUDIO_MODEL", "false")
    load_dotenv(dotenv_file, override=False)
    assert ai_config.is_hf_audio_model_enabled() is False

    # When host env is unset (local dev), local .env setting MUST be respected
    dotenv_file.write_text("ENABLE_HF_AUDIO_MODEL=false\n", encoding="utf-8")
    monkeypatch.delenv("ENABLE_HF_AUDIO_MODEL", raising=False)
    load_dotenv(dotenv_file, override=False)
    assert ai_config.is_hf_audio_model_enabled() is False


def test_module_reload_reflects_env(monkeypatch):
    monkeypatch.setenv("ENABLE_HF_AUDIO_MODEL", "false")
    reloaded = importlib.reload(ai_config)
    assert reloaded.ENABLE_HF_AUDIO_MODEL is False

    monkeypatch.setenv("ENABLE_HF_AUDIO_MODEL", "true")
    reloaded = importlib.reload(ai_config)
    assert reloaded.ENABLE_HF_AUDIO_MODEL is True
