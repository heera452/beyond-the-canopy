"""Automated regression tests for the three EcoSage AI backend bug fixes:
1. Read-only GET /api/discoveries vs explicit POST /api/discoveries/recompute.
2. Preserved fields (is_fallback, detected_animal, detected_sound, model_status) in POST /api/multimodal/fuse.
3. SHA-256 duplicate media upload detection for audio and image endpoints.

Uses an isolated temporary SQLite database so backend/ecosage.db is never modified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ai.multimodal.fusion import fuse_evidence
from backend.app.database.db import Base, get_db
from backend.app.main import app
from backend.app.models.models import Observation
from backend.app.utils.file_utils import compute_bytes_sha256


@pytest.fixture()
def isolated_env(tmp_path: Path):
    db_file = tmp_path / "test_ecosage.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client, TestingSession, tmp_path
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _seed_unfamiliar_images(SessionCls) -> list[int]:
    ids = []
    with SessionCls() as db:
        vectors = [
            [0.10, 0.10, 0.10, 0.10],
            [0.11, 0.09, 0.12, 0.10],
            [5.00, 5.00, 5.00, 5.00],
            [5.05, 4.95, 5.02, 4.98],
            [-4.00, 3.00, -2.00, 1.00],
        ]
        for idx, vec in enumerate(vectors, start=1):
            obs = Observation(
                observation_type="image",
                file_path=f"test://img_{idx}.png",
                original_filename=f"img_{idx}.png",
                predicted_species=f"species_{idx}",
                predicted_category="wildlife",
                confidence=0.25,
                classification_status="Potentially Unknown",
                novelty_score=0.78,
                anomaly_score=0.65,
                cluster_id="ORIGINAL",
                model_used="test-model",
                model_status="pretrained_loaded",
                is_sample_data=False,
                feature_vector_json=json.dumps(vec),
                analysis_details_json=json.dumps({"is_fallback": False}),
            )
            db.add(obs)
            db.flush()
            ids.append(obs.id)
        db.commit()
    return ids


# ---------------------------------------------------------------------------
# 1. GET /api/discoveries must be strictly read-only; POST recomputes/persists
# ---------------------------------------------------------------------------

def test_get_discoveries_is_read_only_and_post_persists(isolated_env):
    client, SessionCls, _ = isolated_env
    obs_ids = _seed_unfamiliar_images(SessionCls)

    # Repeated GET calls with dbscan and kmeans must NEVER alter DB cluster_id
    for method in ("dbscan", "kmeans", "dbscan", "kmeans"):
        r = client.get(f"/api/discoveries?method={method}")
        assert r.status_code == 200
        payload = r.json()
        assert payload["persisted"] is False
        assert payload["total_unfamiliar"] == 5
        assert all(o["persisted_cluster_id"] == "ORIGINAL" for o in payload["observations"])

        with SessionCls() as db:
            stored = [db.get(Observation, oid).cluster_id for oid in obs_ids]
            assert stored == ["ORIGINAL"] * 5, f"GET mutated DB for method={method}: {stored}"

    # Verify kmeans preview actually computed real K-Means assignments in memory
    preview_km = client.get("/api/discoveries?method=kmeans").json()
    assert "K-Means" in preview_km["cluster_method_image"]
    assert all(o["cluster_id"] != "ORIGINAL" for o in preview_km["observations"])

    # Now call explicit POST /api/discoveries/recompute?method=kmeans
    r_post = client.post("/api/discoveries/recompute?method=kmeans")
    assert r_post.status_code == 200
    post_payload = r_post.json()
    assert post_payload["persisted"] is True
    assert "K-Means" in post_payload["cluster_method_image"]

    with SessionCls() as db:
        stored_after = [db.get(Observation, oid).cluster_id for oid in obs_ids]
        assert all(cid and cid.startswith("CLU-V") for cid in stored_after)
        assert all(cid != "ORIGINAL" for cid in stored_after)

    # A subsequent GET ?method=dbscan must still leave persisted K-Means IDs untouched
    snapshot = list(stored_after)
    r_get_db = client.get("/api/discoveries?method=dbscan")
    assert r_get_db.status_code == 200
    assert r_get_db.json()["persisted"] is False
    with SessionCls() as db:
        stored_final = [db.get(Observation, oid).cluster_id for oid in obs_ids]
        assert stored_final == snapshot


# ---------------------------------------------------------------------------
# 2. POST /api/multimodal/fuse preserves fallback, animal, sound, model_status
# ---------------------------------------------------------------------------

def test_multimodal_fuse_preserves_fields_and_safeguards(isolated_env):
    client, SessionCls, _ = isolated_env

    with SessionCls() as db:
        a_real = Observation(
            observation_type="audio",
            file_path="test://owl.wav",
            original_filename="owl.wav",
            predicted_species="Forest vocalization",
            predicted_category="biological",
            confidence=0.80,
            classification_status="Known Species",
            model_used="AST",
            model_status="pretrained_loaded",
            is_sample_data=False,
            analysis_details_json=json.dumps({
                "is_fallback": False,
                "detected_animal": "Owl",
                "detected_sound": "Hoot",
            }),
        )
        v_real = Observation(
            observation_type="image",
            file_path="test://owl.jpg",
            original_filename="owl.jpg",
            predicted_species="great grey owl",
            predicted_category="bird",
            confidence=0.75,
            classification_status="Known Species",
            model_used="ResNet-50",
            model_status="pretrained_loaded",
            is_sample_data=False,
            analysis_details_json=json.dumps({
                "is_fallback": False,
                "detected_animal": "great grey owl",
            }),
        )
        a_fb = Observation(
            observation_type="audio",
            file_path="test://fb.wav",
            original_filename="fb.wav",
            predicted_species="Owl heuristic candidate",
            predicted_category="biological",
            confidence=0.40,
            classification_status="Potentially Unknown",
            model_used="Librosa Fallback",
            model_status="fallback_heuristic_only",
            is_sample_data=False,
            analysis_details_json=json.dumps({
                "is_fallback": True,
                "detected_animal": None,
                "detected_sound": "Structured Bio-Acoustic Candidate",
            }),
        )
        v_sample = Observation(
            observation_type="image",
            file_path="sample://image/demo",
            original_filename="demo.jpg",
            predicted_species="owl",
            predicted_category="bird",
            confidence=0.85,
            classification_status="Known Species",
            model_used="SAMPLE DATA",
            model_status="sample_data",
            is_sample_data=True,
            analysis_details_json=json.dumps({"is_sample_data": True}),
        )
        db.add_all([a_real, v_real, a_fb, v_sample])
        db.commit()
        ids = (a_real.id, v_real.id, a_fb.id, v_sample.id)

    a_id, v_id, a_fb_id, v_sample_id = ids

    # Unpaired must NOT fuse
    r_unpaired = client.post(
        "/api/multimodal/fuse",
        json={"audio_observation_id": a_id, "image_observation_id": v_id, "explicitly_paired": False},
    )
    assert r_unpaired.status_code == 200
    u = r_unpaired.json()
    assert u["agreement_status"] == "unverified_pairing"
    assert u["audio_evidence"]["detected_animal"] == "Owl"
    assert u["audio_evidence"]["detected_sound"] == "Hoot"
    assert u["audio_evidence"]["model_status"] == "pretrained_loaded"
    assert u["audio_evidence"]["is_fallback"] is False
    assert u["image_evidence"]["detected_animal"] == "great grey owl"

    # Paired pretrained with matching detected_animal ("Owl" vs "great grey owl") -> strong_agreement
    r_paired = client.post(
        "/api/multimodal/fuse",
        json={"audio_observation_id": a_id, "image_observation_id": v_id, "explicitly_paired": True},
    )
    assert r_paired.status_code == 200
    p = r_paired.json()
    assert p["agreement_status"] == "strong_agreement"
    assert "Hoot" in p["explanation"]

    # Paired with fallback audio MUST report insufficient_evidence even though "owl" overlaps
    r_fb = client.post(
        "/api/multimodal/fuse",
        json={"audio_observation_id": a_fb_id, "image_observation_id": v_id, "explicitly_paired": True},
    )
    assert r_fb.status_code == 200
    fb = r_fb.json()
    assert fb["agreement_status"] == "insufficient_evidence"
    assert fb["audio_evidence"]["is_fallback"] is True
    assert fb["audio_evidence"]["model_status"] == "fallback_heuristic_only"
    assert fb["audio_evidence"]["detected_sound"] == "Structured Bio-Acoustic Candidate"

    # Paired with sample image MUST also be treated as fallback/insufficient_evidence
    r_samp = client.post(
        "/api/multimodal/fuse",
        json={"audio_observation_id": a_id, "image_observation_id": v_sample_id, "explicitly_paired": True},
    )
    assert r_samp.status_code == 200
    assert r_samp.json()["agreement_status"] == "insufficient_evidence"
    assert r_samp.json()["image_evidence"]["is_fallback"] is True

    # Single-modality fallback & empty inputs
    r_single_fb = client.post("/api/multimodal/fuse", json={"audio_observation_id": a_fb_id})
    assert r_single_fb.status_code == 200
    assert r_single_fb.json()["mode"] == "audio_only"
    assert r_single_fb.json()["agreement_status"] == "insufficient_evidence"

    r_none = client.post("/api/multimodal/fuse", json={})
    assert r_none.status_code == 200
    assert r_none.json()["mode"] == "none"

    # Direct unit test for missing/unrelated fields
    res_direct = fuse_evidence(
        audio_result={"predicted_label": "wind", "category": "environmental_noise", "confidence": 0.9, "is_fallback": False},
        image_result={"predicted_label": "tiger", "category": "wildlife", "confidence": 0.8},
        explicitly_paired=True,
    )
    assert res_direct["agreement_status"] == "modality_conflict"


# ---------------------------------------------------------------------------
# 3. SHA-256 duplicate detection for audio and image uploads
# ---------------------------------------------------------------------------

def test_duplicate_audio_and_image_uploads_rejected_with_409(isolated_env):
    client, SessionCls, tmp_path = isolated_env

    def fake_store_audio(db, file_path, original_filename, file_hash=None, **_kwargs):
        obs = Observation(
            observation_type="audio",
            file_path=file_path,
            original_filename=original_filename,
            predicted_species="Test Audio",
            predicted_category="biological",
            confidence=0.8,
            classification_status="Known Species",
            model_status="pretrained_loaded",
            is_sample_data=False,
            file_hash=file_hash,
        )
        db.add(obs)
        db.commit()
        db.refresh(obs)
        return {"id": obs.id, "observation_type": "audio", "file_hash": file_hash}

    def fake_store_image(db, file_path, original_filename, file_hash=None, **_kwargs):
        obs = Observation(
            observation_type="image",
            file_path=file_path,
            original_filename=original_filename,
            predicted_species="Test Image",
            predicted_category="wildlife",
            confidence=0.7,
            classification_status="Known Species",
            model_status="pretrained_loaded",
            is_sample_data=False,
            file_hash=file_hash,
        )
        db.add(obs)
        db.commit()
        db.refresh(obs)
        return {"id": obs.id, "observation_type": "image", "file_hash": file_hash}

    audio_bytes = b"RIFF_FAKE_AUDIO_BYTES_12345"
    audio_sha = hashlib.sha256(audio_bytes).hexdigest()
    assert compute_bytes_sha256(audio_bytes) == audio_sha

    img_bytes = b"PNG_FAKE_IMAGE_BYTES_67890"
    img_sha = hashlib.sha256(img_bytes).hexdigest()

    created_paths = []
    orig_persist = __import__("backend.app.utils.file_utils", fromlist=["persist_upload_bytes"]).persist_upload_bytes

    def track_persist(content, ext, kind):
        p, u = orig_persist(content, ext, kind)
        created_paths.append(p)
        return p, u

    try:
        with (
            patch("backend.app.routes.api.analyze_and_store_audio", side_effect=fake_store_audio),
            patch("backend.app.routes.api.analyze_and_store_image", side_effect=fake_store_image),
            patch("backend.app.routes.api.persist_upload_bytes", side_effect=track_persist),
        ):
            # First audio upload succeeds
            r1 = client.post("/api/audio/analyze", files={"file": ("call_a.wav", audio_bytes, "audio/wav")})
            assert r1.status_code == 200
            first_audio_id = r1.json()["id"]
            assert r1.json()["file_hash"] == audio_sha

            # Duplicate audio upload (even with a different filename!) is rejected with 409
            r2 = client.post("/api/audio/analyze", files={"file": ("renamed_copy.wav", audio_bytes, "audio/wav")})
            assert r2.status_code == 409
            d2 = r2.json()
            assert d2["duplicate"] is True
            assert d2["existing_observation_id"] == first_audio_id
            assert d2["file_hash"] == audio_sha
            assert "Duplicate audio upload detected" in d2["detail"]

            # Different bytes with same filename succeeds
            r3 = client.post("/api/audio/analyze", files={"file": ("call_a.wav", audio_bytes + b"_diff", "audio/wav")})
            assert r3.status_code == 200
            assert r3.json()["id"] != first_audio_id

            # First image upload succeeds
            ri1 = client.post("/api/image/analyze", files={"file": ("trap1.png", img_bytes, "image/png")})
            assert ri1.status_code == 200
            first_img_id = ri1.json()["id"]

            # Duplicate image upload rejected with 409
            ri2 = client.post("/api/image/analyze", files={"file": ("trap1_dup.png", img_bytes, "image/png")})
            assert ri2.status_code == 409
            assert ri2.json()["duplicate"] is True
            assert ri2.json()["existing_observation_id"] == first_img_id
            assert ri2.json()["file_hash"] == img_sha

            # Invalid & empty upload validations preserved
            assert client.post("/api/audio/analyze", files={"file": ("bad.exe", b"MZ", "application/octet-stream")}).status_code == 400
            assert client.post("/api/image/analyze", files={"file": ("empty.png", b"", "image/png")}).status_code == 400

        with SessionCls() as db:
            assert db.query(Observation).filter(Observation.observation_type == "audio").count() == 2
            assert db.query(Observation).filter(Observation.observation_type == "image").count() == 1
        assert len(created_paths) == 3  # duplicates were NEVER written to disk!
    finally:
        for p in created_paths:
            Path(p).unlink(missing_ok=True)
