"""Comprehensive end-to-end verification script for EcoSage AI backend & AI pipelines."""
import io
import math
import struct
import wave
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import numpy as np

from backend.app.main import app


def make_wav_bytes(freq_hz=2800.0, duration=1.5, sr=16000, noise=0.02, amplitude=0.5):
    n = int(sr * duration)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        rng = np.random.default_rng(42)
        phase = 0.0
        for i in range(n):
            t = i / sr
            # Properly phase-integrated FM chirp + light ambient noise
            f_inst = freq_hz + 400.0 * math.sin(2.0 * math.pi * 4.0 * t)
            phase += 2.0 * math.pi * f_inst / sr
            # Gentle amplitude envelope mimicking discrete vocalization pulses
            env = 0.15 + 0.85 * max(0.0, math.sin(2.0 * math.pi * 2.0 * t))
            sample = amplitude * env * math.sin(phase)
            sample += float(rng.normal(0.0, noise))
            sample = max(-1.0, min(1.0, sample))
            frames.extend(struct.pack("<h", int(sample * 32767)))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def make_noise_wav_bytes(duration=1.2, sr=16000):
    rng = np.random.default_rng(99)
    n = int(sr * duration)
    samples = np.clip(rng.normal(0.0, 0.25, size=n), -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def make_image_bytes(w=320, h=240):
    img = Image.new("RGB", (w, h), (34, 78, 52))
    draw = ImageDraw.Draw(img)
    draw.ellipse((90, 60, 230, 190), fill=(197, 166, 106), outline=(16, 43, 35), width=4)
    draw.rectangle((20, 180, 300, 230), fill=(29, 73, 56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_tests():
    with TestClient(app) as client:
        # 1. Health
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        h = r.json()
        print("[PASS] /api/health:", h["status"], "| capabilities:", h["capabilities"])

        # 2. Invalid upload validation
        r = client.post(
            "/api/audio/analyze",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        assert r.status_code == 400, f"Expected 400, got {r.status_code}"
        print("[PASS] Invalid audio upload rejected with 400")

        r = client.post(
            "/api/image/analyze",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 400, f"Expected 400, got {r.status_code}"
        print("[PASS] Invalid image upload rejected with 400")

        # 3. Real audio upload (tonal chirp)
        chirp = make_wav_bytes()
        r = client.post(
            "/api/audio/analyze",
            files={"file": ("test_chirp.wav", chirp, "audio/wav")},
            data={"habitat": "Shola Forest", "location": "Test Mic 01", "temperature": "15.2"},
        )
        assert r.status_code == 200, r.text
        a1 = r.json()
        assert a1["observation_type"] == "audio"
        assert a1["analysis_details"]["spectrogram_image"].startswith("data:image/png;base64,")
        assert len(a1["analysis_details"]["waveform_points"]) > 10
        print(
            f"[PASS] /api/audio/analyze (chirp) -> id={a1['id']} model={a1['model_status']} "
            f"label='{a1['predicted_species']}' status={a1['classification_status']} conf={a1['confidence']} "
            f"bio_p={a1['analysis_details']['biological_probability']} noise_p={a1['analysis_details']['noise_probability']} "
            f"dom_freq={a1['analysis_details']['audio_features']['dominant_frequency_hz']}Hz"
        )

        # 4. Real audio upload (broadband noise)
        noise = make_noise_wav_bytes()
        r = client.post(
            "/api/audio/analyze",
            files={"file": ("test_noise.wav", noise, "audio/wav")},
        )
        assert r.status_code == 200, r.text
        a2 = r.json()
        print(
            f"[PASS] /api/audio/analyze (noise) -> id={a2['id']} model={a2['model_status']} "
            f"label='{a2['predicted_species']}' status={a2['classification_status']} conf={a2['confidence']} "
            f"bio_p={a2['analysis_details']['biological_probability']} noise_p={a2['analysis_details']['noise_probability']}"
        )

        # 5. Real image upload
        img_bytes = make_image_bytes()
        r = client.post(
            "/api/image/analyze",
            files={"file": ("test_camtrap.png", img_bytes, "image/png")},
            data={"habitat": "Montane Grassland", "location": "Test Cam 02"},
        )
        assert r.status_code == 200, r.text
        v1 = r.json()
        assert v1["observation_type"] == "image"
        assert v1["analysis_details"]["image_metadata"]["width"] == 320
        assert v1["analysis_details"]["image_metrics"]["opencv_enabled"] is True
        print(
            f"[PASS] /api/image/analyze -> id={v1['id']} model={v1['model_status']} "
            f"label='{v1['predicted_species']}' status={v1['classification_status']} conf={v1['confidence']} "
            f"saliency={'yes' if v1['analysis_details']['saliency_image'] else 'no'}"
        )

        # 6. Multimodal Fusion safeguard (unpaired vs paired)
        r = client.post(
            "/api/multimodal/fuse",
            json={"audio_observation_id": a1["id"], "image_observation_id": v1["id"], "explicitly_paired": False},
        )
        assert r.status_code == 200, r.text
        assert r.json()["agreement_status"] == "unverified_pairing"
        print("[PASS] /api/multimodal/fuse refuses unverified pairing")

        r = client.post(
            "/api/multimodal/fuse",
            json={"audio_observation_id": a1["id"], "image_observation_id": v1["id"], "explicitly_paired": True},
        )
        assert r.status_code == 200, r.text
        fused = r.json()["agreement_status"]
        if a1["model_status"] != "pretrained_loaded" or v1["model_status"] != "pretrained_loaded":
            assert fused == "insufficient_evidence", f"Expected insufficient_evidence in fallback mode, got {fused}"
        print("[PASS] /api/multimodal/fuse (paired) ->", fused)

        # 7. Dashboard stats, discoveries, biodiversity analytics
        r = client.get("/api/dashboard/stats")
        assert r.status_code == 200 and r.json()["totals"]["total_observations"] >= 3
        print("[PASS] /api/dashboard/stats -> total:", r.json()["totals"]["total_observations"])

        r = client.get("/api/discoveries?method=dbscan")
        assert r.status_code == 200
        print("[PASS] /api/discoveries (dbscan) -> clusters:", len(r.json()["clusters"]))

        r = client.get("/api/discoveries?method=kmeans")
        assert r.status_code == 200
        print("[PASS] /api/discoveries (kmeans) -> clusters:", len(r.json()["clusters"]))

        r = client.get("/api/biodiversity/analytics")
        assert r.status_code == 200
        print("[PASS] /api/biodiversity/analytics -> unique:", r.json()["metrics"]["unique_labels"])

        # 8. Investigations update + CSV export
        r = client.get("/api/investigations")
        assert r.status_code == 200
        invs = r.json()
        if invs:
            inv_id = invs[0]["id"]
            r = client.patch(
                f"/api/investigations/{inv_id}",
                json={"priority": "High", "review_status": "Under Investigation", "scientific_notes": "Verified test note."},
            )
            assert r.status_code == 200 and r.json()["review_status"] == "Under Investigation"
            print(f"[PASS] PATCH /api/investigations/{inv_id}")

        r = client.get("/api/investigations/export")
        assert r.status_code == 200 and "Investigation ID" in r.text
        print("[PASS] GET /api/investigations/export CSV generated")

        # 9. Demo seed + clear
        r = client.post("/api/demo/seed")
        assert r.status_code == 200 and r.json()["inserted"] == 10
        print("[PASS] POST /api/demo/seed -> inserted 10 labeled samples")

        r = client.delete("/api/demo/clear")
        assert r.status_code == 200 and r.json()["deleted"] == 10
        print("[PASS] DELETE /api/demo/clear -> deleted 10 labeled samples")

        # 10. Clean up our 3 synthetic test observations so DB stays spotless
        for oid in (a1["id"], a2["id"], v1["id"]):
            r = client.delete(f"/api/observations/{oid}")
            assert r.status_code == 200
        print("[PASS] DELETE /api/observations/{id} cleaned up test records")

        # Final clean check
        r = client.get("/api/dashboard/stats")
        assert r.json()["totals"]["total_observations"] == 0
        print("[PASS] Database returned to clean empty state.")


if __name__ == "__main__":
    run_tests()
