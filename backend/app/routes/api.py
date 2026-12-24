"""FastAPI REST endpoints for EcoSage AI."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session, joinedload

from ai.audio.classifier import get_audio_model_status
from ai.multimodal.fusion import fuse_evidence
from ai.vision.classifier import get_vision_model_status
from backend.app.database.db import get_db
from backend.app.models.models import Investigation, Observation
from backend.app.schemas.schemas import InvestigationUpdateRequest, MultimodalFusionRequest
from backend.app.services.analysis_service import (
    analyze_and_store_audio,
    analyze_and_store_image,
    clear_sample_data,
    find_duplicate_observation,
    get_biodiversity_analytics,
    get_dashboard_stats,
    get_discoveries_payload,
    get_discoveries_payload_readonly,
    seed_labeled_sample_data,
    serialize_observation,
)
from backend.app.utils.file_utils import (
    persist_upload_bytes,
    read_and_validate_upload,
    safe_delete_upload,
)

router = APIRouter(prefix="/api", tags=["EcoSage AI API"])


def _check_pkg(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    total = db.query(Observation).count()
    return {
        "status": "ok",
        "app_name": "EcoSage AI – Beyond the Canopy",
        "database": "connected",
        "total_observations": total,
        "models": {
            "audio": get_audio_model_status(),
            "vision": get_vision_model_status(),
        },
        "capabilities": {
            "librosa": _check_pkg("librosa"),
            "soundfile": _check_pkg("soundfile"),
            "opencv": _check_pkg("cv2"),
            "torch": _check_pkg("torch"),
            "torchvision": _check_pkg("torchvision"),
            "transformers": _check_pkg("transformers"),
            "scikit_learn": _check_pkg("sklearn"),
        },
    }


@router.post("/audio/analyze")
async def analyze_audio_endpoint(
    file: UploadFile = File(...),
    habitat: Optional[str] = Form(None),
    location: Optional[str] = Form(None),
    temperature: Optional[str] = Form(None),
    environmental_conditions: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    parsed_temp: Optional[float] = None
    if temperature not in (None, ""):
        try:
            parsed_temp = float(temperature)
        except ValueError:
            raise HTTPException(status_code=400, detail="Temperature must be a valid number (°C).")

    content, ext, orig_name, sha256 = await read_and_validate_upload(file, kind="audio")
    duplicate = find_duplicate_observation(db, "audio", sha256)
    if duplicate is not None:
        return JSONResponse(
            status_code=409,
            content={
                "detail": (
                    f"Duplicate audio upload detected: identical file matches Observation #{duplicate.id} "
                    f"('{duplicate.original_filename or duplicate.predicted_species}'). No new record was created."
                ),
                "duplicate": True,
                "observation_type": "audio",
                "file_hash": sha256,
                "existing_observation_id": duplicate.id,
            },
        )

    dest_path, _url = persist_upload_bytes(content, ext, kind="audio")
    try:
        result = analyze_and_store_audio(
            db=db,
            file_path=str(dest_path),
            original_filename=orig_name,
            habitat=habitat,
            location=location,
            temperature=parsed_temp,
            environmental_conditions=environmental_conditions,
            file_hash=sha256,
        )
        return result
    except RuntimeError as exc:
        safe_delete_upload(str(dest_path))
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        safe_delete_upload(str(dest_path))
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        safe_delete_upload(str(dest_path))
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {exc}")


@router.post("/image/analyze")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    habitat: Optional[str] = Form(None),
    location: Optional[str] = Form(None),
    temperature: Optional[str] = Form(None),
    environmental_conditions: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    parsed_temp: Optional[float] = None
    if temperature not in (None, ""):
        try:
            parsed_temp = float(temperature)
        except ValueError:
            raise HTTPException(status_code=400, detail="Temperature must be a valid number (°C).")

    content, ext, orig_name, sha256 = await read_and_validate_upload(file, kind="image")
    duplicate = find_duplicate_observation(db, "image", sha256)
    if duplicate is not None:
        return JSONResponse(
            status_code=409,
            content={
                "detail": (
                    f"Duplicate image upload detected: identical file matches Observation #{duplicate.id} "
                    f"('{duplicate.original_filename or duplicate.predicted_species}'). No new record was created."
                ),
                "duplicate": True,
                "observation_type": "image",
                "file_hash": sha256,
                "existing_observation_id": duplicate.id,
            },
        )

    dest_path, _url = persist_upload_bytes(content, ext, kind="image")
    try:
        result = analyze_and_store_image(
            db=db,
            file_path=str(dest_path),
            original_filename=orig_name,
            habitat=habitat,
            location=location,
            temperature=parsed_temp,
            environmental_conditions=environmental_conditions,
            file_hash=sha256,
        )
        return result
    except ValueError as exc:
        safe_delete_upload(str(dest_path))
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        safe_delete_upload(str(dest_path))
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}")


@router.get("/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db)):
    return get_dashboard_stats(db)


@router.get("/observations")
def list_observations(
    observation_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    sort: str = Query("newest"),
    include_sample: bool = Query(True),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    query = db.query(Observation).options(
        joinedload(Observation.investigation),
        joinedload(Observation.ecological_metadata),
    )
    if observation_type in ("audio", "image"):
        query = query.filter(Observation.observation_type == observation_type)
    if status:
        query = query.filter(Observation.classification_status == status)
    if not include_sample:
        query = query.filter(Observation.is_sample_data == False)  # noqa: E712
    if search:
        like = f"%{search.strip()}%"
        query = query.filter(
            (Observation.predicted_species.ilike(like))
            | (Observation.original_filename.ilike(like))
            | (Observation.cluster_id.ilike(like))
            | (Observation.classification_status.ilike(like))
        )

    if sort == "oldest":
        query = query.order_by(Observation.timestamp.asc())
    elif sort == "confidence_desc":
        query = query.order_by(desc(Observation.confidence))
    elif sort == "confidence_asc":
        query = query.order_by(Observation.confidence.asc())
    elif sort == "novelty_desc":
        query = query.order_by(desc(Observation.novelty_score))
    else:
        query = query.order_by(desc(Observation.timestamp))

    return [serialize_observation(o) for o in query.all()]


@router.get("/observations/{observation_id}")
def get_observation(observation_id: int, db: Session = Depends(get_db)):
    obs = (
        db.query(Observation)
        .options(
            joinedload(Observation.investigation),
            joinedload(Observation.ecological_metadata),
        )
        .filter(Observation.id == observation_id)
        .first()
    )
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found.")
    return serialize_observation(obs)


@router.delete("/observations/{observation_id}")
def delete_observation(observation_id: int, db: Session = Depends(get_db)):
    obs = db.query(Observation).filter(Observation.id == observation_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found.")
    file_path = obs.file_path
    db.delete(obs)
    db.commit()
    safe_delete_upload(file_path)
    return {"deleted": True, "id": observation_id}


@router.get("/discoveries")
def list_discoveries(
    method: str = Query("dbscan", pattern="^(dbscan|kmeans)$"),
    db: Session = Depends(get_db),
):
    """Read-only discoveries listing: previews clusters in memory without modifying SQLite."""
    return get_discoveries_payload_readonly(db, cluster_method=method)


@router.post("/discoveries/recompute")
def recompute_discoveries(
    method: str = Query("dbscan", pattern="^(dbscan|kmeans)$"),
    db: Session = Depends(get_db),
):
    """Explicit cluster recomputation endpoint that persists updated cluster_id values."""
    return get_discoveries_payload(db, cluster_method=method)


@router.get("/biodiversity/analytics")
def biodiversity_analytics(db: Session = Depends(get_db)):
    return get_biodiversity_analytics(db)


@router.get("/investigations")
def list_investigations(db: Session = Depends(get_db)):
    invs = (
        db.query(Investigation)
        .options(
            joinedload(Investigation.observation).joinedload(Observation.ecological_metadata)
        )
        .order_by(desc(Investigation.updated_at))
        .all()
    )
    result = []
    for inv in invs:
        if not inv.observation:
            continue
        obs = inv.observation
        result.append(
            {
                "id": inv.id,
                "observation_id": obs.id,
                "observation_type": obs.observation_type,
                "timestamp": obs.timestamp.isoformat() if obs.timestamp else None,
                "predicted_species": obs.predicted_species,
                "confidence": round(float(obs.confidence or 0.0), 4),
                "classification_status": obs.classification_status,
                "novelty_score": round(float(obs.novelty_score or 0.0), 3),
                "cluster_id": obs.cluster_id,
                "priority": inv.priority,
                "review_status": inv.review_status,
                "detection_method": inv.detection_method,
                "scientific_notes": inv.scientific_notes or "",
                "is_sample_data": bool(obs.is_sample_data),
                "explanation": obs.explanation,
                "media_url": serialize_observation(obs)["media_url"],
                "ecological_metadata": serialize_observation(obs)["ecological_metadata"],
                "updated_at": inv.updated_at.isoformat() if inv.updated_at else None,
            }
        )
    return result


@router.patch("/investigations/{investigation_id}")
def update_investigation(
    investigation_id: int,
    payload: InvestigationUpdateRequest,
    db: Session = Depends(get_db),
):
    inv = db.query(Investigation).filter(Investigation.id == investigation_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation record not found.")

    if payload.priority is not None:
        inv.priority = payload.priority
    if payload.review_status is not None:
        inv.review_status = payload.review_status
    if payload.scientific_notes is not None:
        inv.scientific_notes = payload.scientific_notes
    inv.updated_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(inv)
    return {
        "id": inv.id,
        "observation_id": inv.observation_id,
        "priority": inv.priority,
        "review_status": inv.review_status,
        "detection_method": inv.detection_method,
        "scientific_notes": inv.scientific_notes or "",
        "updated_at": inv.updated_at.isoformat() if inv.updated_at else None,
    }


@router.get("/investigations/export")
def export_investigations_csv(db: Session = Depends(get_db)):
    rows = list_investigations(db)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Investigation ID",
            "Observation ID",
            "Timestamp",
            "Modality",
            "Predicted Label",
            "Confidence",
            "Classification Status",
            "Novelty Score",
            "Cluster ID",
            "Priority",
            "Review Status",
            "Detection Method",
            "Habitat",
            "Location",
            "Is Sample Data",
            "Scientific Notes",
        ]
    )
    for r in rows:
        meta = r.get("ecological_metadata") or {}
        writer.writerow(
            [
                r["id"],
                r["observation_id"],
                r["timestamp"],
                r["observation_type"],
                r["predicted_species"],
                r["confidence"],
                r["classification_status"],
                r["novelty_score"],
                r["cluster_id"] or "",
                r["priority"],
                r["review_status"],
                r["detection_method"] or "",
                meta.get("habitat") or "",
                meta.get("location") or "",
                "YES" if r["is_sample_data"] else "NO",
                r["scientific_notes"] or "",
            ]
        )
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=ecosage_investigations_report.csv"},
    )


@router.post("/multimodal/fuse")
def multimodal_fuse_endpoint(payload: MultimodalFusionRequest, db: Session = Depends(get_db)):
    audio_obs = None
    image_obs = None
    if payload.audio_observation_id is not None:
        audio_obs = (
            db.query(Observation)
            .options(joinedload(Observation.ecological_metadata))
            .filter(Observation.id == payload.audio_observation_id, Observation.observation_type == "audio")
            .first()
        )
        if not audio_obs:
            raise HTTPException(status_code=404, detail="Audio observation not found.")
    if payload.image_observation_id is not None:
        image_obs = (
            db.query(Observation)
            .options(joinedload(Observation.ecological_metadata))
            .filter(Observation.id == payload.image_observation_id, Observation.observation_type == "image")
            .first()
        )
        if not image_obs:
            raise HTTPException(status_code=404, detail="Image observation not found.")

    def _obs_to_fusion_dict(obs: Optional[Observation]) -> Optional[Dict[str, Any]]:
        if obs is None:
            return None
        details: Dict[str, Any] = {}
        if obs.analysis_details_json:
            try:
                parsed = json.loads(obs.analysis_details_json)
                if isinstance(parsed, dict):
                    details = parsed
            except Exception:
                details = {}
        model_status = obs.model_status
        is_fallback = bool(
            details.get("is_fallback") is True
            or obs.is_sample_data
            or model_status in ("fallback_heuristic_only", "fallback_features_only", "sample_data")
        )
        return {
            "predicted_label": obs.predicted_species,
            "category": obs.predicted_category,
            "confidence": obs.confidence,
            "is_fallback": is_fallback,
            "detected_animal": details.get("detected_animal"),
            "detected_sound": details.get("detected_sound"),
            "model_status": model_status,
        }

    audio_dict = _obs_to_fusion_dict(audio_obs)
    image_dict = _obs_to_fusion_dict(image_obs)
    meta_source = (image_obs.ecological_metadata if image_obs else None) or (
        audio_obs.ecological_metadata if audio_obs else None
    )
    meta_dict = (
        {
            "habitat": meta_source.habitat,
            "location": meta_source.location,
            "temperature": meta_source.temperature,
            "environmental_conditions": meta_source.environmental_conditions,
        }
        if meta_source
        else {}
    )

    return fuse_evidence(
        audio_result=audio_dict,
        image_result=image_dict,
        ecological_metadata=meta_dict,
        explicitly_paired=payload.explicitly_paired,
    )


@router.post("/demo/seed")
def seed_demo(db: Session = Depends(get_db)):
    return seed_labeled_sample_data(db)


@router.delete("/demo/clear")
def clear_demo(db: Session = Depends(get_db)):
    return clear_sample_data(db)

