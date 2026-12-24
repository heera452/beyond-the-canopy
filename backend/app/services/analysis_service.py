"""Orchestration service for audio/image AI pipelines, novelty detection,
unsupervised clustering, ecological metadata, analytics, and multimodal fusion.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session, joinedload

from ai.audio.classifier import classify_audio
from ai.audio.processor import load_and_extract_audio
from ai.clustering.clusterer import cluster_unfamiliar_observations
from ai.config import STATUS_AMBIGUOUS, STATUS_KNOWN, STATUS_NOISE, STATUS_REVIEW, STATUS_UNKNOWN
from ai.explainability.explainer import build_audio_explanation, build_image_explanation
from ai.multimodal.fusion import fuse_evidence
from ai.novelty.detector import evaluate_novelty
from ai.vision.classifier import classify_image
from ai.vision.processor import load_and_extract_image
from backend.app.models.models import EcologicalMetadata, Investigation, Observation


def _parse_json(raw: Optional[str], default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _to_media_url(file_path: str, obs_type: str) -> Optional[str]:
    if not file_path or file_path.startswith("sample://"):
        return None
    name = Path(file_path).name
    return f"/uploads/{'audio' if obs_type == 'audio' else 'images'}/{name}"


def serialize_observation(obs: Observation, include_details: bool = True) -> Dict[str, Any]:
    details = _parse_json(obs.analysis_details_json, {}) if include_details else None
    return {
        "id": obs.id,
        "observation_type": obs.observation_type,
        "file_path": obs.file_path,
        "media_url": _to_media_url(obs.file_path, obs.observation_type),
        "original_filename": obs.original_filename,
        "predicted_species": obs.predicted_species,
        "predicted_category": obs.predicted_category,
        "confidence": round(float(obs.confidence or 0.0), 4),
        "classification_status": obs.classification_status,
        "novelty_score": round(float(obs.novelty_score or 0.0), 3),
        "anomaly_score": round(float(obs.anomaly_score or 0.0), 3),
        "timestamp": obs.timestamp.isoformat() if obs.timestamp else None,
        "cluster_id": obs.cluster_id,
        "model_used": obs.model_used,
        "model_status": obs.model_status,
        "is_sample_data": bool(obs.is_sample_data),
        "file_hash": obs.file_hash,
        "explanation": obs.explanation,
        "analysis_details": details,
        "investigation": (
            {
                "id": obs.investigation.id,
                "observation_id": obs.investigation.observation_id,
                "priority": obs.investigation.priority,
                "review_status": obs.investigation.review_status,
                "detection_method": obs.investigation.detection_method,
                "scientific_notes": obs.investigation.scientific_notes or "",
                "updated_at": obs.investigation.updated_at.isoformat() if obs.investigation.updated_at else None,
            }
            if obs.investigation
            else None
        ),
        "ecological_metadata": (
            {
                "habitat": obs.ecological_metadata.habitat,
                "location": obs.ecological_metadata.location,
                "temperature": obs.ecological_metadata.temperature,
                "environmental_conditions": obs.ecological_metadata.environmental_conditions,
            }
            if obs.ecological_metadata
            else None
        ),
    }


def _get_reference_vectors(db: Session, obs_type: str) -> List[List[float]]:
    rows = (
        db.query(Observation.feature_vector_json)
        .filter(Observation.observation_type == obs_type)
        .filter(Observation.feature_vector_json.isnot(None))
        .all()
    )
    vectors: List[List[float]] = []
    for (raw,) in rows:
        vec = _parse_json(raw)
        if isinstance(vec, list) and len(vec) > 0:
            vectors.append(vec)
    return vectors


def _create_ecological_metadata(
    db: Session,
    obs_id: int,
    habitat: Optional[str],
    location: Optional[str],
    temperature: Optional[float],
    environmental_conditions: Optional[str],
) -> None:
    if any(v not in (None, "") for v in (habitat, location, temperature, environmental_conditions)):
        meta = EcologicalMetadata(
            observation_id=obs_id,
            habitat=habitat.strip() if isinstance(habitat, str) and habitat.strip() else None,
            location=location.strip() if isinstance(location, str) and location.strip() else None,
            temperature=temperature,
            environmental_conditions=(
                environmental_conditions.strip()
                if isinstance(environmental_conditions, str) and environmental_conditions.strip()
                else None
            ),
        )
        db.add(meta)


def find_duplicate_observation(db: Session, obs_type: str, file_hash: str) -> Optional[Observation]:
    """Return earliest existing non-sample observation matching type + SHA-256 content hash."""
    if not file_hash:
        return None
    return (
        db.query(Observation)
        .filter(
            Observation.observation_type == obs_type,
            Observation.file_hash == file_hash,
            Observation.is_sample_data == False,  # noqa: E712
        )
        .order_by(Observation.id.asc())
        .first()
    )


def _compute_clusters_in_memory(db: Session, method: str = "dbscan") -> Dict[str, Any]:
    """Compute unsupervised clusters strictly in memory without modifying or committing DB state."""
    unfamiliar_statuses = {STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW}
    unfamiliar = (
        db.query(Observation)
        .filter(Observation.classification_status.in_(unfamiliar_statuses))
        .all()
    )

    audio_items = []
    image_items = []

    for o in unfamiliar:
        vec = _parse_json(o.feature_vector_json)
        if not isinstance(vec, list) or len(vec) == 0:
            continue
        item = {"id": o.id, "vector": vec, "novelty_score": float(o.novelty_score or 0.5)}
        if o.observation_type == "audio":
            audio_items.append(item)
        else:
            image_items.append(item)

    audio_res = cluster_unfamiliar_observations(audio_items, modality_prefix="A", method=method)
    image_res = cluster_unfamiliar_observations(image_items, modality_prefix="V", method=method)
    return {
        "audio_res": audio_res,
        "image_res": image_res,
        "assignments": {**audio_res["assignments"], **image_res["assignments"]},
        "clusters": audio_res["clusters"] + image_res["clusters"],
    }


def recompute_clusters(db: Session, method: str = "dbscan") -> Dict[str, Any]:
    """Explicitly recompute unsupervised clusters and persist cluster_id updates to the DB."""
    computed = _compute_clusters_in_memory(db, method=method)
    unfamiliar_statuses = {STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW}
    unfamiliar = (
        db.query(Observation)
        .filter(Observation.classification_status.in_(unfamiliar_statuses))
        .all()
    )
    obs_map = {o.id: o for o in unfamiliar}

    for oid, cid in computed["assignments"].items():
        if oid in obs_map:
            obs_map[oid].cluster_id = cid

    db.commit()
    return {
        "audio_clustering": {k: v for k, v in computed["audio_res"].items() if k != "assignments"},
        "image_clustering": {k: v for k, v in computed["image_res"].items() if k != "assignments"},
        "clusters": computed["clusters"],
    }


def analyze_and_store_audio(
    db: Session,
    file_path: str,
    original_filename: str,
    habitat: Optional[str] = None,
    location: Optional[str] = None,
    temperature: Optional[float] = None,
    environmental_conditions: Optional[str] = None,
    file_hash: Optional[str] = None,
) -> Dict[str, Any]:
    # 1. Librosa preprocessing + feature extraction + spectrogram
    extracted = load_and_extract_audio(file_path)

    # 2. Pretrained audio classification (AST if available, transparent fallback otherwise)
    classification = classify_audio(
        waveform_raw=extracted["waveform_raw"],
        sample_rate=extracted["sample_rate"],
        bioacoustic_heuristic=extracted["bioacoustic_heuristic"],
        is_silent=extracted["is_silent"],
    )

    # 3. Novelty & uncertainty detection against stored audio baseline
    ref_vecs = _get_reference_vectors(db, "audio")
    novelty = evaluate_novelty(
        predicted_category=classification["category"],
        confidence=classification["confidence"],
        feature_vector=extracted["feature_vector"],
        reference_vectors=ref_vecs,
        is_fallback_model=classification["is_fallback"],
        biological_probability=classification.get("biological_probability"),
        noise_probability=classification.get("noise_probability"),
    )

    # 4. Explainability summary
    explanation = build_audio_explanation(
        classification=classification,
        audio_features=extracted["features"],
        novelty=novelty,
        bio_heuristic=extracted["bioacoustic_heuristic"],
    )

    # 5. Evidence fusion summary (single audio modality + optional metadata)
    fusion = fuse_evidence(
        audio_result=classification,
        image_result=None,
        ecological_metadata={
            "habitat": habitat,
            "location": location,
            "temperature": temperature,
            "environmental_conditions": environmental_conditions,
        },
    )

    details = {
        "duration_seconds": extracted["duration_seconds"],
        "sample_rate": extracted["sample_rate"],
        "is_silent": extracted["is_silent"],
        "detected_animal": classification.get("detected_animal"),
        "detected_animal_confidence": classification.get("detected_animal_confidence"),
        "animal_inferred_from_sound": classification.get("animal_inferred_from_sound", False),
        "detected_sound": classification.get("detected_sound"),
        "detected_sound_confidence": classification.get("detected_sound_confidence"),
        "top_animal_predictions": classification.get("top_animal_predictions", []),
        "top_sound_predictions": classification.get("top_sound_predictions", []),
        "audio_features": extracted["features"],
        "bioacoustic_heuristic": extracted["bioacoustic_heuristic"],
        "waveform_points": extracted["waveform_points"],
        "spectrogram_image": extracted["spectrogram_image"],
        "top_predictions": classification["top_predictions"],
        "biological_probability": classification.get("biological_probability"),
        "noise_probability": classification.get("noise_probability"),
        "is_fallback": classification["is_fallback"],
        "limitation_note": classification["limitation_note"],
        "novelty": novelty,
        "multimodal_summary": fusion,
    }

    obs = Observation(
        observation_type="audio",
        file_path=file_path,
        original_filename=original_filename,
        predicted_species=classification["predicted_label"],
        predicted_category=classification["category"],
        confidence=classification["confidence"],
        classification_status=novelty["classification_status"],
        novelty_score=novelty["novelty_score"],
        anomaly_score=novelty["anomaly_score"],
        model_used=classification["model_used"],
        model_status=classification["model_status"],
        is_sample_data=False,
        file_hash=file_hash,
        explanation=explanation,
        feature_vector_json=json.dumps(extracted["feature_vector"]),
        analysis_details_json=json.dumps(details),
    )
    db.add(obs)
    db.flush()

    _create_ecological_metadata(db, obs.id, habitat, location, temperature, environmental_conditions)

    # Create investigation record for non-noise / flagged items (and accessible for all)
    if novelty["classification_status"] in (STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW):
        inv = Investigation(
            observation_id=obs.id,
            priority=novelty["investigation_priority"],
            review_status="Pending Review",
            detection_method=novelty["detector_method"],
            scientific_notes="",
        )
        db.add(inv)

    db.commit()

    # Recompute unsupervised clusters if observation is unfamiliar
    if novelty["classification_status"] in (STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW):
        recompute_clusters(db)

    refreshed = (
        db.query(Observation)
        .options(joinedload(Observation.investigation), joinedload(Observation.ecological_metadata))
        .filter(Observation.id == obs.id)
        .first()
    )
    return serialize_observation(refreshed)


def analyze_and_store_image(
    db: Session,
    file_path: str,
    original_filename: str,
    habitat: Optional[str] = None,
    location: Optional[str] = None,
    temperature: Optional[float] = None,
    environmental_conditions: Optional[str] = None,
    file_hash: Optional[str] = None,
) -> Dict[str, Any]:
    # 1. Image validation & OpenCV quality/feature extraction
    extracted = load_and_extract_image(file_path)

    # 2. Pretrained vision classification (ResNet-50 ImageNet-1K when available)
    classification = classify_image(
        pil_image=extracted["pil_image"],
        fallback_feature_vector=extracted["feature_vector"],
    )

    emb_vec = classification.get("embedding_vector") or extracted["feature_vector"]

    # 3. Novelty & uncertainty detection against stored image baseline
    ref_vecs = _get_reference_vectors(db, "image")
    novelty = evaluate_novelty(
        predicted_category=classification["category"],
        confidence=classification["confidence"],
        feature_vector=emb_vec,
        reference_vectors=ref_vecs,
        is_fallback_model=classification["is_fallback"],
        biological_probability=classification.get("wildlife_probability"),
    )

    # 4. Explainability summary
    explanation = build_image_explanation(
        classification=classification,
        image_metadata=extracted["metadata"],
        image_metrics=extracted["metrics"],
        quality_notes=extracted["quality_notes"],
        novelty=novelty,
    )

    # 5. Evidence fusion summary (single image modality + optional metadata)
    fusion = fuse_evidence(
        audio_result=None,
        image_result=classification,
        ecological_metadata={
            "habitat": habitat,
            "location": location,
            "temperature": temperature,
            "environmental_conditions": environmental_conditions,
        },
    )

    details = {
        "image_metadata": extracted["metadata"],
        "image_metrics": extracted["metrics"],
        "quality_notes": extracted["quality_notes"],
        "detected_animal": classification.get("detected_animal"),
        "detected_animal_confidence": classification.get("detected_animal_confidence"),
        "animal_group": classification.get("animal_group"),
        "saliency_region": extracted["saliency_region"],
        "saliency_image": extracted["saliency_image"],
        "top_predictions": classification["top_predictions"],
        "wildlife_probability": classification.get("wildlife_probability"),
        "is_fallback": classification["is_fallback"],
        "limitation_note": classification["limitation_note"],
        "novelty": novelty,
        "multimodal_summary": fusion,
    }

    obs = Observation(
        observation_type="image",
        file_path=file_path,
        original_filename=original_filename,
        predicted_species=classification["predicted_label"],
        predicted_category=classification["category"],
        confidence=classification["confidence"],
        classification_status=novelty["classification_status"],
        novelty_score=novelty["novelty_score"],
        anomaly_score=novelty["anomaly_score"],
        model_used=classification["model_used"],
        model_status=classification["model_status"],
        is_sample_data=False,
        file_hash=file_hash,
        explanation=explanation,
        feature_vector_json=json.dumps(emb_vec),
        analysis_details_json=json.dumps(details),
    )
    db.add(obs)
    db.flush()

    _create_ecological_metadata(db, obs.id, habitat, location, temperature, environmental_conditions)

    if novelty["classification_status"] in (STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW):
        inv = Investigation(
            observation_id=obs.id,
            priority=novelty["investigation_priority"],
            review_status="Pending Review",
            detection_method=novelty["detector_method"],
            scientific_notes="",
        )
        db.add(inv)

    db.commit()

    if novelty["classification_status"] in (STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW):
        recompute_clusters(db)

    refreshed = (
        db.query(Observation)
        .options(joinedload(Observation.investigation), joinedload(Observation.ecological_metadata))
        .filter(Observation.id == obs.id)
        .first()
    )
    return serialize_observation(refreshed)


def get_dashboard_stats(db: Session) -> Dict[str, Any]:
    observations = (
        db.query(Observation)
        .options(joinedload(Observation.investigation), joinedload(Observation.ecological_metadata))
        .order_by(Observation.timestamp.desc())
        .all()
    )

    total = len(observations)
    known = sum(1 for o in observations if o.classification_status == STATUS_KNOWN)
    unknown = sum(1 for o in observations if o.classification_status in (STATUS_UNKNOWN, STATUS_REVIEW))
    noise = sum(1 for o in observations if o.classification_status == STATUS_NOISE)
    ambiguous = sum(1 for o in observations if o.classification_status == STATUS_AMBIGUOUS)
    audio_count = sum(1 for o in observations if o.observation_type == "audio")
    image_count = sum(1 for o in observations if o.observation_type == "image")
    sample_count = sum(1 for o in observations if o.is_sample_data)

    # Species distribution (top 8)
    species_counter = Counter(o.predicted_species for o in observations)
    species_dist = [
        {"name": name[:34] + ("…" if len(name) > 34 else ""), "full_name": name, "count": cnt}
        for name, cnt in species_counter.most_common(8)
    ]

    # Daily activity trend over last 7 days
    now = datetime.now(timezone.utc).date()
    day_buckets: Dict[str, Dict[str, Any]] = {}
    for offset in range(6, -1, -1):
        d = now - timedelta(days=offset)
        key = d.isoformat()
        day_buckets[key] = {"date": d.strftime("%b %d"), "iso": key, "audio": 0, "image": 0, "total": 0}
    for o in observations:
        if o.timestamp:
            key = o.timestamp.date().isoformat()
            if key in day_buckets:
                day_buckets[key][o.observation_type] += 1
                day_buckets[key]["total"] += 1

    recent_discoveries = [serialize_observation(o, include_details=False) for o in observations[:6]]
    alerts = [
        serialize_observation(o, include_details=False)
        for o in observations
        if o.classification_status in (STATUS_UNKNOWN, STATUS_REVIEW)
        and (not o.investigation or o.investigation.review_status == "Pending Review")
    ][:5]

    return {
        "totals": {
            "total_observations": total,
            "known_species": known,
            "potential_unknown": unknown,
            "environmental_noise": noise,
            "ambiguous": ambiguous,
            "audio_count": audio_count,
            "image_count": image_count,
            "sample_data_count": sample_count,
            "real_data_count": total - sample_count,
        },
        "contains_sample_data": sample_count > 0,
        "species_distribution": species_dist,
        "activity_trend": list(day_buckets.values()),
        "modality_breakdown": [
            {"name": "Audio Analysis", "value": audio_count},
            {"name": "Image Analysis", "value": image_count},
        ],
        "status_breakdown": [
            {"name": STATUS_KNOWN, "value": known},
            {"name": STATUS_UNKNOWN, "value": sum(1 for o in observations if o.classification_status == STATUS_UNKNOWN)},
            {"name": STATUS_REVIEW, "value": sum(1 for o in observations if o.classification_status == STATUS_REVIEW)},
            {"name": STATUS_AMBIGUOUS, "value": ambiguous},
            {"name": STATUS_NOISE, "value": noise},
        ],
        "recent_discoveries": recent_discoveries,
        "latest_alerts": alerts,
    }


def get_biodiversity_analytics(db: Session) -> Dict[str, Any]:
    observations = (
        db.query(Observation)
        .options(joinedload(Observation.ecological_metadata), joinedload(Observation.investigation))
        .order_by(Observation.timestamp.asc())
        .all()
    )

    species_counts = Counter(o.predicted_species for o in observations)
    category_counts = Counter(o.predicted_category or "unclassified" for o in observations)
    habitat_counts = Counter(
        (o.ecological_metadata.habitat if o.ecological_metadata and o.ecological_metadata.habitat else "Unspecified")
        for o in observations
    )
    status_counts = Counter(o.classification_status for o in observations)

    # Temporal trends by date
    temporal: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"date": "", "audio": 0, "image": 0, "known": 0, "unknown": 0}
    )
    hourly_buckets = [{"hour": f"{h:02d}:00", "count": 0} for h in range(24)]

    for o in observations:
        if o.timestamp:
            dkey = o.timestamp.strftime("%Y-%m-%d")
            temporal[dkey]["date"] = o.timestamp.strftime("%b %d")
            temporal[dkey][o.observation_type] += 1
            if o.classification_status == STATUS_KNOWN:
                temporal[dkey]["known"] += 1
            elif o.classification_status in (STATUS_UNKNOWN, STATUS_REVIEW, STATUS_AMBIGUOUS):
                temporal[dkey]["unknown"] += 1
            hourly_buckets[o.timestamp.hour]["count"] += 1

    # Shannon diversity estimate over predicted labels (clearly qualified)
    total = len(observations)
    bio_obs = [
        o for o in observations if o.classification_status != STATUS_NOISE and o.predicted_species
    ]
    bio_total = len(bio_obs)
    shannon_index = 0.0
    if bio_total > 0:
        import math
        bio_species = Counter(o.predicted_species for o in bio_obs)
        for cnt in bio_species.values():
            p = cnt / bio_total
            shannon_index -= p * math.log(p)
        shannon_index = round(shannon_index, 3)

    sample_count = sum(1 for o in observations if o.is_sample_data)
    avg_conf = round(sum(float(o.confidence or 0.0) for o in observations) / total, 3) if total else 0.0
    avg_novelty = round(sum(float(o.novelty_score or 0.0) for o in observations) / total, 3) if total else 0.0

    # Ecological insights derived strictly from current DB state
    insights: List[str] = []
    if total == 0:
        insights.append("No observations recorded yet. Upload wildlife audio or camera-trap images to compute live biodiversity metrics.")
    else:
        top_hab, top_hab_n = habitat_counts.most_common(1)[0]
        insights.append(f"Most frequently monitored habitat: '{top_hab}' ({top_hab_n} of {total} observations).")
        unk_n = sum(status_counts.get(s, 0) for s in (STATUS_UNKNOWN, STATUS_REVIEW))
        if unk_n > 0:
            insights.append(
                f"{unk_n} observation(s) flagged as Potential Unknown or Requiring Scientific Review "
                f"({round(unk_n / total * 100, 1)}% of total) — prioritize spectrogram/image verification."
            )
        if sample_count > 0:
            insights.append(
                f"Note: {sample_count} record(s) are explicitly labeled demonstration samples. "
                "Replace or supplement with verified field recordings for scientific reporting."
            )

    return {
        "total_observations": total,
        "contains_sample_data": sample_count > 0,
        "sample_data_count": sample_count,
        "metrics": {
            "unique_labels": len(species_counts),
            "shannon_diversity_estimate": shannon_index,
            "avg_confidence": avg_conf,
            "avg_novelty_score": avg_novelty,
        },
        "species_distribution": [
            {"name": k[:30] + ("…" if len(k) > 30 else ""), "full_name": k, "count": v}
            for k, v in species_counts.most_common(12)
        ],
        "category_distribution": [{"name": k.replace("_", " ").title(), "value": v} for k, v in category_counts.items()],
        "habitat_distribution": [{"name": k, "count": v} for k, v in habitat_counts.most_common(10)],
        "known_vs_unknown": [
            {"name": "Known Species", "value": status_counts.get(STATUS_KNOWN, 0)},
            {
                "name": "Potentially Unknown / Review",
                "value": status_counts.get(STATUS_UNKNOWN, 0) + status_counts.get(STATUS_REVIEW, 0),
            },
            {"name": "Ambiguous", "value": status_counts.get(STATUS_AMBIGUOUS, 0)},
            {"name": "Environmental Noise", "value": status_counts.get(STATUS_NOISE, 0)},
        ],
        "temporal_trends": list(temporal.values()),
        "hourly_activity": hourly_buckets,
        "ecological_insights": insights,
    }


def get_discoveries_payload_readonly(db: Session, cluster_method: str = "dbscan") -> Dict[str, Any]:
    """Read-only discoveries view: computes cluster preview in memory without mutating the DB."""
    unfamiliar_statuses = {STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW}
    computed = _compute_clusters_in_memory(db, method=cluster_method)
    assignments = computed["assignments"]

    unfamiliar_obs = (
        db.query(Observation)
        .options(joinedload(Observation.investigation), joinedload(Observation.ecological_metadata))
        .filter(Observation.classification_status.in_(unfamiliar_statuses))
        .order_by(Observation.novelty_score.desc(), Observation.timestamp.desc())
        .all()
    )

    cluster_map: Dict[str, Dict[str, Any]] = {
        c["cluster_id"]: dict(c) for c in computed["clusters"]
    }
    serialized_obs = []
    for obs in unfamiliar_obs:
        preview_cid = assignments.get(obs.id, obs.cluster_id)
        if preview_cid and preview_cid in cluster_map:
            cluster_map[preview_cid].setdefault("sample_labels", []).append(obs.predicted_species)
            cluster_map[preview_cid].setdefault("statuses", []).append(obs.classification_status)
        item = serialize_observation(obs)
        # Overlay preview cluster_id only in the JSON response copy (never mutates ORM/DB!)
        item["cluster_id"] = preview_cid
        item["persisted_cluster_id"] = obs.cluster_id
        serialized_obs.append(item)

    return {
        "total_unfamiliar": len(unfamiliar_obs),
        "persisted": False,
        "cluster_method_audio": computed["audio_res"].get("method"),
        "cluster_method_image": computed["image_res"].get("method"),
        "clusters": list(cluster_map.values()),
        "observations": serialized_obs,
        "scientific_disclaimer": (
            "EcoSage AI NEVER declares a newly discovered species automatically. "
            "Clusters represent statistically recurring 'Potential Unknown Biological Observations' "
            "requiring taxonomic review and field validation."
        ),
    }


def get_discoveries_payload(db: Session, cluster_method: str = "dbscan") -> Dict[str, Any]:
    """Explicit cluster recomputation: persists updated cluster_id values to SQLite."""
    unfamiliar_statuses = {STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW}
    clustering = recompute_clusters(db, method=cluster_method)

    unfamiliar_obs = (
        db.query(Observation)
        .options(joinedload(Observation.investigation), joinedload(Observation.ecological_metadata))
        .filter(Observation.classification_status.in_(unfamiliar_statuses))
        .order_by(Observation.novelty_score.desc(), Observation.timestamp.desc())
        .all()
    )

    cluster_map: Dict[str, Dict[str, Any]] = {c["cluster_id"]: c for c in clustering["clusters"]}
    for obs in unfamiliar_obs:
        if obs.cluster_id and obs.cluster_id in cluster_map:
            cluster_map[obs.cluster_id].setdefault("sample_labels", []).append(obs.predicted_species)
            cluster_map[obs.cluster_id].setdefault("statuses", []).append(obs.classification_status)

    return {
        "total_unfamiliar": len(unfamiliar_obs),
        "persisted": True,
        "cluster_method_audio": clustering["audio_clustering"].get("method"),
        "cluster_method_image": clustering["image_clustering"].get("method"),
        "clusters": list(cluster_map.values()),
        "observations": [serialize_observation(o) for o in unfamiliar_obs],
        "scientific_disclaimer": (
            "EcoSage AI NEVER declares a newly discovered species automatically. "
            "Clusters represent statistically recurring 'Potential Unknown Biological Observations' "
            "requiring taxonomic review and field validation."
        ),
    }


def seed_labeled_sample_data(db: Session) -> Dict[str, Any]:
    """Insert clearly labeled SAMPLE demonstration records so users can explore charts,
    clustering, and investigations before uploading field recordings.
    NEVER masquerades as real AI output — every row has is_sample_data=True.
    """
    existing = db.query(Observation).filter(Observation.is_sample_data == True).count()  # noqa: E712
    if existing > 0:
        return {"inserted": 0, "message": f"{existing} labeled sample record(s) already loaded."}

    now = datetime.now(timezone.utc)
    samples = [
        # (offset_hours, type, label, cat, conf, status, novelty, anom, habitat, loc, temp, cond, vec, note)
        (140, "audio", "[SAMPLE] Bird vocalization (Highland forest)", "biological", 0.84, STATUS_KNOWN, 0.14, 0.11, "Shola Forest", "Nilgiri Hills – Sector A", 16.4, "Misty dawn", [0.1, 0.2, 0.3, 0.1, 0.2, 0.1], "Sample baseline acoustic record for dashboard demonstration."),
        (120, "image", "[SAMPLE] Indian gaur (Reference demo)", "wildlife", 0.89, STATUS_KNOWN, 0.09, 0.08, "Montane Grassland", "Ooty Ridge Cam-04", 19.2, "Partly cloudy", [0.8, 0.1, 0.2, 0.7, 0.3, 0.1], "Sample camera-trap demonstration record."),
        (98, "audio", "[SAMPLE] Rain & wind canopy noise", "environmental_noise", 0.91, STATUS_NOISE, 0.12, 0.10, "Shola Forest", "Nilgiri Hills – Sector B", 14.8, "Heavy rain", [0.9, 0.8, 0.7, 0.9, 0.8, 0.9], "Sample environmental noise baseline."),
        (76, "audio", "[SAMPLE] Unfamiliar nocturnal harmonic call", "biological", 0.24, STATUS_UNKNOWN, 0.82, 0.78, "Cloud Forest", "Avalanche Reserve – Acoustic 02", 12.1, "Night fog", [0.42, 0.91, 0.15, 0.88, 0.33, 0.95], "Recurring high-frequency harmonic call unlike baseline. Potential Unknown Biological Observation."),
        (60, "audio", "[SAMPLE] Unfamiliar nocturnal harmonic call (Repeat)", "biological", 0.26, STATUS_UNKNOWN, 0.80, 0.76, "Cloud Forest", "Avalanche Reserve – Acoustic 02", 11.7, "Calm night", [0.44, 0.89, 0.17, 0.86, 0.31, 0.93], "Second recording matching anomalous acoustic cluster. Requires expert spectrogram inspection."),
        (48, "audio", "[SAMPLE] Unfamiliar nocturnal harmonic call (Repeat 3)", "biological", 0.22, STATUS_UNKNOWN, 0.85, 0.81, "Cloud Forest", "Upper Bhavani – Acoustic 05", 11.2, "Clear night", [0.41, 0.93, 0.14, 0.90, 0.35, 0.96], "Third recurring call in similar habitat band."),
        (36, "image", "[SAMPLE] Low-light small mammal silhouette", "wildlife", 0.29, STATUS_UNKNOWN, 0.74, 0.69, "Riparian Corridor", "Pykara Stream Cam-09", 13.5, "Nocturnal IR", [0.15, 0.72, 0.64, 0.22, 0.88, 0.41], "Nocturnal IR frame with partial occlusion. Potential Unknown Biological Observation pending biologist review."),
        (24, "image", "[SAMPLE] Partial amphibian dorsal pattern", "wildlife", 0.37, STATUS_AMBIGUOUS, 0.62, 0.54, "Wetland Margin", "Cairn Hill Transect 3", 15.9, "Post-rain humid", [0.21, 0.66, 0.59, 0.28, 0.79, 0.45], "Intermediate confidence visual observation; requires macro photography follow-up."),
        (14, "audio", "[SAMPLE] High-confidence owl call w/ unusual timbre", "biological", 0.71, STATUS_REVIEW, 0.58, 0.73, "Shola Forest", "Doddabetta Edge – Acoustic 01", 10.6, "Light breeze", [0.55, 0.31, 0.88, 0.49, 0.22, 0.77], "High classification score but anomalous spectral distance; flagged for scientific verification."),
        (6, "image", "[SAMPLE] Malabar whistling thrush (Demo)", "bird", 0.82, STATUS_KNOWN, 0.16, 0.13, "Riparian Corridor", "Pykara Stream Cam-02", 18.0, "Morning sun", [0.75, 0.18, 0.25, 0.68, 0.28, 0.15], "Sample known avian sighting for analytics preview."),
    ]

    for idx, row in enumerate(samples):
        (hrs, mtype, label, cat, conf, status, nov, anom, hab, loc, temp, cond, vec, note) = row
        obs = Observation(
            observation_type=mtype,
            file_path=f"sample://{mtype}/demo_{idx + 1}",
            original_filename=f"SAMPLE_{mtype}_{idx + 1}",
            predicted_species=label,
            predicted_category=cat,
            confidence=conf,
            classification_status=status,
            novelty_score=nov,
            anomaly_score=anom,
            timestamp=now - timedelta(hours=hrs),
            model_used="SAMPLE DEMONSTRATION DATA (Not Live Model Inference)",
            model_status="sample_data",
            is_sample_data=True,
            explanation=f"[SAMPLE DATA] {note}",
            feature_vector_json=json.dumps(vec),
            analysis_details_json=json.dumps({
                "is_sample_data": True,
                "limitation_note": "Demonstration sample record loaded explicitly for UI/analytics walkthrough. Not generated from an uploaded file.",
            }),
        )
        db.add(obs)
        db.flush()

        _create_ecological_metadata(db, obs.id, hab, loc, temp, cond)

        if status in (STATUS_UNKNOWN, STATUS_AMBIGUOUS, STATUS_REVIEW):
            inv = Investigation(
                observation_id=obs.id,
                priority="Critical" if nov >= 0.8 else ("High" if nov >= 0.65 else "Medium"),
                review_status="Pending Review",
                detection_method="Sample Novelty Pipeline Demo",
                scientific_notes="",
            )
            db.add(inv)

    db.commit()
    recompute_clusters(db)
    return {"inserted": len(samples), "message": f"Loaded {len(samples)} clearly labeled sample records."}


def clear_sample_data(db: Session) -> Dict[str, Any]:
    rows = db.query(Observation).filter(Observation.is_sample_data == True).all()  # noqa: E712
    count = len(rows)
    for r in rows:
        db.delete(r)
    db.commit()
    return {"deleted": count, "message": f"Removed {count} labeled sample record(s)."}

