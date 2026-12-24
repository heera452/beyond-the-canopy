"""Uncertainty estimation and feature-space anomaly detection using Isolation Forest
and distance-based analysis.

IMPORTANT:
Low confidence or statistical novelty NEVER proves a newly discovered species.
All unfamiliar biological signals are labeled as 'Potential Unknown Biological Observation'
pending scientific verification.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ai.config import (
    AMBIGUOUS_CONFIDENCE_THRESHOLD,
    KNOWN_CONFIDENCE_THRESHOLD,
    NOISE_CONFIDENCE_THRESHOLD,
    NOVELTY_CONTAMINATION,
    STATUS_AMBIGUOUS,
    STATUS_KNOWN,
    STATUS_NOISE,
    STATUS_REVIEW,
    STATUS_UNKNOWN,
)


def evaluate_novelty(
    predicted_category: str,
    confidence: float,
    feature_vector: Optional[List[float]],
    reference_vectors: List[List[float]],
    is_fallback_model: bool = False,
    biological_probability: Optional[float] = None,
    noise_probability: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate observation novelty using:
    1) Confidence threshold gating (strictly distinct from species ID)
    2) Distance-to-baseline centroid (when ≥ 3 compatible baseline vectors exist)
    3) Isolation Forest anomaly detection (when ≥ 6 compatible baseline vectors exist)
    """
    reasons: List[str] = []
    anomaly_score = 0.0
    is_feature_anomaly = False
    distance_zscore = None
    detector_method = "Confidence Threshold Gate"

    # Filter compatible reference vectors with exact same dimensionality
    valid_refs: List[List[float]] = []
    if feature_vector and len(feature_vector) > 0:
        dim = len(feature_vector)
        valid_refs = [v for v in reference_vectors if isinstance(v, list) and len(v) == dim]

    if feature_vector and len(valid_refs) >= 3:
        try:
            ref_mat = np.array(valid_refs, dtype=np.float64)
            target = np.array(feature_vector, dtype=np.float64).reshape(1, -1)

            scaler = StandardScaler()
            ref_scaled = scaler.fit_transform(ref_mat)
            target_scaled = scaler.transform(target)

            # Euclidean distance to baseline centroid compared against baseline spread
            centroid = np.mean(ref_scaled, axis=0)
            ref_dists = np.linalg.norm(ref_scaled - centroid, axis=1)
            target_dist = float(np.linalg.norm(target_scaled[0] - centroid))
            dist_mean = float(np.mean(ref_dists))
            dist_std = float(np.std(ref_dists)) + 1e-6
            distance_zscore = round((target_dist - dist_mean) / dist_std, 3)

            if distance_zscore > 2.0:
                reasons.append(
                    f"Feature vector lies {distance_zscore:.2f}σ beyond the modality baseline centroid."
                )

            if len(valid_refs) >= 6:
                iso = IsolationForest(
                    n_estimators=100,
                    contamination=min(0.45, max(0.05, NOVELTY_CONTAMINATION)),
                    random_state=42,
                )
                iso.fit(ref_scaled)
                raw_score = float(-iso.decision_function(target_scaled)[0])  # higher => more anomalous
                # Normalize roughly into [0, 1]
                anomaly_score = round(float(max(0.0, min(1.0, 0.5 + raw_score))), 3)
                pred_flag = int(iso.predict(target_scaled)[0])
                is_feature_anomaly = pred_flag == -1 or (distance_zscore is not None and distance_zscore > 2.2)
                detector_method = f"Confidence Gate + Isolation Forest (n={len(valid_refs)} baseline)"
                if pred_flag == -1:
                    reasons.append(
                        f"Isolation Forest flagged observation as statistical outlier (anomaly score {anomaly_score:.2f})."
                    )
            else:
                anomaly_score = round(float(max(0.0, min(1.0, (distance_zscore + 1.0) / 4.0))), 3)
                is_feature_anomaly = distance_zscore > 2.2
                detector_method = f"Confidence Gate + Centroid Distance (n={len(valid_refs)} baseline; need ≥6 for Isolation Forest)"
        except Exception:
            reasons.append("Feature-space novelty check skipped due to numerical instability.")
    else:
        detector_method = (
            f"Confidence Threshold Gate (n={len(valid_refs)} baseline samples; need ≥6 for Isolation Forest)"
        )

    # Status assignment logic (carefully separating noise, known, ambiguous, potentially unknown)
    is_noise_category = predicted_category == "environmental_noise"
    is_bio_category = predicted_category in ("biological", "bird", "wildlife", "domestic_animal")
    is_habitat_or_non = predicted_category in ("habitat_flora", "non_wildlife_or_object")

    bio_p = biological_probability if biological_probability is not None else (confidence if is_bio_category else 0.0)
    noise_p = noise_probability if noise_probability is not None else (confidence if is_noise_category else 0.0)

    if is_noise_category and noise_p >= NOISE_CONFIDENCE_THRESHOLD and not is_feature_anomaly:
        status = STATUS_NOISE
        priority = "Low"
        reasons.append(
            f"Classified as environmental/background noise (noise score {noise_p:.2f} ≥ threshold {NOISE_CONFIDENCE_THRESHOLD:.2f})."
        )
    elif is_fallback_model:
        # Never claim Known Species from heuristic fallback alone
        if is_noise_category and noise_p >= 0.60:
            status = STATUS_NOISE
            priority = "Low"
            reasons.append("Acoustic energy/spectral heuristics strongly indicate broadband or ambient noise.")
        elif bio_p >= 0.60 or is_feature_anomaly:
            status = STATUS_UNKNOWN
            priority = "High" if is_feature_anomaly else "Medium"
            reasons.append(
                "Pretrained species model is offline; structured biological candidate flagged as a Potential Unknown Biological Observation pending model/expert review."
            )
        else:
            status = STATUS_AMBIGUOUS
            priority = "Medium"
            reasons.append("Pretrained classifier unavailable; signal structure is ambiguous.")
    elif is_bio_category and confidence >= KNOWN_CONFIDENCE_THRESHOLD and not is_feature_anomaly:
        status = STATUS_KNOWN
        priority = "Low"
        reasons.append(
            f"Prediction confidence ({confidence:.2f}) meets known-species threshold ({KNOWN_CONFIDENCE_THRESHOLD:.2f}) without feature anomaly."
        )
    elif is_bio_category and confidence >= KNOWN_CONFIDENCE_THRESHOLD and is_feature_anomaly:
        status = STATUS_REVIEW
        priority = "High"
        reasons.append(
            "Model confidence is high, yet feature-space anomaly detection flagged unusual signal characteristics — requires scientific review."
        )
    elif (is_bio_category or predicted_category == "unknown") and (
        confidence < AMBIGUOUS_CONFIDENCE_THRESHOLD or is_feature_anomaly
    ):
        status = STATUS_UNKNOWN
        priority = "Critical" if (is_feature_anomaly and confidence < AMBIGUOUS_CONFIDENCE_THRESHOLD) else "High"
        reasons.append(
            f"Low classification confidence ({confidence:.2f} < {AMBIGUOUS_CONFIDENCE_THRESHOLD:.2f}) or high feature novelty indicates a Potential Unknown Biological Observation."
        )
    elif is_habitat_or_non and confidence >= KNOWN_CONFIDENCE_THRESHOLD:
        status = STATUS_REVIEW if is_feature_anomaly else STATUS_AMBIGUOUS
        priority = "Low"
        reasons.append(
            "Observation matches habitat/flora or non-wildlife class rather than a target animal or bird species."
        )
    else:
        status = STATUS_AMBIGUOUS
        priority = "Medium"
        reasons.append(
            f"Intermediate confidence ({confidence:.2f}) between ambiguous ({AMBIGUOUS_CONFIDENCE_THRESHOLD:.2f}) and known ({KNOWN_CONFIDENCE_THRESHOLD:.2f}) thresholds."
        )

    # Combine confidence uncertainty + feature anomaly into a unified novelty score [0, 1]
    uncertainty_score = max(0.0, min(1.0, 1.0 - confidence))
    combined_novelty = round(
        (0.55 * uncertainty_score + 0.45 * anomaly_score) if len(valid_refs) >= 3 else uncertainty_score,
        3,
    )

    return {
        "classification_status": status,
        "investigation_priority": priority,
        "novelty_score": combined_novelty,
        "anomaly_score": anomaly_score,
        "distance_zscore": distance_zscore,
        "is_feature_anomaly": is_feature_anomaly,
        "baseline_sample_count": len(valid_refs),
        "detector_method": detector_method,
        "novelty_reasons": reasons,
        "scientific_disclaimer": (
            "A 'Potentially Unknown' flag indicates statistical novelty or low model confidence — "
            "NOT proof of an undiscovered species. Scientific verification is required."
        ),
    }

