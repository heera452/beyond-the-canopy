"""Transparent, scientifically grounded explanations for audio and visual predictions."""
from __future__ import annotations

from typing import Any, Dict, List


def build_audio_explanation(
    classification: Dict[str, Any],
    audio_features: Dict[str, Any],
    novelty: Dict[str, Any],
    bio_heuristic: Dict[str, Any],
) -> str:
    parts: List[str] = []
    parts.append(
        f"Input: Audio recording analyzed via {classification.get('model_used', 'acoustic pipeline')}."
    )
    if classification.get("detected_animal") or classification.get("detected_sound"):
        animal_str = classification.get("detected_animal") or "None detected"
        if classification.get("animal_inferred_from_sound") and classification.get("detected_animal"):
            animal_str += " (inferred from vocalization)"
        sound_str = classification.get("detected_sound") or "None detected"
        parts.append(
            f"Detected animal: {animal_str} ({float(classification.get('detected_animal_confidence', 0.0)) * 100:.1f}%). "
            f"Detected sound: {sound_str} ({float(classification.get('detected_sound_confidence', 0.0)) * 100:.1f}%)."
        )
    parts.append(
        f"Top output: '{classification.get('predicted_label', 'Unknown')}' "
        f"(confidence: {float(classification.get('confidence', 0.0)) * 100:.1f}%, "
        f"status: {novelty.get('classification_status', 'Ambiguous Observation')})."
    )
    parts.append(
        f"Contributing acoustic features: spectral centroid {audio_features.get('spectral_centroid_hz', 0):.0f} Hz, "
        f"dominant freq {audio_features.get('dominant_frequency_hz', 0):.0f} Hz, "
        f"harmonic ratio {audio_features.get('harmonic_ratio', 0):.2f}, "
        f"spectral flatness {audio_features.get('spectral_flatness', 0):.3f}, "
        f"estimated SNR {audio_features.get('estimated_snr_db', 0):.1f} dB. "
        f"Signal heuristic: {bio_heuristic.get('signal_type', 'Unknown')}."
    )
    if novelty.get("novelty_reasons"):
        parts.append("Flagging rationale: " + " ".join(novelty["novelty_reasons"]))
    if classification.get("limitation_note"):
        parts.append(f"Model limitation: {classification['limitation_note']}")

    status = novelty.get("classification_status")
    if status in ("Potentially Unknown", "Requires Scientific Review"):
        parts.append(
            "Recommended action: Review spectrogram manually, cross-check regional acoustic archives "
            "(e.g., Xeno-canto / BirdCLEF), and log co-located habitat notes before verification."
        )
    elif status == "Environmental Noise":
        parts.append(
            "Recommended action: Archive as ambient baseline; no targeted species investigation required."
        )
    else:
        parts.append(
            "Recommended action: Retain in biodiversity registry; confirm rare sightings with field experts."
        )
    return " ".join(parts)


def build_image_explanation(
    classification: Dict[str, Any],
    image_metadata: Dict[str, Any],
    image_metrics: Dict[str, Any],
    quality_notes: List[str],
    novelty: Dict[str, Any],
) -> str:
    parts: List[str] = []
    parts.append(
        f"Input: Image ({image_metadata.get('width', '?')}×{image_metadata.get('height', '?')} px, "
        f"{image_metadata.get('format', 'UNKNOWN')}) analyzed via {classification.get('model_used', 'vision pipeline')}."
    )
    if classification.get("detected_animal"):
        parts.append(
            f"Detected animal: '{classification['detected_animal']}' "
            f"({classification.get('animal_group', 'Animal')}, "
            f"{float(classification.get('detected_animal_confidence', 0.0)) * 100:.1f}%)."
        )
    parts.append(
        f"Top output: '{classification.get('predicted_label', 'Unknown')}' "
        f"(confidence: {float(classification.get('confidence', 0.0)) * 100:.1f}%, "
        f"status: {novelty.get('classification_status', 'Ambiguous Observation')})."
    )
    parts.append(
        f"Visual metrics: brightness {image_metrics.get('brightness', 0):.1f}/255, "
        f"contrast {image_metrics.get('contrast', 0):.1f}, "
        f"sharpness (Laplacian) {image_metrics.get('sharpness_laplacian', 0):.1f}, "
        f"vegetation coverage index {image_metrics.get('vegetation_coverage', 0):.2f}."
    )
    if quality_notes:
        parts.append("Quality notes: " + " ".join(quality_notes))
    if novelty.get("novelty_reasons"):
        parts.append("Flagging rationale: " + " ".join(novelty["novelty_reasons"]))
    if classification.get("limitation_note"):
        parts.append(f"Model limitation: {classification['limitation_note']}")

    status = novelty.get("classification_status")
    if status in ("Potentially Unknown", "Requires Scientific Review"):
        parts.append(
            "Recommended action: Inspect morphology closely, compare against iNaturalist/regional field guides, "
            "and escalate to a wildlife biologist as a Potential Unknown Biological Observation."
        )
    else:
        parts.append(
            "Recommended action: Log observation with camera-trap metadata for longitudinal population tracking."
        )
    return " ".join(parts)

