"""Confidence-aware evidence fusion combining audio, vision, and ecological metadata.

Design principles:
- Handles audio-only, image-only, and explicitly paired multimodal events.
- NEVER assumes separate uploads belong to the same animal unless explicitly linked.
- Surfaces agreements and disagreements transparently.
- Handles missing ecological metadata safely without fabricating environmental readings.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _extract_modality_evidence(result: Optional[Dict[str, Any]], modality: str) -> Optional[Dict[str, Any]]:
    if not result:
        return None
    model_status = result.get("model_status")
    is_fallback = bool(
        result.get("is_fallback") is True
        or model_status in ("fallback_heuristic_only", "fallback_features_only", "sample_data")
    )
    return {
        "modality": modality,
        "predicted_label": result.get("predicted_label", "Unknown"),
        "category": result.get("category", "other"),
        "confidence": round(float(result.get("confidence", 0.0) or 0.0), 4),
        "detected_animal": result.get("detected_animal"),
        "detected_sound": result.get("detected_sound"),
        "model_status": model_status,
        "is_fallback": is_fallback,
    }


def fuse_evidence(
    audio_result: Optional[Dict[str, Any]] = None,
    image_result: Optional[Dict[str, Any]] = None,
    ecological_metadata: Optional[Dict[str, Any]] = None,
    explicitly_paired: bool = False,
) -> Dict[str, Any]:
    """Combine available evidence modalities with explicit disagreement handling."""
    meta = ecological_metadata or {}
    has_meta = any(
        meta.get(k) not in (None, "", "Unknown")
        for k in ("habitat", "location", "temperature", "environmental_conditions")
    )

    audio_ev = _extract_modality_evidence(audio_result, "audio")
    image_ev = _extract_modality_evidence(image_result, "image")

    available_modalities: List[str] = []
    if audio_ev:
        available_modalities.append("audio")
    if image_ev:
        available_modalities.append("image")
    if has_meta:
        available_modalities.append("ecological_metadata")

    if not audio_ev and not image_ev:
        return {
            "mode": "none",
            "available_modalities": available_modalities,
            "fused_prediction": None,
            "fused_confidence": 0.0,
            "agreement_status": "no_signal_modalities",
            "explanation": "No audio or image evidence provided for fusion.",
            "metadata_used": has_meta,
            "audio_evidence": None,
            "image_evidence": None,
        }

    # Single modality: Audio only
    if audio_ev and not image_ev:
        a_conf = float(audio_ev["confidence"])
        a_label = audio_ev["predicted_label"]
        meta_note = _summarize_metadata(meta) if has_meta else "No ecological metadata supplied."
        fallback_note = (
            " Note: audio relied on heuristic fallback rather than a loaded pretrained classifier."
            if audio_ev["is_fallback"]
            else ""
        )
        return {
            "mode": "audio_only",
            "available_modalities": available_modalities,
            "fused_prediction": a_label,
            "fused_confidence": round(a_conf, 4),
            "agreement_status": "insufficient_evidence" if audio_ev["is_fallback"] else "single_modality",
            "explanation": (
                f"Evidence relies solely on bio-acoustic analysis ('{a_label}', confidence {a_conf:.2f}). "
                f"{meta_note}{fallback_note} Pair with camera-trap imagery from the same event to corroborate taxon identity."
            ),
            "metadata_used": has_meta,
            "audio_evidence": audio_ev,
            "image_evidence": None,
        }

    # Single modality: Image only
    if image_ev and not audio_ev:
        v_conf = float(image_ev["confidence"])
        v_label = image_ev["predicted_label"]
        meta_note = _summarize_metadata(meta) if has_meta else "No ecological metadata supplied."
        fallback_note = (
            " Note: image relied on fallback visual descriptors rather than a loaded pretrained classifier."
            if image_ev["is_fallback"]
            else ""
        )
        return {
            "mode": "image_only",
            "available_modalities": available_modalities,
            "fused_prediction": v_label,
            "fused_confidence": round(v_conf, 4),
            "agreement_status": "insufficient_evidence" if image_ev["is_fallback"] else "single_modality",
            "explanation": (
                f"Evidence relies solely on visual analysis ('{v_label}', confidence {v_conf:.2f}). "
                f"{meta_note}{fallback_note} Pair with co-located audio from the same recording event to strengthen confidence."
            ),
            "metadata_used": has_meta,
            "audio_evidence": None,
            "image_evidence": image_ev,
        }

    # Both modalities provided — verify explicit pairing safeguard!
    assert audio_ev is not None and image_ev is not None
    if not explicitly_paired:
        return {
            "mode": "unpaired_warning",
            "available_modalities": available_modalities,
            "fused_prediction": "Unfused — Modalities Not Verified as Same Event",
            "fused_confidence": 0.0,
            "agreement_status": "unverified_pairing",
            "explanation": (
                "Both audio and image analyses were supplied, but no verified event link confirms "
                "they capture the same individual or recording event. EcoSage AI refuses to blindly "
                "merge unrelated observations."
            ),
            "metadata_used": has_meta,
            "audio_evidence": audio_ev,
            "image_evidence": image_ev,
        }

    a_label = str(audio_ev["predicted_label"])
    a_cat = str(audio_ev["category"])
    a_conf = float(audio_ev["confidence"])
    a_animal = audio_ev.get("detected_animal")
    a_sound = audio_ev.get("detected_sound")

    v_label = str(image_ev["predicted_label"])
    v_cat = str(image_ev["category"])
    v_conf = float(image_ev["confidence"])
    v_animal = image_ev.get("detected_animal")

    # Confidence-aware weighting
    total_w = max(a_conf + v_conf, 1e-6)
    w_audio = a_conf / total_w
    w_vision = v_conf / total_w

    # Semantic agreement check (strip parenthetical tags and ignore generic non-taxon words)
    import re
    GENERIC_TOKENS = {
        "the", "and", "with", "for", "from", "signal", "observation", "model",
        "pretrained", "offline", "unclassified", "unidentified", "ambiguous",
        "unknown", "heuristic", "acoustic", "visual", "audio", "image",
        "sample", "demo", "reference", "pattern", "repeat", "call", "species",
        "wildlife", "animal", "animals", "wild", "bio", "noise", "ambient",
        "environmental", "low", "high", "light", "energy", "potential", "none",
    }

    def _taxon_tokens(*labels: Optional[str]) -> set:
        tokens = set()
        for lbl in labels:
            if not lbl:
                continue
            cleaned = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(lbl).lower())
            tokens.update(w for w in re.findall(r"[a-z]{3,}", cleaned) if w not in GENERIC_TOKENS)
        return tokens

    a_tokens = _taxon_tokens(a_label, a_animal)
    v_tokens = _taxon_tokens(v_label, v_animal)
    is_either_fallback = bool(
        audio_ev["is_fallback"]
        or image_ev["is_fallback"]
        or "offline" in a_label.lower()
        or "offline" in v_label.lower()
        or a_cat == "unknown"
        or v_cat == "unknown"
    )
    label_overlap = bool(a_tokens & v_tokens) and not is_either_fallback
    same_bio_domain = (a_cat == "biological" and v_cat in ("bird", "wildlife", "domestic_animal"))
    noise_vs_wildlife = (a_cat == "environmental_noise" and v_cat in ("bird", "wildlife", "domestic_animal"))

    if is_either_fallback:
        agreement = "insufficient_evidence"
        fused_label = f"Pending Pretrained Models ({a_label} + {v_label})"
        fused_conf = round(min(a_conf, v_conf), 4)
        reason = (
            "One or both observations used fallback/heuristic/sample mode rather than a loaded "
            "pretrained classifier (audio model_status="
            f"'{audio_ev['model_status']}', image model_status='{image_ev['model_status']}'). "
            "Signal-level metadata is preserved, but taxon-level agreement cannot be confirmed."
        )
    elif label_overlap:
        agreement = "strong_agreement"
        fused_label = v_label if v_conf >= a_conf else a_label
        fused_conf = round(min(0.99, (w_audio * a_conf + w_vision * v_conf) * 1.12), 4)
        sound_note = f" (sound: '{a_sound}')" if a_sound else ""
        reason = (
            f"Audio ('{a_label}'{sound_note}, {a_conf:.2f}) and image ('{v_label}', {v_conf:.2f}) show direct "
            "taxon overlap — fused confidence boosted moderately."
        )
    elif same_bio_domain:
        agreement = "partial_agreement"
        fused_label = v_label if v_conf >= a_conf else a_label
        fused_conf = round(w_audio * a_conf + w_vision * v_conf, 4)
        reason = (
            f"Audio indicates a biological acoustic event ('{a_label}', {a_conf:.2f}) while vision "
            f"detects '{v_label}' ({v_conf:.2f}). Broadly consistent, but fine-grained labels differ "
            "(AST uses coarse AudioSet classes while vision uses ImageNet-1K)."
        )
    elif noise_vs_wildlife:
        agreement = "modality_conflict"
        fused_label = f"Conflict: Image '{v_label}' vs Audio '{a_label}'"
        fused_conf = round(min(a_conf, v_conf) * 0.85, 4)
        reason = (
            f"Conflict detected: camera-trap image suggests wildlife ('{v_label}', {v_conf:.2f}), "
            f"but audio is dominated by environmental noise ('{a_label}', {a_conf:.2f}). Possible silent "
            "subject, distant mic, or masking noise (wind/rain)."
        )
    else:
        agreement = "modality_conflict"
        fused_label = f"Uncertain Fusion ({v_label} / {a_label})"
        fused_conf = round(abs(v_conf - a_conf) * 0.5 + min(v_conf, a_conf) * 0.4, 4)
        reason = (
            f"Disagreement between audio ('{a_label}', {a_conf:.2f}) and image ('{v_label}', {v_conf:.2f}). "
            "Confidence downgraded; manual ecological review recommended."
        )

    meta_note = _summarize_metadata(meta) if has_meta else "No ecological metadata supplied."
    return {
        "mode": "multimodal_paired",
        "available_modalities": available_modalities,
        "weights": {"audio": round(w_audio, 3), "image": round(w_vision, 3)},
        "fused_prediction": fused_label,
        "fused_confidence": fused_conf,
        "agreement_status": agreement,
        "explanation": f"{reason} {meta_note}",
        "metadata_used": has_meta,
        "audio_evidence": audio_ev,
        "image_evidence": image_ev,
    }


def _summarize_metadata(meta: Dict[str, Any]) -> str:
    parts = []
    if meta.get("habitat"):
        parts.append(f"Habitat: {meta['habitat']}")
    if meta.get("location"):
        parts.append(f"Location: {meta['location']}")
    if meta.get("temperature") is not None and meta.get("temperature") != "":
        parts.append(f"Temp: {meta['temperature']}°C")
    if meta.get("environmental_conditions"):
        parts.append(f"Conditions: {meta['environmental_conditions']}")
    return f"Ecological context ({', '.join(parts)})." if parts else "No ecological metadata supplied."

