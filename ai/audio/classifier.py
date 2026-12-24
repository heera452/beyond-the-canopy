"""Pretrained audio classification using HuggingFace Audio Spectrogram Transformer (AST)
with transparent fallback to acoustic signal heuristics when weights/packages are unavailable.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ai.config import AUDIO_MODEL_NAME, is_hf_audio_model_enabled

logger = logging.getLogger(__name__)

# Lazy singleton state
_AST_MODEL = None
_AST_EXTRACTOR = None
_AST_LOAD_ERROR: Optional[str] = None
_AST_ATTEMPTED = False

# AudioSet label keyword taxonomy for ecological interpretation
BIOLOGICAL_KEYWORDS = {
    "bird", "chirp", "tweet", "squawk", "crow", "caw", "owl", "hoot", "duck", "quack",
    "goose", "chicken", "rooster", "turkey", "gobble", "cluck", "crowing", "honk",
    "pigeon", "dove", "eagle", "hawk", "woodpecker", "songbird", "fowl",
    "animal", "animals", "mammal", "wildlife", "wild animals", "livestock", "farm animals",
    "frog", "croak", "amphibian", "toad", "insect", "cricket", "cicada", "bee", "wasp",
    "fly", "housefly", "buzz", "mosquito", "butterfly", "monkey", "ape",
    "wolf", "wolves", "canidae", "howl", "fox", "deer", "bear", "lion", "lions", "tiger",
    "tigers", "roar", "roaring", "dog", "dogs", "bark", "yip", "whimper (dog)", "growl",
    "growling", "cat", "cats", "meow", "purr", "caterwaul", "horse", "neigh", "whinny",
    "cow", "cattle", "bovinae", "moo", "pig", "oink", "goat", "sheep", "bleat",
    "elephant", "whale", "dolphin", "bat", "snake", "hiss", "rodent", "rat", "squirrel",
    "chipmunk", "grunt",
}

NOISE_KEYWORDS = {
    "wind", "rustling leaves", "rain", "raindrop", "thunder", "thunderstorm", "storm",
    "water", "stream", "river", "waterfall", "ocean", "waves", "splash", "drizzle",
    "noise", "white noise", "pink noise", "static", "hum", "hiss", "silence", "background",
    "environmental noise", "vehicle", "car", "engine", "traffic", "truck", "motorcycle",
    "airplane", "aircraft", "helicopter", "siren", "horn", "construction", "chainsaw",
    "saw", "power tool", "lawn mower", "drill", "mechanical", "machine", "fan", "air conditioning",
    "train", "bus", "boat", "motor", "camera", "click", "shutter",
}

HUMAN_KEYWORDS = {
    "speech", "conversation", "talk", "voice", "laughter", "cough", "sneeze", "walk",
    "footsteps", "clap", "applause", "music", "singing", "whistle", "whisper", "shout",
    "scream", "crowd", "babble",
}


# Exact AudioSet-527 class indices verified against MIT/ast-finetuned-audioset-10-10-0.4593
ANIMAL_CLASS_IDS: Dict[int, str] = {
    74: "Dog",
    81: "Cat",
    87: "Horse",
    90: "Cow / Cattle",
    93: "Pig",
    95: "Goat",
    97: "Sheep",
    99: "Chicken / Rooster",
    102: "Turkey",
    104: "Duck",
    106: "Goose",
    109: "Lion / Tiger",
    111: "Bird",
    115: "Pigeon / Dove",
    117: "Crow",
    119: "Owl",
    122: "Dog / Wolf",
    126: "Insect",
    127: "Cricket",
    128: "Mosquito",
    129: "Fly",
    131: "Bee / Wasp",
    132: "Frog",
    134: "Snake",
    136: "Whale",
}

BROAD_ANIMAL_IDS: Dict[int, str] = {
    72: "Animal",
    73: "Domestic animal",
    86: "Livestock / Farm animal",
    98: "Fowl",
    108: "Wild animal",
}

# Exact AudioSet-527 vocalization / animal sound class IDs -> (clean sound name, associated animal)
SOUND_CLASS_TO_ANIMAL: Dict[int, Tuple[str, str]] = {
    75: ("Bark", "Dog"),
    76: ("Yip", "Dog"),
    77: ("Howl", "Dog / Wolf"),
    79: ("Growling", "Dog / Wild animal"),
    80: ("Whimper", "Dog"),
    82: ("Purr", "Cat"),
    83: ("Meow", "Cat"),
    84: ("Hiss", "Cat / Snake"),
    85: ("Caterwaul", "Cat"),
    89: ("Neigh / Whinny", "Horse"),
    91: ("Moo", "Cow / Cattle"),
    94: ("Oink", "Pig"),
    96: ("Bleat", "Goat / Sheep"),
    100: ("Cluck", "Chicken"),
    101: ("Crowing", "Rooster"),
    103: ("Gobble", "Turkey"),
    105: ("Quack", "Duck"),
    107: ("Honk", "Goose"),
    110: ("Roar", "Lion / Tiger"),
    112: ("Bird call / song", "Bird"),
    113: ("Chirp / Tweet", "Bird"),
    114: ("Squawk", "Bird"),
    118: ("Caw", "Crow"),
    120: ("Hoot", "Owl"),
    121: ("Flapping wings", "Bird"),
    130: ("Buzz", "Insect / Bee / Fly"),
    133: ("Croak", "Frog"),
    135: ("Rattle", "Snake"),
    136: ("Whale vocalization", "Whale"),
}

ANIMAL_DETECTION_FLOOR = 0.10
SOUND_DETECTION_FLOOR = 0.10


def _matches_any(lower_label: str, keywords: set) -> bool:
    return any(re.search(rf"\b{re.escape(kw)}\b", lower_label) for kw in keywords)


def _classify_audioset_label(label: str) -> str:
    lower = label.lower()
    if _matches_any(lower, BIOLOGICAL_KEYWORDS):
        return "biological"
    if _matches_any(lower, NOISE_KEYWORDS):
        return "environmental_noise"
    if _matches_any(lower, HUMAN_KEYWORDS):
        return "human_activity"
    return "other"


def _try_load_ast() -> Tuple[Any, Any, Optional[str]]:
    global _AST_MODEL, _AST_EXTRACTOR, _AST_LOAD_ERROR, _AST_ATTEMPTED
    if not is_hf_audio_model_enabled():
        return None, None, "Pretrained HF audio model disabled via ENABLE_HF_AUDIO_MODEL=false."

    if _AST_ATTEMPTED:
        return _AST_MODEL, _AST_EXTRACTOR, _AST_LOAD_ERROR

    _AST_ATTEMPTED = True
    try:
        import torch  # noqa: F401
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        logger.info("Loading pretrained audio model: %s", AUDIO_MODEL_NAME)
        _AST_EXTRACTOR = AutoFeatureExtractor.from_pretrained(AUDIO_MODEL_NAME)
        _AST_MODEL = AutoModelForAudioClassification.from_pretrained(AUDIO_MODEL_NAME)
        _AST_MODEL.eval()
        _AST_LOAD_ERROR = None
    except Exception as exc:
        _AST_LOAD_ERROR = str(exc)
        logger.warning("Could not load pretrained AST model (%s): %s", AUDIO_MODEL_NAME, exc)
        _AST_MODEL = None
        _AST_EXTRACTOR = None

    return _AST_MODEL, _AST_EXTRACTOR, _AST_LOAD_ERROR


def get_audio_model_status() -> Dict[str, Any]:
    enabled = is_hf_audio_model_enabled()
    return {
        "model_name": AUDIO_MODEL_NAME,
        "enabled": enabled,
        "loaded": _AST_MODEL is not None,
        "attempted": _AST_ATTEMPTED,
        "load_error": (
            _AST_LOAD_ERROR
            if enabled
            else (_AST_LOAD_ERROR or "Pretrained HF audio model disabled via ENABLE_HF_AUDIO_MODEL=false.")
        ),
    }


def classify_audio(
    waveform_raw: np.ndarray,
    sample_rate: int,
    bioacoustic_heuristic: Dict[str, Any],
    is_silent: bool = False,
) -> Dict[str, Any]:
    """Classify audio using pretrained AST (AudioSet-527) when available, otherwise return
    a transparent heuristic fallback without claiming species identification.
    """
    if is_silent:
        return {
            "predicted_label": "Silence / Low Energy",
            "category": "environmental_noise",
            "confidence": 0.95,
            "biological_probability": 0.0,
            "noise_probability": 0.95,
            "top_predictions": [{"label": "Silence / Low Energy", "confidence": 0.95, "category": "environmental_noise"}],
            "model_used": "Energy Threshold Gate (Librosa RMS)",
            "model_status": "signal_gate",
            "is_fallback": False,
            "limitation_note": "Recording had negligible acoustic energy; skipped deep classification.",
        }

    model, extractor, err = _try_load_ast()

    if model is not None and extractor is not None:
        try:
            import torch

            # AST expects ~10s max or standard 16kHz input
            max_samples = sample_rate * 10
            clip = waveform_raw[:max_samples] if len(waveform_raw) > max_samples else waveform_raw

            inputs = extractor(clip, sampling_rate=sample_rate, return_tensors="pt")
            with torch.inference_mode():
                outputs = model(**inputs)
                probs = torch.sigmoid(outputs.logits)[0].cpu().numpy()

            top_indices = np.argsort(probs)[::-1][:5]
            id2label = model.config.id2label

            top_preds: List[Dict[str, Any]] = []
            bio_prob_max = 0.0
            noise_prob_max = 0.0
            for idx in top_indices:
                label = str(id2label.get(int(idx), f"class_{idx}"))
                score = round(float(probs[idx]), 4)
                cat = _classify_audioset_label(label)
                top_preds.append({"label": label, "confidence": score, "category": cat})

            # Check global max biological and noise probability across all 527 classes
            for idx, score_raw in enumerate(probs):
                cat = _classify_audioset_label(str(id2label.get(int(idx), "")))
                if cat == "biological":
                    bio_prob_max = max(bio_prob_max, float(score_raw))
                elif cat == "environmental_noise":
                    noise_prob_max = max(noise_prob_max, float(score_raw))

            # Rank specific animals and specific animal vocalizations strictly from real AST logits
            animal_scores = sorted(
                (
                    {"animal": name, "confidence": round(float(probs[cid]), 4), "raw_label": str(id2label.get(cid, name))}
                    for cid, name in ANIMAL_CLASS_IDS.items()
                    if cid < len(probs)
                ),
                key=lambda x: x["confidence"],
                reverse=True,
            )
            broad_animal_scores = sorted(
                (
                    {"animal": name, "confidence": round(float(probs[cid]), 4), "raw_label": str(id2label.get(cid, name))}
                    for cid, name in BROAD_ANIMAL_IDS.items()
                    if cid < len(probs)
                ),
                key=lambda x: x["confidence"],
                reverse=True,
            )
            sound_scores = sorted(
                (
                    {
                        "sound": snd,
                        "associated_animal": assoc,
                        "confidence": round(float(probs[cid]), 4),
                        "raw_label": str(id2label.get(cid, snd)),
                    }
                    for cid, (snd, assoc) in SOUND_CLASS_TO_ANIMAL.items()
                    if cid < len(probs)
                ),
                key=lambda x: x["confidence"],
                reverse=True,
            )

            best_animal = animal_scores[0] if animal_scores else None
            best_broad = broad_animal_scores[0] if broad_animal_scores else None
            best_sound = sound_scores[0] if sound_scores else None

            detected_animal: Optional[str] = None
            detected_animal_conf: float = 0.0
            detected_sound: Optional[str] = None
            detected_sound_conf: float = 0.0
            animal_inferred_from_sound = False

            if best_animal and best_animal["confidence"] >= ANIMAL_DETECTION_FLOOR:
                detected_animal = best_animal["animal"]
                detected_animal_conf = best_animal["confidence"]
            elif best_sound and best_sound["confidence"] >= SOUND_DETECTION_FLOOR:
                detected_animal = best_sound["associated_animal"]
                detected_animal_conf = best_sound["confidence"]
                animal_inferred_from_sound = True
            elif best_broad and best_broad["confidence"] >= ANIMAL_DETECTION_FLOOR:
                detected_animal = best_broad["animal"]
                detected_animal_conf = best_broad["confidence"]

            best = top_preds[0]
            if best_sound and best_sound["confidence"] >= SOUND_DETECTION_FLOOR:
                detected_sound = best_sound["sound"]
                detected_sound_conf = best_sound["confidence"]
            else:
                detected_sound = best["label"]
                detected_sound_conf = best["confidence"]

            # Present clear combined label when an animal and sound are detected
            if detected_animal and best_sound and best_sound["confidence"] >= SOUND_DETECTION_FLOOR:
                predicted_label = f"{detected_animal} — {detected_sound}"
                category = "biological"
                confidence = round(max(detected_animal_conf, detected_sound_conf, best["confidence"]), 4)
            elif detected_animal and best["category"] != "environmental_noise":
                predicted_label = f"{detected_animal} ({detected_sound})" if detected_sound else detected_animal
                category = "biological"
                confidence = round(max(detected_animal_conf, best["confidence"]), 4)
            else:
                predicted_label = best["label"]
                category = best["category"]
                confidence = best["confidence"]

            return {
                "predicted_label": predicted_label,
                "category": category,
                "confidence": confidence,
                "detected_animal": detected_animal,
                "detected_animal_confidence": detected_animal_conf,
                "animal_inferred_from_sound": animal_inferred_from_sound,
                "detected_sound": detected_sound,
                "detected_sound_confidence": detected_sound_conf,
                "top_animal_predictions": animal_scores[:4],
                "top_sound_predictions": sound_scores[:4],
                "biological_probability": round(bio_prob_max, 4),
                "noise_probability": round(noise_prob_max, 4),
                "top_predictions": top_preds,
                "model_used": f"HuggingFace AST ({AUDIO_MODEL_NAME})",
                "model_status": "pretrained_loaded",
                "is_fallback": False,
                "limitation_note": (
                    "AudioSet-527 identifies common animals and sound types (e.g. 'Dog — Bark', "
                    "'Bird — Chirp / Tweet', 'Owl — Hoot', 'Frog — Croak', 'Lion / Tiger — Roar'), "
                    "not fine-grained scientific species names. Connect a fine-tuned BirdCLEF model for species-level ID."
                ),
            }
        except Exception as exc:
            logger.exception("AST inference failed: %s", exc)
            err = f"Inference error: {exc}"

    # Transparent fallback (NO fake species labels!)
    bio_score = float(bioacoustic_heuristic.get("bio_score", 0.5))
    noise_score = float(bioacoustic_heuristic.get("noise_score", 0.5))
    signal_type = str(bioacoustic_heuristic.get("signal_type", "Unclassified Acoustic Signal"))

    if noise_score >= 0.65:
        category = "environmental_noise"
        predicted_label = "Ambient / Environmental Noise (Acoustic Heuristic)"
        conf = round(min(0.62, noise_score * 0.8), 4)
    elif bio_score >= 0.62:
        category = "biological"
        predicted_label = "Unidentified Bio-Acoustic Signal (Pretrained Model Offline)"
        conf = round(min(0.42, bio_score * 0.55), 4)
    else:
        category = "other"
        predicted_label = "Ambiguous Acoustic Signal (Pretrained Model Offline)"
        conf = round(0.28, 4)

    return {
        "predicted_label": predicted_label,
        "category": category,
        "confidence": conf,
        "detected_animal": None,
        "detected_animal_confidence": 0.0,
        "animal_inferred_from_sound": False,
        "detected_sound": signal_type if noise_score >= 0.65 else None,
        "detected_sound_confidence": conf if noise_score >= 0.65 else 0.0,
        "top_animal_predictions": [],
        "top_sound_predictions": [],
        "biological_probability": round(bio_score, 4),
        "noise_probability": round(noise_score, 4),
        "top_predictions": [
            {"label": signal_type, "confidence": conf, "category": category},
        ],
        "model_used": "Librosa Acoustic Signal Heuristic (Fallback — No Pretrained Weights)",
        "model_status": "fallback_heuristic_only",
        "is_fallback": True,
        "limitation_note": (
            f"Pretrained audio classifier ({AUDIO_MODEL_NAME}) is not currently loaded "
            f"({err or 'offline/not installed'}). MFCC and spectral heuristics CANNOT identify species; "
            "results reflect acoustic signal structure only."
        ),
    }

