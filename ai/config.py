"""Shared configuration for EcoSage AI pipelines."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load local .env if present without ever overriding host/Render environment variables
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env", override=False)
except Exception:
    pass


def parse_bool_env(raw_value: str | None, default: bool = True) -> bool:
    """Safely parse boolean environment variables, tolerating whitespace/quotes."""
    if raw_value is None:
        return default
    cleaned = raw_value.strip().strip('"').strip("'").lower()
    if cleaned == "":
        return default
    if cleaned in ("1", "true", "yes", "on"):
        return True
    if cleaned in ("0", "false", "no", "off"):
        return False
    return default


def is_hf_audio_model_enabled() -> bool:
    """Return whether HuggingFace AST loading is enabled based on current env."""
    return parse_bool_env(os.getenv("ENABLE_HF_AUDIO_MODEL"), default=True)


# Confidence & Novelty thresholds
KNOWN_CONFIDENCE_THRESHOLD = float(os.getenv("KNOWN_CONFIDENCE_THRESHOLD", "0.55"))
AMBIGUOUS_CONFIDENCE_THRESHOLD = float(os.getenv("AMBIGUOUS_CONFIDENCE_THRESHOLD", "0.30"))
NOISE_CONFIDENCE_THRESHOLD = float(os.getenv("NOISE_CONFIDENCE_THRESHOLD", "0.45"))
NOVELTY_CONTAMINATION = float(os.getenv("NOVELTY_CONTAMINATION", "0.20"))

# Model identifiers
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME", "resnet50")
AUDIO_MODEL_NAME = os.getenv("AUDIO_MODEL_NAME", "MIT/ast-finetuned-audioset-10-10-0.4593")
ENABLE_HF_AUDIO_MODEL = is_hf_audio_model_enabled()

# Classification status constants
STATUS_KNOWN = "Known Species"
STATUS_UNKNOWN = "Potentially Unknown"
STATUS_NOISE = "Environmental Noise"
STATUS_AMBIGUOUS = "Ambiguous Observation"
STATUS_REVIEW = "Requires Scientific Review"

