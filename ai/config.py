"""Shared configuration for EcoSage AI pipelines."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

# Confidence & Novelty thresholds
KNOWN_CONFIDENCE_THRESHOLD = float(os.getenv("KNOWN_CONFIDENCE_THRESHOLD", "0.55"))
AMBIGUOUS_CONFIDENCE_THRESHOLD = float(os.getenv("AMBIGUOUS_CONFIDENCE_THRESHOLD", "0.30"))
NOISE_CONFIDENCE_THRESHOLD = float(os.getenv("NOISE_CONFIDENCE_THRESHOLD", "0.45"))
NOVELTY_CONTAMINATION = float(os.getenv("NOVELTY_CONTAMINATION", "0.20"))

# Model identifiers
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME", "resnet50")
AUDIO_MODEL_NAME = os.getenv("AUDIO_MODEL_NAME", "MIT/ast-finetuned-audioset-10-10-0.4593")
ENABLE_HF_AUDIO_MODEL = os.getenv("ENABLE_HF_AUDIO_MODEL", "true").lower() in ("1", "true", "yes")

# Classification status constants
STATUS_KNOWN = "Known Species"
STATUS_UNKNOWN = "Potentially Unknown"
STATUS_NOISE = "Environmental Noise"
STATUS_AMBIGUOUS = "Ambiguous Observation"
STATUS_REVIEW = "Requires Scientific Review"

