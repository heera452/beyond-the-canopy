"""Shared configuration and scientific constants for Mission 02: The Ghost Population."""
from __future__ import annotations

from pathlib import Path

GHOST_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = GHOST_ROOT.parent
DATA_DIR = GHOST_ROOT / "data"
PROCESSED_DIR = GHOST_ROOT / "processed"
MODELS_DIR = GHOST_ROOT / "models"
MODEL_ARTIFACTS_DIR = MODELS_DIR / "artifacts"
RESULTS_DIR = GHOST_ROOT / "results"

# The six immutable raw hackathon CSV files
RAW_FILES = {
    "sites": "sites.csv",
    "species": "species.csv",
    "habitat_by_wave": "habitat_by_wave.csv",
    "surveys": "surveys.csv",
    "detector_outputs": "detector_outputs.csv",
    "reference_occupancy": "reference_occupancy.csv",
}

EXPECTED_WAVES = ["W0", "W1", "W2", "W3"]
EXPECTED_REGIONS = ["CENTRAL", "NORTH", "SOUTH"]
EXPECTED_MODALITIES = ["audio", "camera"]
EXPECTED_FIRMWARES = ["F1", "F2"]
EXPECTED_TIMES_OF_DAY = ["dawn", "day", "night"]

# Field-verification optimization hard constraints
OPTIMIZATION_BUDGET = 30
MIN_SITES_PER_REGION = 2

# Reproducibility seed
RANDOM_SEED = 42


def ensure_dirs() -> None:
    """Create output directories if missing without touching raw data."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
