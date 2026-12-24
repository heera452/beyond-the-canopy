"""End-to-end offline orchestrator for Mission 02: The Ghost Population.

Runs inventory -> preprocessing -> occupancy modeling & bootstrap -> ecological change detection
-> exact MILP optimization, persists JSON/CSV artifacts in ghost/results/, and provides fast
cached access for FastAPI endpoints.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from ghost.models.occupancy import fit_and_predict_occupancy
from ghost.optimization.site_selector import optimize_field_verification
from ghost.services.change_detection import analyze_ecological_changes
from ghost.services.config import MIN_SITES_PER_REGION, OPTIMIZATION_BUDGET, RESULTS_DIR, ensure_dirs
from ghost.services.inventory import inspect_all_datasets
from ghost.services.preprocessing import run_preprocessing

RESULTS_JSON = RESULTS_DIR / "mission02_results.json"
PREDICTIONS_CSV = RESULTS_DIR / "site_species_wave_predictions.csv"
SELECTED_SITES_CSV = RESULTS_DIR / "selected_verification_sites.csv"
SPECIES_TRENDS_CSV = RESULTS_DIR / "species_trends.csv"

_LOCK = threading.Lock()
_CACHE: Optional[Dict[str, Any]] = None


def run_full_pipeline(n_bootstrap: int = 60, save_outputs: bool = True) -> Dict[str, Any]:
    """Execute the complete offline Mission 02 scientific pipeline and return results payload."""
    global _CACHE
    ensure_dirs()

    inventory = inspect_all_datasets()
    bundle = run_preprocessing(save_processed=save_outputs)
    model_out = fit_and_predict_occupancy(bundle, n_bootstrap=n_bootstrap, save_artifact=save_outputs)
    changes = analyze_ecological_changes(model_out)
    default_opt = optimize_field_verification(
        changes["site_priorities"],
        budget=OPTIMIZATION_BUDGET,
        min_per_region=MIN_SITES_PER_REGION,
        split_filter="all",
    )

    payload: Dict[str, Any] = {
        "mission": "Mission 02 – The Ghost Population: Sampling-Bias Correction & Ecological Intelligence",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline_mode": True,
        "inventory": inventory,
        "preprocessing": {
            "cleaning_log": bundle.cleaning_log,
            "inconsistencies": bundle.inconsistencies,
            "clean_row_counts": {
                "sites": int(len(bundle.sites)),
                "species": int(len(bundle.species)),
                "habitat_by_wave": int(len(bundle.habitat)),
                "surveys": int(len(bundle.surveys)),
                "detector_outputs": int(len(bundle.detector_outputs)),
                "cal_reference": int(len(bundle.cal_reference)),
                "site_species_wave_cal": int(len(bundle.site_species_wave_cal)),
                "site_species_wave_blind": int(len(bundle.site_species_wave_blind)),
            },
        },
        "model": {
            "metadata": model_out.model_metadata,
            "cv_metrics": model_out.cv_metrics,
            "detection_diagnostics": model_out.detection_diagnostics,
        },
        "uncertainty": model_out.uncertainty_summary,
        "analysis": changes,
        "optimization_default": default_opt,
    }

    if save_outputs:
        with RESULTS_JSON.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        model_out.predictions.to_csv(PREDICTIONS_CSV, index=False)

        import pandas as pd
        pd.DataFrame(default_opt["selected_sites"]).to_csv(SELECTED_SITES_CSV, index=False)
        pd.DataFrame(changes["species_trends"]).to_csv(SPECIES_TRENDS_CSV, index=False)

    with _LOCK:
        _CACHE = payload
    return payload


def get_results(force_recompute: bool = False) -> Dict[str, Any]:
    """Return cached offline Mission 02 results, loading from disk or computing once if absent."""
    global _CACHE
    if not force_recompute:
        with _LOCK:
            if _CACHE is not None:
                return _CACHE
        if RESULTS_JSON.exists():
            with RESULTS_JSON.open("r", encoding="utf-8") as f:
                data = json.load(f)
            with _LOCK:
                _CACHE = data
            return data
    return run_full_pipeline(n_bootstrap=60, save_outputs=True)
