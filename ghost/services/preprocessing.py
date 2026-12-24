"""Reproducible data cleaning, standardization, validation, and integration pipeline.

- Never modifies raw CSVs in ghost/data/.
- Writes clean processed copies to ghost/processed/.
- Documents every transformation step quantitatively.
- Strictly tags CAL vs BLIND sites; never joins reference_occupancy onto BLIND sites.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ghost.services.config import (
    DATA_DIR,
    EXPECTED_FIRMWARES,
    EXPECTED_MODALITIES,
    EXPECTED_TIMES_OF_DAY,
    EXPECTED_WAVES,
    PROCESSED_DIR,
    RAW_FILES,
    ensure_dirs,
)


@dataclass
class ProcessedBundle:
    sites: pd.DataFrame
    species: pd.DataFrame
    habitat: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    cal_reference: pd.DataFrame
    merged_surveys: pd.DataFrame  # Clean detector + survey + habitat + site + species (NO ground truth labels)
    site_species_wave_cal: pd.DataFrame  # Aggregated CAL table WITH reference occupied label
    site_species_wave_blind: pd.DataFrame  # Aggregated BLIND table WITHOUT any ground truth label
    cal_site_ids: List[str]
    blind_site_ids: List[str]
    cleaning_log: List[Dict[str, Any]]
    inconsistencies: Dict[str, Any]


def _clean_upper(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _clean_lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _parse_reported_detection(series: pd.Series) -> Tuple[pd.Series, int]:
    raw = series.copy()
    norm = raw.where(raw.isna(), raw.astype(str).str.strip().str.lower())
    n_text_bool = int(norm.isin(["true", "false"]).sum())
    mapping = {"1": 1.0, "1.0": 1.0, "true": 1.0, "0": 0.0, "0.0": 0.0, "false": 0.0}
    parsed = norm.map(mapping)
    return parsed.astype("float64"), n_text_bool


def _parse_model_score(series: pd.Series) -> Tuple[pd.Series, int, int]:
    raw = series.where(series.isna(), series.astype(str).str.strip())
    pct_mask = raw.notna() & raw.str.endswith("%")
    n_pct = int(pct_mask.sum())
    stripped = raw.where(~pct_mask, raw.str.rstrip("%"))
    numeric = pd.to_numeric(stripped, errors="coerce")
    numeric = numeric.where(~pct_mask, numeric / 100.0)
    oor_mask = numeric.notna() & ((numeric < 0.0) | (numeric > 1.0))
    n_oor = int(oor_mask.sum())
    clipped = numeric.clip(lower=0.0, upper=1.0)
    return clipped.astype("float64"), n_pct, n_oor


def run_preprocessing(save_processed: bool = True) -> ProcessedBundle:
    """Load, validate, clean, standardize, and integrate all six datasets."""
    ensure_dirs()
    log: List[Dict[str, Any]] = []

    def record(dataset: str, step: str, count: int, detail: str) -> None:
        log.append({"dataset": dataset, "step": step, "affected_records": int(count), "detail": detail})

    # 1. Load raw CSVs (read-only)
    sites_raw = pd.read_csv(DATA_DIR / RAW_FILES["sites"])
    species_raw = pd.read_csv(DATA_DIR / RAW_FILES["species"])
    hab_raw = pd.read_csv(DATA_DIR / RAW_FILES["habitat_by_wave"])
    surv_raw = pd.read_csv(DATA_DIR / RAW_FILES["surveys"])
    det_raw = pd.read_csv(DATA_DIR / RAW_FILES["detector_outputs"], dtype=str)
    ref_raw = pd.read_csv(DATA_DIR / RAW_FILES["reference_occupancy"])

    # 2. Reference occupancy (CAL ground truth ONLY)
    ref = ref_raw.copy()
    ref["site_id"] = _clean_upper(ref["site_id"])
    ref["species_id"] = _clean_upper(ref["species_id"])
    ref["wave"] = _clean_upper(ref["wave"])
    ref["occupied"] = ref["occupied"].astype(int)
    ref_dupes = int(ref.duplicated(subset=["site_id", "species_id", "wave"]).sum())
    if ref_dupes:
        ref = ref.drop_duplicates(subset=["site_id", "species_id", "wave"], keep="first")
        record("reference_occupancy", "deduplicate", ref_dupes, "Removed duplicate (site_id, species_id, wave) rows.")
    cal_site_ids = sorted(ref["site_id"].unique().tolist())

    # 3. Sites (tag CAL vs BLIND strictly)
    sites = sites_raw.copy()
    sites["site_id"] = _clean_upper(sites["site_id"])
    sites["region"] = _clean_upper(sites["region"])
    sites["audit_cost"] = sites["audit_cost"].astype(int)
    sites["is_cal"] = sites["site_id"].isin(set(cal_site_ids))
    sites["split"] = np.where(sites["is_cal"], "CAL", "BLIND")
    blind_site_ids = sorted(sites.loc[~sites["is_cal"], "site_id"].unique().tolist())
    assert set(cal_site_ids).isdisjoint(set(blind_site_ids)), "CAL/BLIND overlap detected!"
    record("sites", "cal_blind_tagging", len(sites), f"Tagged {len(cal_site_ids)} CAL and {len(blind_site_ids)} BLIND sites.")

    # 4. Species
    species = species_raw.copy()
    species["species_id"] = _clean_upper(species["species_id"])
    species["guild"] = _clean_lower(species["guild"])
    species["conservation_weight"] = species["conservation_weight"].astype(int)
    record("species", "standardize_ids", len(species), "Standardized species_id (upper) and guild (lower).")

    # 5. Habitat by wave
    hab = hab_raw.copy()
    n_ws_hab = int(
        (hab["site_id"].astype(str) != _clean_upper(hab["site_id"])).sum()
        + (hab["wave"].astype(str) != _clean_upper(hab["wave"])).sum()
    )
    hab["site_id"] = _clean_upper(hab["site_id"])
    hab["wave"] = _clean_upper(hab["wave"])
    record("habitat_by_wave", "standardize_keys", n_ws_hab, "Trimmed whitespace and upper-cased site_id and wave.")

    hab_dupes = int(hab.duplicated(subset=["site_id", "wave"]).sum())
    hab = hab.drop_duplicates(subset=["site_id", "wave"], keep="first").reset_index(drop=True)
    record("habitat_by_wave", "deduplicate", hab_dupes, "Removed exact duplicate (site_id, wave) habitat rows.")

    # Preserve raw-range flags and impute missing/out-of-range strictly using CAL medians (zero BLIND leakage!)
    cal_set = set(cal_site_ids)
    hab_is_cal = hab["site_id"].isin(cal_set)
    hab_oor_total = 0
    hab_imp_total = 0
    for col in ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]:
        vals = pd.to_numeric(hab[col], errors="coerce")
        oor = vals.notna() & ((vals < 0.0) | (vals > 1.0))
        hab_oor_total += int(oor.sum())
        hab[f"{col}_was_missing"] = vals.isna().astype(int)
        hab[f"{col}_was_oor"] = oor.astype(int)
        vals = vals.clip(lower=0.0, upper=1.0)
        # Wave-specific median computed ONLY from CAL sites (fallback to global CAL median)
        cal_wave_med = vals[hab_is_cal].groupby(hab.loc[hab_is_cal, "wave"]).median()
        global_cal_med = float(vals[hab_is_cal].median())
        n_miss = int(vals.isna().sum())
        if n_miss > 0:
            fill_vals = hab["wave"].map(cal_wave_med).fillna(global_cal_med)
            vals = vals.fillna(fill_vals)
            hab_imp_total += n_miss
        hab[col] = vals
    record("habitat_by_wave", "clip_out_of_range", hab_oor_total, "Clipped out-of-range habitat indices to [0, 1].")
    record("habitat_by_wave", "impute_missing_cal_only", hab_imp_total, "Imputed missing habitat values using CAL-only wave medians.")

    # 6. Surveys
    surv = surv_raw.copy()
    n_ws_surv = 0
    for col, fn in [
        ("survey_id", _clean_upper),
        ("site_id", _clean_upper),
        ("wave", _clean_upper),
        ("modality", _clean_lower),
        ("firmware", _clean_upper),
        ("time_of_day", _clean_lower),
    ]:
        cleaned = fn(surv[col])
        n_ws_surv += int((surv[col].astype(str) != cleaned).sum())
        surv[col] = cleaned
    record("surveys", "standardize_categoricals", n_ws_surv, "Standardized whitespace/casing on IDs, wave, modality, firmware, time_of_day.")

    surv_dupes = int(surv.duplicated(subset=["survey_id"]).sum())
    surv = surv.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)
    record("surveys", "deduplicate", surv_dupes, "Removed exact duplicate survey_id rows.")

    # Validate categories
    invalid_waves = int((~surv["wave"].isin(EXPECTED_WAVES)).sum())
    invalid_mods = int((~surv["modality"].isin(EXPECTED_MODALITIES)).sum())
    invalid_fws = int((~surv["firmware"].isin(EXPECTED_FIRMWARES)).sum())
    invalid_tods = int((~surv["time_of_day"].isin(EXPECTED_TIMES_OF_DAY)).sum())
    assert invalid_waves == 0 and invalid_mods == 0 and invalid_fws == 0 and invalid_tods == 0, "Unexpected category values in surveys."

    # Clean active_minutes (preserve anomaly flags, cap to [0, scheduled_minutes], impute missing from CAL-only modality/wave median)
    surv_is_cal = surv["site_id"].isin(cal_set)
    am = pd.to_numeric(surv["active_minutes"], errors="coerce")
    neg_am_mask = am.notna() & (am < 0)
    over_am_mask = am.notna() & (am > surv["scheduled_minutes"])
    surv["active_minutes_was_negative"] = neg_am_mask.astype(int)
    surv["active_minutes_was_over_scheduled"] = over_am_mask.astype(int)
    surv["active_minutes_was_missing"] = am.isna().astype(int)
    n_neg_am = int(neg_am_mask.sum())
    n_over_am = int(over_am_mask.sum())
    n_miss_am = int(am.isna().sum())

    # Replace negative sentinel with NaN first so imputation uses valid CAL duration (since these surveys actually have detector outputs)
    am_clean = am.mask(neg_am_mask, np.nan)
    am_clean = am_clean.where(~over_am_mask, surv["scheduled_minutes"].astype(float))
    cal_am_med = am_clean[surv_is_cal].groupby(
        [surv.loc[surv_is_cal, "wave"], surv.loc[surv_is_cal, "modality"]]
    ).median()
    global_cal_am_med = float(am_clean[surv_is_cal].median())
    for (w, m), med in cal_am_med.items():
        mask = am_clean.isna() & (surv["wave"] == w) & (surv["modality"] == m)
        am_clean.loc[mask] = float(med)
    am_clean = am_clean.fillna(global_cal_am_med)
    surv["active_minutes"] = am_clean
    surv["effort_fraction"] = (surv["active_minutes"] / surv["scheduled_minutes"]).clip(0.0, 1.0)
    surv["is_zero_effort"] = ((surv["active_minutes"] == 0) & (~neg_am_mask)).astype(int)

    record("surveys", "fix_negative_active_minutes", n_neg_am, "Replaced negative active_minutes (-5 sentinel) with CAL wave×modality median.")
    record("surveys", "cap_over_scheduled_minutes", n_over_am, "Capped active_minutes exceeding scheduled_minutes.")
    record("surveys", "impute_active_minutes_cal_only", n_miss_am, "Imputed missing active_minutes using CAL-only wave×modality medians.")

    # Clean environmental detection indices [0, 1], CAL-only wave median imputation
    env_oor_total = 0
    env_miss_total = 0
    for col in ["noise_index", "obstruction_index", "rain_index"]:
        vals = pd.to_numeric(surv[col], errors="coerce")
        oor = vals.notna() & ((vals < 0.0) | (vals > 1.0))
        env_oor_total += int(oor.sum())
        surv[f"{col}_was_oor"] = oor.astype(int)
        surv[f"{col}_was_missing"] = vals.isna().astype(int)
        vals = vals.clip(0.0, 1.0)
        cal_wave_med = vals[surv_is_cal].groupby(surv.loc[surv_is_cal, "wave"]).median()
        global_med = float(vals[surv_is_cal].median())
        n_m = int(vals.isna().sum())
        env_miss_total += n_m
        if n_m > 0:
            vals = vals.fillna(surv["wave"].map(cal_wave_med).fillna(global_med))
        surv[col] = vals
    record("surveys", "clip_env_indices", env_oor_total, "Clipped noise/obstruction/rain indices outside [0, 1].")
    record("surveys", "impute_env_indices_cal_only", env_miss_total, "Imputed missing environmental indices with CAL-only wave medians.")

    # 7. Detector outputs
    det = det_raw.copy()
    n_ws_det = int(
        (det["survey_id"].astype(str) != _clean_upper(det["survey_id"])).sum()
        + (det["species_id"].astype(str) != _clean_upper(det["species_id"])).sum()
    )
    det["survey_id"] = _clean_upper(det["survey_id"])
    det["species_id"] = _clean_upper(det["species_id"])
    record("detector_outputs", "standardize_keys", n_ws_det, "Trimmed whitespace and upper-cased survey_id and species_id.")

    det_dupes = int(det.duplicated(subset=["survey_id", "species_id"]).sum())
    det = det.drop_duplicates(subset=["survey_id", "species_id"], keep="first").reset_index(drop=True)
    record("detector_outputs", "deduplicate", det_dupes, "Removed exact duplicate (survey_id, species_id) detector rows.")

    det_bin, n_text_bool = _parse_reported_detection(det["reported_detection"])
    det["reported_detection_bin"] = det_bin
    record("detector_outputs", "normalize_reported_detection", n_text_bool, "Converted string booleans ('true'/'false') to numeric 1/0.")

    score_clean, n_pct, n_oor_score = _parse_model_score(det["model_score"])
    det["model_score_clean"] = score_clean
    det["model_score_was_pct"] = det["model_score"].astype(str).str.strip().str.endswith("%").astype(int)
    record("detector_outputs", "convert_pct_model_score", n_pct, "Converted percentage-string model scores to [0, 1] decimals.")
    record("detector_outputs", "clip_model_score", n_oor_score, "Clipped out-of-range model scores to [0, 1].")

    ec = pd.to_numeric(det["event_count"], errors="coerce")
    neg_ec_mask = ec.notna() & (ec < 0)
    n_neg_ec = int(neg_ec_mask.sum())
    det["event_count_was_negative"] = neg_ec_mask.astype(int)
    det["event_count_clean"] = ec.mask(neg_ec_mask, np.nan)
    record("detector_outputs", "sanitize_negative_event_count", n_neg_ec, "Masked negative event_count (-1 sentinel) as missing.")

    # Track detector-internal inconsistencies before joining
    det_active_mismatch = det.merge(
        surv[["survey_id", "active_minutes", "active_minutes_was_negative"]], on="survey_id", how="left"
    )
    inconsistencies = {
        "zero_effort_surveys": int(surv["is_zero_effort"].sum()),
        "negative_active_minutes_with_detections": int(
            ((det_active_mismatch["active_minutes_was_negative"] == 1) & det_active_mismatch["reported_detection_bin"].notna()).sum()
        ),
        "det_1_with_zero_events": int(
            ((det["reported_detection_bin"] == 1) & (det["event_count_clean"] == 0)).sum()
        ),
        "det_0_with_positive_events": int(
            ((det["reported_detection_bin"] == 0) & (det["event_count_clean"] > 0)).sum()
        ),
        "det_0_with_high_score_gt_055": int(
            ((det["reported_detection_bin"] == 0) & (det["model_score_clean"] > 0.55)).sum()
        ),
        "det_1_with_low_score_lt_050": int(
            ((det["reported_detection_bin"] == 1) & (det["model_score_clean"] < 0.50)).sum()
        ),
        "missing_detection_rows": int(det["reported_detection_bin"].isna().sum()),
        "missing_detection_on_active_surveys": int(
            ((det_active_mismatch["active_minutes"] > 0) & det_active_mismatch["reported_detection_bin"].isna()).sum()
        ),
        "orphan_detector_survey_ids": int((~det["survey_id"].isin(set(surv["survey_id"]))).sum()),
    }

    # Note: keep only valid detector rows for occupancy likelihood while preserving full merged table
    det["is_valid_observation"] = det["reported_detection_bin"].notna().astype(int)

    # 8. Integrated replicate-level table (NO ground truth labels anywhere!)
    merged = (
        det.merge(surv, on="survey_id", how="inner")
        .merge(hab, on=["site_id", "wave"], how="left")
        .merge(sites, on="site_id", how="left")
        .merge(species, on="species_id", how="left")
    )
    assert len(merged) == len(det), f"Row count changed on integration: {len(merged)} vs {len(det)}"
    merged["modality_suitability"] = np.where(
        merged["modality"] == "audio", merged["audio_suitability"], merged["camera_suitability"]
    )
    merged["log_active_minutes"] = np.log1p(merged["active_minutes"].clip(lower=0.0))

    # 9. Site-species-wave aggregated summary table
    valid_m = merged[merged["is_valid_observation"] == 1].copy()
    agg_valid = (
        valid_m.groupby(["site_id", "species_id", "wave"], as_index=False)
        .agg(
            n_valid_surveys=("survey_id", "count"),
            n_detections=("reported_detection_bin", "sum"),
            naive_detection_rate=("reported_detection_bin", "mean"),
            mean_model_score=("model_score_clean", "mean"),
            max_model_score=("model_score_clean", "max"),
            total_event_count=("event_count_clean", "sum"),
            mean_active_minutes=("active_minutes", "mean"),
            total_active_minutes=("active_minutes", "sum"),
            mean_noise_index=("noise_index", "mean"),
            mean_obstruction_index=("obstruction_index", "mean"),
            mean_rain_index=("rain_index", "mean"),
            f2_fraction=("firmware", lambda s: float((s == "F2").mean())),
            audio_fraction=("modality", lambda s: float((s == "audio").mean())),
        )
    )
    # Full grid (all 120 sites × 10 species × 4 waves = 4,800 rows)
    full_grid = (
        sites.assign(_k=1)
        .merge(species.assign(_k=1), on="_k")
        .merge(pd.DataFrame({"wave": EXPECTED_WAVES, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    ssw = (
        full_grid.merge(
            hab[["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]],
            on=["site_id", "wave"],
            how="left",
        )
        .merge(agg_valid, on=["site_id", "species_id", "wave"], how="left")
    )
    ssw["n_valid_surveys"] = ssw["n_valid_surveys"].fillna(0).astype(int)
    ssw["n_detections"] = ssw["n_detections"].fillna(0).astype(int)
    ssw["naive_any_detected"] = (ssw["n_detections"] > 0).astype(int)

    # STRICT SEPARATION: join reference_occupancy ONLY onto CAL subset
    ssw_cal = (
        ssw[ssw["is_cal"]]
        .merge(ref[["site_id", "species_id", "wave", "occupied"]], on=["site_id", "species_id", "wave"], how="inner")
        .reset_index(drop=True)
    )
    ssw_blind = ssw[~ssw["is_cal"]].copy().reset_index(drop=True)
    assert "occupied" not in ssw_blind.columns, "Leakage: occupied column present in BLIND frame!"
    assert len(ssw_cal) == 2400 and len(ssw_blind) == 2400, f"Unexpected split sizes: {len(ssw_cal)}, {len(ssw_blind)}"

    if save_processed:
        sites.to_csv(PROCESSED_DIR / "sites_clean.csv", index=False)
        species.to_csv(PROCESSED_DIR / "species_clean.csv", index=False)
        hab.to_csv(PROCESSED_DIR / "habitat_by_wave_clean.csv", index=False)
        surv.to_csv(PROCESSED_DIR / "surveys_clean.csv", index=False)
        det.to_csv(PROCESSED_DIR / "detector_outputs_clean.csv", index=False)
        ssw_cal.to_csv(PROCESSED_DIR / "site_species_wave_cal.csv", index=False)
        ssw_blind.to_csv(PROCESSED_DIR / "site_species_wave_blind.csv", index=False)
        with (PROCESSED_DIR / "cleaning_log.json").open("w", encoding="utf-8") as f:
            json.dump({"cleaning_log": log, "inconsistencies": inconsistencies}, f, indent=2)

    return ProcessedBundle(
        sites=sites,
        species=species,
        habitat=hab,
        surveys=surv,
        detector_outputs=det,
        cal_reference=ref,
        merged_surveys=merged,
        site_species_wave_cal=ssw_cal,
        site_species_wave_blind=ssw_blind,
        cal_site_ids=cal_site_ids,
        blind_site_ids=blind_site_ids,
        cleaning_log=log,
        inconsistencies=inconsistencies,
    )
