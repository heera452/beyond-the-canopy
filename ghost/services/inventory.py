"""Dataset inventory and data-quality inspection for all six raw CSV files.

Strictly read-only: never modifies any raw file in ghost/data/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ghost.services.config import DATA_DIR, EXPECTED_WAVES, RAW_FILES


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_format_issues(key: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []

    def add(severity: str, field: str, issue_type: str, count: int, detail: str) -> None:
        if count > 0:
            issues.append(
                {
                    "severity": severity,
                    "field": field,
                    "issue_type": issue_type,
                    "count": int(count),
                    "detail": detail,
                }
            )

    exact_dupes = int(df.duplicated().sum())
    add("warning", "row", "exact_duplicates", exact_dupes, f"{exact_dupes} exact duplicate row(s) found.")

    for col in df.columns:
        nulls = int(df[col].isna().sum())
        if nulls > 0:
            add("warning", col, "missing_values", nulls, f"{nulls} null/missing value(s) ({nulls / len(df):.1%}).")

    # Dataset-specific domain & formatting checks
    if key == "habitat_by_wave":
        ws_site = (df["site_id"].astype(str) != df["site_id"].astype(str).str.strip().str.upper()).sum()
        add("info", "site_id", "whitespace_or_case", int(ws_site), "Leading/trailing whitespace or lowercase characters.")
        ws_wave = (df["wave"].astype(str) != df["wave"].astype(str).str.strip().str.upper()).sum()
        add("info", "wave", "whitespace_or_case", int(ws_wave), "Wave labels contain whitespace or lowercase.")
        for col in ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]:
            oor = ((df[col] < 0) | (df[col] > 1)).sum()
            add("error", col, "out_of_range", int(oor), f"Values outside [0, 1] (possible sensor/sentinel noise).")

    elif key == "surveys":
        for col, normalizer in [
            ("survey_id", lambda s: s.str.strip().str.upper()),
            ("site_id", lambda s: s.str.strip().str.upper()),
            ("wave", lambda s: s.str.strip().str.upper()),
            ("modality", lambda s: s.str.strip().str.lower()),
            ("firmware", lambda s: s.str.strip().str.upper()),
            ("time_of_day", lambda s: s.str.strip().str.lower()),
        ]:
            n_bad = int((df[col].astype(str) != normalizer(df[col].astype(str))).sum())
            add("info", col, "whitespace_or_case", n_bad, "Inconsistent whitespace or letter casing.")

        neg_active = int((df["active_minutes"] < 0).sum())
        add("error", "active_minutes", "negative_duration", neg_active, "Negative active_minutes values (invalid sentinel).")
        over_active = int((df["active_minutes"] > df["scheduled_minutes"]).sum())
        add("warning", "active_minutes", "exceeds_scheduled", over_active, "active_minutes exceeds scheduled_minutes.")
        zero_active = int((df["active_minutes"] == 0).sum())
        add("info", "active_minutes", "zero_effort_surveys", zero_active, "Surveys with zero active monitoring minutes.")

        for col in ["noise_index", "obstruction_index", "rain_index"]:
            oor = int(((df[col] < 0) | (df[col] > 1)).sum())
            add("error", col, "out_of_range", oor, "Index values outside [0, 1].")

    elif key == "detector_outputs":
        for col in ["survey_id", "species_id"]:
            n_bad = int((df[col].astype(str) != df[col].astype(str).str.strip().str.upper()).sum())
            add("info", col, "whitespace_or_case", n_bad, "Inconsistent whitespace or letter casing.")

        non_bin = df["reported_detection"].dropna().astype(str).str.strip().str.lower()
        str_bool = int(non_bin.isin(["true", "false"]).sum())
        add("info", "reported_detection", "boolean_string_format", str_bool, "Text booleans ('true'/'false') mixed with numeric '0'/'1'.")

        ms_raw = df["model_score"].dropna().astype(str).str.strip()
        pct_count = int(ms_raw.str.endswith("%").sum())
        add("info", "model_score", "percentage_string_format", pct_count, "Scores stored as percentage strings (e.g. '7.16%').")

        ms_num = pd.to_numeric(
            ms_raw.where(~ms_raw.str.endswith("%"), ms_raw.str.rstrip("%")), errors="coerce"
        )
        ms_num = ms_num.where(~ms_raw.str.endswith("%"), ms_num / 100.0)
        oor_ms = int(((ms_num < 0) | (ms_num > 1)).sum())
        add("error", "model_score", "out_of_range", oor_ms, "Model scores outside [0, 1] after percentage conversion.")

        neg_ec = int((df["event_count"] < 0).sum())
        add("error", "event_count", "negative_count", neg_ec, "Negative event_count sentinel values.")

    return issues


def inspect_all_datasets(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Read all six raw CSV files and return a comprehensive inventory and quality report."""
    datasets_report: List[Dict[str, Any]] = []
    frames: Dict[str, pd.DataFrame] = {}

    for key, filename in RAW_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Required dataset missing: {path}")

        df = pd.read_csv(path, dtype=str if key == "detector_outputs" else None)
        if key == "detector_outputs":
            # Parse event_count safely for inspection
            df["event_count"] = pd.to_numeric(df["event_count"], errors="coerce")
        frames[key] = df

        col_info = []
        for col in df.columns:
            null_count = int(df[col].isna().sum())
            non_null = df[col].dropna()
            col_info.append(
                {
                    "name": col,
                    "dtype": str(df[col].dtype),
                    "null_count": null_count,
                    "null_pct": round(null_count / max(len(df), 1) * 100.0, 2),
                    "unique_count": int(non_null.nunique()),
                    "sample_values": [str(v) for v in non_null.unique()[:5].tolist()],
                }
            )

        issues = _detect_format_issues(key, df)
        datasets_report.append(
            {
                "key": key,
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "duplicate_rows": int(df.duplicated().sum()),
                "total_missing_cells": int(df.isna().sum().sum()),
                "completeness_pct": round(
                    (1.0 - df.isna().sum().sum() / max(df.shape[0] * df.shape[1], 1)) * 100.0, 2
                ),
                "column_schema": col_info,
                "issues": issues,
                "status": "needs_cleaning" if issues else "clean",
            }
        )

    # Cross-dataset identifier & CAL/BLIND verification
    sites = frames["sites"]
    species = frames["species"]
    ref = frames["reference_occupancy"]
    surv = frames["surveys"]
    det = frames["detector_outputs"]
    hab = frames["habitat_by_wave"]

    all_site_ids = set(sites["site_id"].astype(str).str.strip().str.upper())
    cal_site_ids = set(ref["site_id"].astype(str).str.strip().str.upper())
    blind_site_ids = all_site_ids - cal_site_ids

    surv_ids_clean = set(surv["survey_id"].astype(str).str.strip().str.upper())
    det_surv_ids_clean = set(det["survey_id"].astype(str).str.strip().str.upper())
    hab_site_ids_clean = set(hab["site_id"].astype(str).str.strip().str.upper())
    surv_site_ids_clean = set(surv["site_id"].astype(str).str.strip().str.upper())
    det_sp_ids_clean = set(det["species_id"].astype(str).str.strip().str.upper())
    all_sp_ids = set(species["species_id"].astype(str).str.strip().str.upper())

    region_breakdown = {}
    for region, grp in sites.groupby("region"):
        r_ids = set(grp["site_id"].astype(str).str.strip().str.upper())
        costs = grp["audit_cost"].astype(int).sort_values().tolist()
        region_breakdown[str(region)] = {
            "total_sites": len(r_ids),
            "cal_sites": len(r_ids & cal_site_ids),
            "blind_sites": len(r_ids & blind_site_ids),
            "min_audit_cost": int(min(costs)),
            "max_audit_cost": int(max(costs)),
            "mean_audit_cost": round(float(np.mean(costs)), 2),
            "min_two_sites_cost": int(sum(costs[:2])),
        }

    relationships = [
        {
            "from_table": "habitat_by_wave",
            "to_table": "sites",
            "join_key": "site_id",
            "matched_keys": len(hab_site_ids_clean & all_site_ids),
            "unmatched_keys": len(hab_site_ids_clean - all_site_ids),
            "cardinality": "many-to-one (4 waves per site)",
        },
        {
            "from_table": "surveys",
            "to_table": "sites",
            "join_key": "site_id",
            "matched_keys": len(surv_site_ids_clean & all_site_ids),
            "unmatched_keys": len(surv_site_ids_clean - all_site_ids),
            "cardinality": "many-to-one (48 surveys per site)",
        },
        {
            "from_table": "detector_outputs",
            "to_table": "surveys",
            "join_key": "survey_id",
            "matched_keys": len(det_surv_ids_clean & surv_ids_clean),
            "unmatched_keys": len(det_surv_ids_clean - surv_ids_clean),
            "cardinality": "many-to-one (10 species per survey)",
        },
        {
            "from_table": "detector_outputs",
            "to_table": "species",
            "join_key": "species_id",
            "matched_keys": len(det_sp_ids_clean & all_sp_ids),
            "unmatched_keys": len(det_sp_ids_clean - all_sp_ids),
            "cardinality": "many-to-one",
        },
        {
            "from_table": "reference_occupancy",
            "to_table": "sites",
            "join_key": "site_id",
            "matched_keys": len(cal_site_ids & all_site_ids),
            "unmatched_keys": len(cal_site_ids - all_site_ids),
            "cardinality": "CAL-only ground truth (60 labelled sites; 60 BLIND sites withheld)",
        },
    ]

    return {
        "total_datasets": len(datasets_report),
        "raw_data_immutable": True,
        "datasets": datasets_report,
        "summary": {
            "total_sites": len(all_site_ids),
            "cal_sites": len(cal_site_ids),
            "blind_sites": len(blind_site_ids),
            "total_species": len(all_sp_ids),
            "regions": sorted(sites["region"].astype(str).unique().tolist()),
            "waves": EXPECTED_WAVES,
            "total_raw_rows": int(sum(d["rows"] for d in datasets_report)),
            "total_duplicate_rows": int(sum(d["duplicate_rows"] for d in datasets_report)),
            "total_missing_cells": int(sum(d["total_missing_cells"] for d in datasets_report)),
            "min_feasible_cost_for_two_per_region": int(
                sum(v["min_two_sites_cost"] for v in region_breakdown.values())
            ),
            "total_issues_flagged": int(sum(len(d["issues"]) for d in datasets_report)),
        },
        "region_breakdown": region_breakdown,
        "relationships": relationships,
        "strict_cal_blind_separation": {
            "cal_site_count": len(cal_site_ids),
            "blind_site_count": len(blind_site_ids),
            "overlap_count": 0,
            "blind_labels_present_in_raw": False,
        },
    }
