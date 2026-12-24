"""FastAPI router exposing Mission 02: The Ghost Population endpoints under /api/ghost.

All endpoints run completely offline using cached or freshly computed artifacts from ghost/.
"""
from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ghost.optimization.site_selector import optimize_field_verification
from ghost.services.config import MIN_SITES_PER_REGION, OPTIMIZATION_BUDGET
from ghost.services.pipeline import get_results, run_full_pipeline

router = APIRouter(prefix="/api/ghost", tags=["Mission 02 – Ghost Population"])


class OptimizeRequest(BaseModel):
    budget: int = Field(default=OPTIMIZATION_BUDGET, ge=1, le=500)
    min_per_region: int = Field(default=MIN_SITES_PER_REGION, ge=0, le=40)
    split_filter: str = Field(default="all", pattern="^(all|blind|cal)$")
    weight_loss: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_uncertainty: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_ghost: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_habitat: float = Field(default=0.10, ge=0.0, le=1.0)
    weight_fp: float = Field(default=0.10, ge=0.0, le=1.0)
    weight_blind: float = Field(default=0.10, ge=0.0, le=1.0)
    excluded_site_ids: Optional[List[str]] = None


@router.get("/overview")
def ghost_overview() -> Dict[str, Any]:
    """Mission summary, key metrics, strict CAL/BLIND status, and model headline performance."""
    res = get_results()
    inv = res["inventory"]["summary"]
    opt = res["optimization_default"]
    return {
        "mission": res["mission"],
        "generated_at": res["generated_at"],
        "offline_mode": res["offline_mode"],
        "inventory_summary": inv,
        "selected_model": res["model"]["metadata"],
        "selected_metrics": res["model"]["cv_metrics"]["selected_metrics"],
        "uncertainty_headline": {
            "mean_ci_width": res["uncertainty"]["mean_ci_width"],
            "mean_entropy_bits": res["uncertainty"]["mean_entropy_bits"],
            "ghost_missed_present_count": res["uncertainty"]["ghost_missed_present_count"],
            "likely_false_positive_count": res["uncertainty"]["likely_false_positive_count"],
            "high_uncertainty_count": res["uncertainty"]["high_uncertainty_count"],
        },
        "regional_priorities": res["analysis"]["regional_priorities"],
        "optimization_summary": {
            "feasible": opt["feasible"],
            "budget": opt["budget"],
            "total_budget_used": opt["total_budget_used"],
            "remaining_budget": opt["remaining_budget"],
            "total_sites_selected": opt["total_sites_selected"],
            "constraints_verified": opt["constraints_verified"],
        },
    }


@router.get("/inventory")
def ghost_inventory() -> Dict[str, Any]:
    """Six-dataset inventory, schemas, SHA-256 hashes, cross-table relationships, and CAL/BLIND audit."""
    res = get_results()
    return res["inventory"]


@router.get("/data-quality")
def ghost_data_quality() -> Dict[str, Any]:
    """Detailed data-quality issues, preprocessing transformations, and cross-table inconsistencies."""
    res = get_results()
    return {
        "datasets_issues": [
            {
                "key": d["key"],
                "filename": d["filename"],
                "rows": d["rows"],
                "duplicate_rows": d["duplicate_rows"],
                "total_missing_cells": d["total_missing_cells"],
                "completeness_pct": d["completeness_pct"],
                "issues": d["issues"],
                "status": d["status"],
            }
            for d in res["inventory"]["datasets"]
        ],
        "cleaning_log": res["preprocessing"]["cleaning_log"],
        "inconsistencies": res["preprocessing"]["inconsistencies"],
        "clean_row_counts": res["preprocessing"]["clean_row_counts"],
    }


@router.get("/occupancy")
def ghost_occupancy(
    region: Optional[str] = Query(None),
    species_id: Optional[str] = Query(None),
    wave: Optional[str] = Query(None),
    split: Optional[str] = Query(None, pattern="^(all|CAL|BLIND|cal|blind)$"),
) -> Dict[str, Any]:
    """Species presence probabilities, survey-period comparisons, and model validation metrics."""
    res = get_results()
    sp_wave = res["analysis"]["species_wave"]
    reg_wave = res["analysis"]["region_wave"]
    site_prio = res["analysis"]["site_priorities"]

    if species_id:
        sp_u = species_id.strip().upper()
        sp_wave = [r for r in sp_wave if r["species_id"] == sp_u]
    if wave:
        w_u = wave.strip().upper()
        sp_wave = [r for r in sp_wave if r["wave"] == w_u]
        reg_wave = [r for r in reg_wave if r["wave"] == w_u]
    if region:
        r_u = region.strip().upper()
        reg_wave = [r for r in reg_wave if r["region"] == r_u]
        site_prio = [r for r in site_prio if r["region"] == r_u]
    if split and split.lower() != "all":
        s_u = split.strip().upper()
        site_prio = [r for r in site_prio if r["split"] == s_u]

    return {
        "model_metadata": res["model"]["metadata"],
        "cv_metrics": res["model"]["cv_metrics"],
        "detection_diagnostics": res["model"]["detection_diagnostics"],
        "species_wave": sp_wave,
        "region_wave": reg_wave,
        "site_summary_count": len(site_prio),
    }


@router.get("/changes")
def ghost_changes(
    region: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """Genuine ecological loss versus detection-bias decomposition, ghost presences & false positives."""
    res = get_results()
    sp_trends = res["analysis"]["species_trends"]
    ghost_cases = res["analysis"]["ghost_cases"]
    fp_cases = res["analysis"]["false_positive_cases"]
    reg_prio = res["analysis"]["regional_priorities"]

    if status:
        sp_trends = [s for s in sp_trends if s["status"] == status]
    if region:
        r_u = region.strip().upper()
        reg_prio = [r for r in reg_prio if r["region"] == r_u]
        ghost_cases = [g for g in ghost_cases if g["region"] == r_u]
        fp_cases = [f for f in fp_cases if f["region"] == r_u]

    return {
        "species_trends": sp_trends,
        "regional_priorities": reg_prio,
        "ghost_cases": ghost_cases,
        "false_positive_cases": fp_cases,
    }


@router.get("/uncertainty")
def ghost_uncertainty() -> Dict[str, Any]:
    """Bootstrap posterior uncertainty quantification by region, wave, and entropy distribution."""
    res = get_results()
    return res["uncertainty"]


@router.get("/regions")
def ghost_regions() -> Dict[str, Any]:
    """Regional ecological risk rankings, paradox classifications, and wave-by-wave trajectories."""
    res = get_results()
    return {
        "regional_priorities": res["analysis"]["regional_priorities"],
        "region_wave": res["analysis"]["region_wave"],
    }


@router.get("/sites")
def ghost_sites(
    region: Optional[str] = Query(None),
    split: Optional[str] = Query(None),
    sort: str = Query("priority_desc"),
) -> List[Dict[str, Any]]:
    """All 120 monitoring sites with investigation priority scores, risk components, and costs."""
    res = get_results()
    sites = list(res["analysis"]["site_priorities"])
    if region and region.upper() != "ALL":
        sites = [s for s in sites if s["region"] == region.strip().upper()]
    if split and split.upper() != "ALL":
        sites = [s for s in sites if s["split"] == split.strip().upper()]

    if sort == "cost_asc":
        sites.sort(key=lambda s: (s["audit_cost"], -s["priority_score"]))
    elif sort == "value_per_cost_desc":
        sites.sort(key=lambda s: -s["value_per_cost"])
    elif sort == "loss_desc":
        sites.sort(key=lambda s: -s["weighted_loss"])
    elif sort == "uncertainty_desc":
        sites.sort(key=lambda s: -s["weighted_entropy_w3"])
    else:
        sites.sort(key=lambda s: -s["priority_score"])
    return sites


@router.get("/optimize")
def ghost_optimize_default(
    budget: int = Query(OPTIMIZATION_BUDGET, ge=1, le=500),
    min_per_region: int = Query(MIN_SITES_PER_REGION, ge=0, le=40),
    split_filter: str = Query("all", pattern="^(all|blind|cal)$"),
) -> Dict[str, Any]:
    """Run exact MILP field-verification optimization with budget and regional constraints."""
    res = get_results()
    if (
        budget == OPTIMIZATION_BUDGET
        and min_per_region == MIN_SITES_PER_REGION
        and split_filter == "all"
    ):
        return res["optimization_default"]
    return optimize_field_verification(
        res["analysis"]["site_priorities"],
        budget=budget,
        min_per_region=min_per_region,
        split_filter=split_filter,
    )


@router.post("/optimize")
def ghost_optimize_custom(payload: OptimizeRequest) -> Dict[str, Any]:
    """Run interactive MILP field-verification optimization with custom weights/constraints."""
    res = get_results()
    return optimize_field_verification(
        res["analysis"]["site_priorities"],
        budget=payload.budget,
        min_per_region=payload.min_per_region,
        split_filter=payload.split_filter,
        weight_loss=payload.weight_loss,
        weight_uncertainty=payload.weight_uncertainty,
        weight_ghost=payload.weight_ghost,
        weight_habitat=payload.weight_habitat,
        weight_fp=payload.weight_fp,
        weight_blind=payload.weight_blind,
        excluded_site_ids=payload.excluded_site_ids,
    )


@router.post("/recompute")
def ghost_recompute() -> Dict[str, Any]:
    """Re-execute the entire offline pipeline from raw immutable CSV datasets."""
    try:
        res = run_full_pipeline(n_bootstrap=60, save_outputs=True)
        return {
            "status": "ok",
            "generated_at": res["generated_at"],
            "selected_model": res["model"]["metadata"]["selected_model"],
            "selected_metrics": res["model"]["cv_metrics"]["selected_metrics"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline recomputation failed: {exc}")


@router.get("/export")
def ghost_export(
    format: str = Query("json", pattern="^(json|sites_csv|species_csv|selected_csv)$"),
):
    """Export Mission 02 analysis results as JSON or CSV."""
    res = get_results()
    if format == "json":
        return JSONResponse(
            content=res,
            headers={"Content-Disposition": "attachment; filename=ghost_population_mission02.json"},
        )

    output = io.StringIO()
    writer = csv.writer(output)
    if format == "selected_csv":
        rows = res["optimization_default"]["selected_sites"]
        writer.writerow(
            [
                "site_id",
                "region",
                "split",
                "audit_cost",
                "priority_score",
                "value_per_cost",
                "occ_w0_mean",
                "occ_w3_mean",
                "occ_delta_pp",
                "weighted_entropy_w3",
                "ghost_missed_w3",
                "likely_fp_w3",
                "habitat_stress",
                "high_risk_species",
                "reason",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["site_id"],
                    r["region"],
                    r["split"],
                    r["audit_cost"],
                    r["priority_score"],
                    r["value_per_cost"],
                    r["occ_w0_mean"],
                    r["occ_w3_mean"],
                    r["occ_delta_pp"],
                    r["weighted_entropy_w3"],
                    r["ghost_missed_w3"],
                    r["likely_fp_w3"],
                    r["habitat_stress"],
                    "|".join(r["high_risk_species"]),
                    r["reason"],
                ]
            )
        filename = "ghost_selected_verification_sites.csv"
    elif format == "species_csv":
        rows = res["analysis"]["species_trends"]
        writer.writerow(
            [
                "species_id",
                "guild",
                "conservation_weight",
                "occ_w0",
                "occ_w3",
                "occ_delta_pp",
                "ci_low",
                "ci_high",
                "prob_decline",
                "naive_rel_pct",
                "cal_true_delta",
                "blind_occ_delta",
                "status",
                "ghost_missed_count",
                "likely_fp_count",
                "explanation",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["species_id"],
                    r["guild"],
                    r["conservation_weight"],
                    r["occ_w0"],
                    r["occ_w3"],
                    r["occ_delta_pp"],
                    r["ci_low"],
                    r["ci_high"],
                    r["prob_decline"],
                    r["naive_rel_pct"],
                    r["cal_true_delta"],
                    r["blind_occ_delta"],
                    r["status"],
                    r["ghost_missed_count"],
                    r["likely_fp_count"],
                    r["explanation"],
                ]
            )
        filename = "ghost_species_trends.csv"
    else:
        rows = res["analysis"]["site_priorities"]
        writer.writerow(
            [
                "site_id",
                "region",
                "split",
                "audit_cost",
                "priority_score",
                "value_per_cost",
                "occ_w0_mean",
                "occ_w3_mean",
                "occ_delta_pp",
                "weighted_loss",
                "weighted_entropy_w3",
                "ghost_missed_w3",
                "likely_fp_w3",
                "habitat_stress",
                "reason",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["site_id"],
                    r["region"],
                    r["split"],
                    r["audit_cost"],
                    r["priority_score"],
                    r["value_per_cost"],
                    r["occ_w0_mean"],
                    r["occ_w3_mean"],
                    r["occ_delta_pp"],
                    r["weighted_loss"],
                    r["weighted_entropy_w3"],
                    r["ghost_missed_w3"],
                    r["likely_fp_w3"],
                    r["habitat_stress"],
                    r["reason"],
                ]
            )
        filename = "ghost_all_site_priorities.csv"

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
