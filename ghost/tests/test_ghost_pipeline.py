"""Comprehensive test suite for Mission 02: The Ghost Population."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from ghost.optimization.site_selector import optimize_field_verification
from ghost.services.config import DATA_DIR, EXPECTED_REGIONS, MIN_SITES_PER_REGION, OPTIMIZATION_BUDGET, RAW_FILES
from ghost.services.inventory import inspect_all_datasets
from ghost.services.pipeline import get_results
from ghost.services.preprocessing import run_preprocessing


@pytest.fixture(scope="module")
def results():
    return get_results(force_recompute=False)


@pytest.fixture(scope="module")
def processed():
    return run_preprocessing(save_processed=False)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_all_six_raw_csv_files_exist():
    for key, filename in RAW_FILES.items():
        path = DATA_DIR / filename
        assert path.exists(), f"Missing raw dataset for {key}: {path}"
        assert path.stat().st_size > 0


def test_inventory_and_strict_cal_blind_separation():
    inv = inspect_all_datasets()
    assert inv["total_datasets"] == 6
    assert inv["summary"]["total_sites"] == 120
    assert inv["summary"]["cal_sites"] == 60
    assert inv["summary"]["blind_sites"] == 60
    assert inv["strict_cal_blind_separation"]["overlap_count"] == 0
    assert inv["raw_data_immutable"] is True


def test_preprocessing_cleaning_and_integration(processed):
    assert len(processed.sites) == 120
    assert len(processed.species) == 10
    assert len(processed.habitat) == 480
    assert len(processed.surveys) == 5760
    assert len(processed.detector_outputs) == 57600
    assert len(processed.merged_surveys) == 57600

    # Strict CAL/BLIND separation checks
    cal_set = set(processed.cal_site_ids)
    blind_set = set(processed.blind_site_ids)
    assert len(cal_set) == 60 and len(blind_set) == 60
    assert cal_set.isdisjoint(blind_set)
    assert "occupied" not in processed.merged_surveys.columns
    assert "occupied" not in processed.site_species_wave_blind.columns
    assert "occupied" in processed.site_species_wave_cal.columns

    # Value range validation after cleaning
    assert processed.detector_outputs["reported_detection_bin"].dropna().isin([0.0, 1.0]).all()
    assert processed.detector_outputs["model_score_clean"].dropna().between(0.0, 1.0).all()
    assert (processed.detector_outputs["event_count_clean"].dropna() >= 0).all()
    assert (processed.surveys["active_minutes"] >= 0).all()
    assert (processed.surveys["active_minutes"] <= processed.surveys["scheduled_minutes"]).all()
    for col in ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]:
        assert processed.habitat[col].between(0.0, 1.0).all()
        assert processed.habitat[col].isna().sum() == 0


def test_sampling_bias_model_beats_baselines(results):
    models = {m["key"]: m for m in results["model"]["cv_metrics"]["models_comparison"]}
    fp = models["fp_calibrated"]
    naive_any = models["naive_any"]
    nofp = models["mackenzie_nofp"]

    assert fp["roc_auc"] > naive_any["roc_auc"] + 0.15
    assert fp["brier_score"] < naive_any["brier_score"]
    assert fp["brier_score"] < nofp["brier_score"]
    assert fp["log_loss"] < nofp["log_loss"]
    assert fp["region_trend_mae"] < naive_any["region_trend_mae"]
    assert fp["region_trend_mae"] < nofp["region_trend_mae"]
    assert fp["ece"] < 0.05


def test_ecological_change_detection_and_paradox_resolution(results):
    reg_map = {r["region"]: r for r in results["analysis"]["regional_priorities"]}
    assert set(reg_map.keys()) == set(EXPECTED_REGIONS)

    # CENTRAL must be ranked highest ecological risk (genuine decline)
    assert reg_map["CENTRAL"]["rank"] == 1
    assert reg_map["CENTRAL"]["occ_delta_pp"] < -5.0

    # SOUTH naive boom must be corrected down (not a real boom)
    assert reg_map["SOUTH"]["naive_rel_pct"] > 5.0
    assert reg_map["SOUTH"]["occ_delta_pp"] < 2.0

    # NORTH naive collapse must be less extreme after effort/noise correction
    assert reg_map["NORTH"]["naive_rel_pct"] < -25.0
    assert reg_map["NORTH"]["occ_delta_pp"] > -12.0

    # Non-detection never implies extinction
    for sp in results["analysis"]["species_trends"]:
        assert sp["extinct_flag"] is False
        assert 0.0 <= sp["occ_w0"] <= 1.0
        assert 0.0 <= sp["occ_w3"] <= 1.0


def test_uncertainty_estimation_valid(results):
    unc = results["uncertainty"]
    assert unc["bootstrap_replicates"] >= 40
    assert 0.0 < unc["mean_ci_width"] < 0.6
    assert 0.0 <= unc["mean_entropy_bits"] <= 1.0
    assert 0.0 <= unc["cal_species_wave_95ci_coverage"] <= 1.0
    assert 0.0 <= unc["cal_region_wave_95ci_coverage"] <= 1.0
    assert unc["cal_fp_precision"] > 0.70
    assert unc["cal_ghost_precision"] > 0.50
    assert len(unc["by_region"]) == 3
    assert len(unc["by_wave"]) == 4


def test_offline_processing_without_network(monkeypatch):
    import socket

    def block_net(*args, **kwargs):
        raise RuntimeError(f"Network access attempted: {args}")

    monkeypatch.setattr(socket, "create_connection", block_net)
    inv = inspect_all_datasets()
    assert inv["total_datasets"] == 6
    bundle = run_preprocessing(save_processed=False)
    assert len(bundle.merged_surveys) == 57600
    res = get_results(force_recompute=False)
    opt = optimize_field_verification(res["analysis"]["site_priorities"], budget=30, min_per_region=2)
    assert opt["feasible"] is True and opt["total_budget_used"] <= 30


def test_optimization_strict_constraints(results):
    opt = results["optimization_default"]
    assert opt["feasible"] is True
    assert opt["total_budget_used"] <= OPTIMIZATION_BUDGET
    assert opt["remaining_budget"] == OPTIMIZATION_BUDGET - opt["total_budget_used"]
    assert opt["constraints_verified"]["budget_within_limit"] is True
    assert opt["constraints_verified"]["min_two_per_region_met"] is True

    # Verify costs match actual sites.csv verbatim
    raw_sites = pd.read_csv(DATA_DIR / RAW_FILES["sites"]).set_index("site_id")
    region_counts = {r: 0 for r in EXPECTED_REGIONS}
    recomputed_cost = 0
    for s in opt["selected_sites"]:
        actual_cost = int(raw_sites.loc[s["site_id"], "audit_cost"])
        actual_region = str(raw_sites.loc[s["site_id"], "region"])
        assert s["audit_cost"] == actual_cost
        assert s["region"] == actual_region
        recomputed_cost += actual_cost
        region_counts[actual_region] += 1

    assert recomputed_cost == opt["total_budget_used"]
    assert recomputed_cost <= OPTIMIZATION_BUDGET
    for r, count in region_counts.items():
        assert count >= MIN_SITES_PER_REGION, f"Region {r} has only {count} selected site(s)."


def test_optimization_reports_infeasibility_instead_of_violating(results):
    infeasible = optimize_field_verification(
        results["analysis"]["site_priorities"], budget=5, min_per_region=2
    )
    assert infeasible["feasible"] is False
    assert infeasible["status"] == "infeasible_budget"
    assert infeasible["selected_sites"] == []
    assert infeasible["minimum_required_budget"] == 6


def test_optimization_blind_only_mode(results):
    opt_blind = optimize_field_verification(
        results["analysis"]["site_priorities"], budget=30, min_per_region=2, split_filter="blind"
    )
    assert opt_blind["feasible"] is True
    assert opt_blind["total_budget_used"] <= 30
    assert all(s["split"] == "BLIND" for s in opt_blind["selected_sites"])
    assert opt_blind["constraints_verified"]["min_two_per_region_met"] is True


def test_api_endpoints_and_existing_health_preserved(client):
    # Existing EcoSage AI health check remains intact
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Mission 02 endpoints
    for ep in [
        "/api/ghost/overview",
        "/api/ghost/inventory",
        "/api/ghost/data-quality",
        "/api/ghost/occupancy",
        "/api/ghost/changes",
        "/api/ghost/uncertainty",
        "/api/ghost/regions",
        "/api/ghost/sites",
        "/api/ghost/optimize",
    ]:
        resp = client.get(ep)
        assert resp.status_code == 200, f"Endpoint {ep} failed: {resp.text}"

    # Custom POST optimize
    post_resp = client.post(
        "/api/ghost/optimize",
        json={"budget": 30, "min_per_region": 2, "split_filter": "blind", "weight_blind": 0.2},
    )
    assert post_resp.status_code == 200
    data = post_resp.json()
    assert data["feasible"] is True
    assert data["total_budget_used"] <= 30

    # Exports
    for fmt in ["json", "selected_csv", "species_csv", "sites_csv"]:
        exp = client.get(f"/api/ghost/export?format={fmt}")
        assert exp.status_code == 200
        assert len(exp.content) > 100
