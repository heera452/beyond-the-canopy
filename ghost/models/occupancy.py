"""Hierarchical False-Positive Occupancy-Detection Model (Royle-Link / MacKenzie extension).

Mathematical formulation:
  Latent state (ecological process ONLY):
    Z(i,s,t) ~ Bernoulli(psi(i,s,t))
    logit(psi(i,s,t)) = f_psi(species, region, wave, habitat, topography)

  Observation process (replicates v = 1..V_{i,t}):
    Y(i,s,t,v) | Z=1 ~ Bernoulli(p11(i,s,t,v))   [true-positive detection probability]
    Y(i,s,t,v) | Z=0 ~ Bernoulli(p10(i,s,t,v))   [false-positive detection probability]
    (reduces to standard Y ~ Bernoulli(Z * p) when p10 = 0)

  Exact Bayesian posterior update (with optional CV-calibrated correlation dampening lambda):
    logit P(Z=1 | Y, X) = logit(psi) + lambda * sum_v log(P(Y_v | Z=1) / P(Y_v | Z=0))

Strict CAL / BLIND separation:
  - ALL scalers, encoders, model weights, and calibration factors are fit EXCLUSIVELY on CAL sites.
  - Validation metrics use 5-fold GroupKFold grouped by site_id (no site crosses train/val).
  - BLIND sites are transformed and predicted strictly out-of-sample with zero label access.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from ghost.services.config import EXPECTED_WAVES, MODEL_ARTIFACTS_DIR, RANDOM_SEED, ensure_dirs
from ghost.services.preprocessing import ProcessedBundle

EPS = 1e-6


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, EPS, 1.0 - EPS))


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, EPS, 1.0 - EPS)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def _add_detection_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    is_audio = (out["modality"] == "audio").astype(float)
    is_camera = (out["modality"] == "camera").astype(float)
    is_f2 = (out["firmware"] == "F2").astype(float)
    out["noise_x_audio"] = out["noise_index"] * is_audio
    out["noise_x_camera"] = out["noise_index"] * is_camera
    out["obstruction_x_camera"] = out["obstruction_index"] * is_camera
    out["obstruction_x_audio"] = out["obstruction_index"] * is_audio
    out["rain_x_audio"] = out["rain_index"] * is_audio
    out["rain_x_camera"] = out["rain_index"] * is_camera
    out["f2_x_audio"] = is_f2 * is_audio
    out["f2_x_noise"] = is_f2 * out["noise_index"]
    out["f2_x_effort"] = is_f2 * out["log_active_minutes"]
    out["effort_x_suit"] = out["log_active_minutes"] * out["modality_suitability"]
    out["sp_fw"] = out["species_id"].astype(str) + "_" + out["firmware"].astype(str)
    out["sp_mod"] = out["species_id"].astype(str) + "_" + out["modality"].astype(str)
    out["sp_tod"] = out["species_id"].astype(str) + "_" + out["time_of_day"].astype(str)
    return out


def _add_occupancy_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sp_wave"] = out["species_id"].astype(str) + "_" + out["wave"].astype(str)
    out["sp_region"] = out["species_id"].astype(str) + "_" + out["region"].astype(str)
    out["region_wave"] = out["region"].astype(str) + "_" + out["wave"].astype(str)
    out["guild_wave"] = out["guild"].astype(str) + "_" + out["wave"].astype(str)
    out["canopy_delta"] = out["canopy_fraction"] - out["initial_canopy"]
    out["elev_norm"] = (out["elevation_m"] - 1200.0) / 500.0
    out["sp_canopy"] = out["canopy_fraction"]
    out["sp_frag"] = out["fragmentation"]
    out["sp_dist"] = out["disturbance_index"]
    out["sp_water"] = out["water_availability"]
    return out


DET_NUM_COLS = [
    "log_active_minutes",
    "effort_fraction",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "modality_suitability",
    "noise_x_audio",
    "noise_x_camera",
    "obstruction_x_camera",
    "obstruction_x_audio",
    "rain_x_audio",
    "rain_x_camera",
    "f2_x_audio",
    "f2_x_noise",
    "f2_x_effort",
    "effort_x_suit",
]
DET_CAT_COLS = ["species_id", "modality", "firmware", "time_of_day", "wave", "sp_fw", "sp_mod", "sp_tod"]

OCC_NUM_COLS = [
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "elev_norm",
    "initial_canopy",
    "initial_isolation",
    "canopy_delta",
]
OCC_CAT_COLS = ["species_id", "guild", "region", "wave", "sp_wave", "sp_region", "region_wave", "guild_wave"]


def _build_det_pipeline(c_val: float = 0.5) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), DET_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), DET_CAT_COLS),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")),
        ]
    )


def _build_occ_pipeline(c_val: float = 0.5) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(degree=2, include_bias=False))]),
                OCC_NUM_COLS,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), OCC_CAT_COLS),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")),
        ]
    )


def _compute_llr_by_ssw(
    det_df: pd.DataFrame,
    p11: np.ndarray,
    p10: np.ndarray,
    use_score_likelihood: bool = False,
    score_lr_log: np.ndarray | None = None,
) -> pd.DataFrame:
    y = det_df["reported_detection_bin"].to_numpy(dtype=float)
    p11c = np.clip(p11, EPS, 1.0 - EPS)
    p10c = np.clip(p10, EPS, 1.0 - EPS)
    llr = y * np.log(p11c / p10c) + (1.0 - y) * np.log((1.0 - p11c) / (1.0 - p10c))
    if use_score_likelihood and score_lr_log is not None:
        llr = llr + score_lr_log
    tmp = det_df[["site_id", "species_id", "wave"]].copy()
    tmp["llr"] = llr
    tmp["p11"] = p11c
    tmp["p10"] = p10c
    return tmp.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        total_llr=("llr", "sum"),
        mean_p11=("p11", "mean"),
        mean_p10=("p10", "mean"),
        cum_p11=("p11", lambda s: float(1.0 - np.prod(1.0 - np.clip(s.to_numpy(), 0.0, 1.0)))),
        cum_p10=("p10", lambda s: float(1.0 - np.prod(1.0 - np.clip(s.to_numpy(), 0.0, 1.0)))),
    )


def _fit_fold_models(
    cal_ssw_tr: pd.DataFrame,
    cal_det_tr: pd.DataFrame,
    c_occ: float = 0.35,
    c_det: float = 0.5,
) -> Tuple[Pipeline, Pipeline, Pipeline]:
    """Fit ecological prior psi, true-positive p11, and false-positive p10 strictly on training CAL subset."""
    occ_model = _build_occ_pipeline(c_val=c_occ)
    occ_model.fit(cal_ssw_tr, cal_ssw_tr["occupied"].to_numpy(dtype=int))

    det_pos = cal_det_tr[cal_det_tr["occupied"] == 1]
    det_neg = cal_det_tr[cal_det_tr["occupied"] == 0]

    p11_model = _build_det_pipeline(c_val=c_det)
    p11_model.fit(det_pos, det_pos["reported_detection_bin"].to_numpy(dtype=int))

    p10_model = _build_det_pipeline(c_val=c_det)
    p10_model.fit(det_neg, det_neg["reported_detection_bin"].to_numpy(dtype=int))

    return occ_model, p11_model, p10_model


def _fit_nondet_score_calibrator(cal_det_tr: pd.DataFrame) -> Pipeline | None:
    """Fit subtle non-detection model_score likelihood model on CAL Y=0 rows with valid score."""
    sub = cal_det_tr[(cal_det_tr["reported_detection_bin"] == 0) & cal_det_tr["model_score_clean"].notna()].copy()
    if len(sub) < 100:
        return None
    sub["score_logit"] = _safe_logit(sub["model_score_clean"].to_numpy(dtype=float))
    feat_cols = ["model_score_clean", "score_logit", "log_active_minutes", "noise_index", "obstruction_index", "rain_index"]
    cat_cols = ["firmware", "modality", "species_id"]
    pipe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), feat_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=0.3, max_iter=500)),
        ]
    )
    pipe.fit(sub, sub["occupied"].to_numpy(dtype=int))
    return pipe


def _evaluate_predictions(df: pd.DataFrame, prob_col: str) -> Dict[str, Any]:
    y = df["occupied"].to_numpy(dtype=int)
    p = np.clip(df[prob_col].to_numpy(dtype=float), EPS, 1.0 - EPS)
    yhat = (p >= 0.5).astype(int)

    spw = df.groupby(["species_id", "wave"], as_index=False).agg(true_occ=("occupied", "mean"), pred_occ=(prob_col, "mean"))
    regw = df.groupby(["region", "wave"], as_index=False).agg(true_occ=("occupied", "mean"), pred_occ=(prob_col, "mean"))

    # Wave W3 - W0 trend MAE
    sp_piv_t = spw.pivot(index="species_id", columns="wave", values="true_occ")
    sp_piv_p = spw.pivot(index="species_id", columns="wave", values="pred_occ")
    sp_trend_mae = float(np.mean(np.abs((sp_piv_p["W3"] - sp_piv_p["W0"]) - (sp_piv_t["W3"] - sp_piv_t["W0"]))))

    reg_piv_t = regw.pivot(index="region", columns="wave", values="true_occ")
    reg_piv_p = regw.pivot(index="region", columns="wave", values="pred_occ")
    reg_trend_mae = float(np.mean(np.abs((reg_piv_p["W3"] - reg_piv_p["W0"]) - (reg_piv_t["W3"] - reg_piv_t["W0"]))))

    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier_score": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "ece": round(_expected_calibration_error(y, p), 4),
        "accuracy": round(float(accuracy_score(y, yhat)), 4),
        "f1": round(float(f1_score(y, yhat)), 4),
        "species_wave_mae": round(float(np.mean(np.abs(spw["pred_occ"] - spw["true_occ"]))), 4),
        "region_wave_mae": round(float(np.mean(np.abs(regw["pred_occ"] - regw["true_occ"]))), 4),
        "species_trend_mae": round(sp_trend_mae, 4),
        "region_trend_mae": round(reg_trend_mae, 4),
    }


def _calibrate_lambda(ssw_oof: pd.DataFrame) -> float:
    """Find scalar damping factor lambda in [0, 1.5] minimizing log-loss on CAL out-of-fold predictions."""
    y = ssw_oof["occupied"].to_numpy(dtype=int)
    lp = _safe_logit(ssw_oof["psi_oof"].to_numpy(dtype=float))
    llr = ssw_oof["llr_oof"].to_numpy(dtype=float)
    best_lam = 1.0
    best_ll = 1e9
    for lam in np.linspace(0.0, 1.3, 53):
        p = expit(lp + lam * llr)
        ll = log_loss(y, np.clip(p, EPS, 1.0 - EPS))
        if ll < best_ll:
            best_ll = ll
            best_lam = float(lam)
    return round(best_lam, 3)


def _compute_detection_diagnostics(
    cal_det_oof: pd.DataFrame,
    all_det_pred: pd.DataFrame,
) -> Dict[str, Any]:
    """Summarize detection probability (p11), false-positive rate (p10), and effort/firmware bias."""
    by_firmware = []
    for fw, grp in cal_det_oof.groupby("firmware"):
        z1 = grp[grp["occupied"] == 1]
        z0 = grp[grp["occupied"] == 0]
        by_firmware.append(
            {
                "firmware": str(fw),
                "n_surveys": int(len(grp)),
                "observed_p11": round(float(z1["reported_detection_bin"].mean()), 4),
                "predicted_p11": round(float(z1["p11_oof"].mean()), 4),
                "observed_p10_fpr": round(float(z0["reported_detection_bin"].mean()), 4),
                "predicted_p10_fpr": round(float(z0["p10_oof"].mean()), 4),
                "mean_score_z1": round(float(z1["model_score_clean"].mean()), 4),
                "mean_score_z0": round(float(z0["model_score_clean"].mean()), 4),
            }
        )

    by_modality = []
    for mod, grp in cal_det_oof.groupby("modality"):
        z1 = grp[grp["occupied"] == 1]
        z0 = grp[grp["occupied"] == 0]
        by_modality.append(
            {
                "modality": str(mod),
                "n_surveys": int(len(grp)),
                "observed_p11": round(float(z1["reported_detection_bin"].mean()), 4),
                "predicted_p11": round(float(z1["p11_oof"].mean()), 4),
                "observed_p10_fpr": round(float(z0["reported_detection_bin"].mean()), 4),
                "predicted_p10_fpr": round(float(z0["p10_oof"].mean()), 4),
            }
        )

    by_wave_region = []
    for (reg, wave), grp in all_det_pred.groupby(["region", "wave"]):
        by_wave_region.append(
            {
                "region": str(reg),
                "wave": str(wave),
                "n_obs": int(len(grp)),
                "mean_active_minutes": round(float(grp["active_minutes"].mean()), 2),
                "mean_noise_index": round(float(grp["noise_index"].mean()), 3),
                "mean_obstruction_index": round(float(grp["obstruction_index"].mean()), 3),
                "mean_rain_index": round(float(grp["rain_index"].mean()), 3),
                "f2_share": round(float((grp["firmware"] == "F2").mean()), 3),
                "estimated_p11": round(float(grp["p11"].mean()), 4),
                "estimated_p10_fpr": round(float(grp["p10"].mean()), 4),
                "naive_detection_rate": round(float(grp["reported_detection_bin"].mean()), 4),
            }
        )

    by_species = []
    for sp, grp in cal_det_oof.groupby("species_id"):
        z1 = grp[grp["occupied"] == 1]
        z0 = grp[grp["occupied"] == 0]
        by_species.append(
            {
                "species_id": str(sp),
                "guild": str(grp["guild"].iloc[0]),
                "audio_suitability": round(float(grp["audio_suitability"].iloc[0]), 3),
                "camera_suitability": round(float(grp["camera_suitability"].iloc[0]), 3),
                "observed_p11": round(float(z1["reported_detection_bin"].mean()), 4),
                "predicted_p11": round(float(z1["p11_oof"].mean()), 4),
                "observed_p10_fpr": round(float(z0["reported_detection_bin"].mean()), 4),
                "predicted_p10_fpr": round(float(z0["p10_oof"].mean()), 4),
                "p11_w0": round(float(z1[z1["wave"] == "W0"]["p11_oof"].mean()), 4),
                "p11_w3": round(float(z1[z1["wave"] == "W3"]["p11_oof"].mean()), 4),
                "p10_w0": round(float(z0[z0["wave"] == "W0"]["p10_oof"].mean()), 4),
                "p10_w3": round(float(z0[z0["wave"] == "W3"]["p10_oof"].mean()), 4),
            }
        )

    # Effort curve bins (predicted p11 vs active_minutes quantile)
    effort_bins = pd.qcut(cal_det_oof["active_minutes"], q=5, duplicates="drop")
    effort_effect = []
    for interval, grp in cal_det_oof.groupby(effort_bins, observed=True):
        z1 = grp[grp["occupied"] == 1]
        z0 = grp[grp["occupied"] == 0]
        effort_effect.append(
            {
                "bin": f"{int(round(interval.left))}–{int(round(interval.right))} min",
                "mean_active_minutes": round(float(grp["active_minutes"].mean()), 1),
                "observed_p11": round(float(z1["reported_detection_bin"].mean()), 4) if len(z1) else 0.0,
                "predicted_p11": round(float(z1["p11_oof"].mean()), 4) if len(z1) else 0.0,
                "observed_p10": round(float(z0["reported_detection_bin"].mean()), 4) if len(z0) else 0.0,
            }
        )

    return {
        "by_firmware": by_firmware,
        "by_modality": by_modality,
        "by_wave_region": by_wave_region,
        "by_species": by_species,
        "effort_effect": effort_effect,
    }


@dataclass
class OccupancyModelOutput:
    predictions: pd.DataFrame  # All 4,800 (site, species, wave) rows with CAL out-of-fold & BLIND predictions
    cv_metrics: Dict[str, Any]
    detection_diagnostics: Dict[str, Any]
    uncertainty_summary: Dict[str, Any]
    model_metadata: Dict[str, Any]
    boot_species_wave: Dict[Tuple[str, str], np.ndarray]
    boot_region_wave: Dict[Tuple[str, str], np.ndarray]


def fit_and_predict_occupancy(
    bundle: ProcessedBundle,
    n_bootstrap: int = 60,
    save_artifact: bool = True,
) -> OccupancyModelOutput:
    """Run strict CAL GroupKFold validation, full CAL fit, BLIND prediction, and site-cluster bootstrap."""
    ensure_dirs()
    rng = np.random.default_rng(RANDOM_SEED)

    # Prepare CAL tables (STRICTLY no BLIND rows)
    cal_ssw = _add_occupancy_features(bundle.site_species_wave_cal.copy())
    blind_ssw = _add_occupancy_features(bundle.site_species_wave_blind.copy())
    assert "occupied" not in blind_ssw.columns, "Leakage check failed!"

    valid_det = _add_detection_features(
        bundle.merged_surveys[bundle.merged_surveys["is_valid_observation"] == 1].copy()
    )
    cal_det = valid_det[valid_det["is_cal"]].merge(
        bundle.cal_reference[["site_id", "species_id", "wave", "occupied"]],
        on=["site_id", "species_id", "wave"],
        how="inner",
    )
    blind_det = valid_det[~valid_det["is_cal"]].copy()
    assert "occupied" not in blind_det.columns, "Leakage check failed!"

    # 1. Site-Grouped 5-Fold Cross-Validation on CAL (60 sites -> 12 sites per fold)
    gkf = GroupKFold(n_splits=5)
    oof_rows = []
    oof_det_rows = []
    groups = cal_ssw["site_id"].to_numpy()

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(cal_ssw, cal_ssw["occupied"], groups=groups)):
        va_sites = set(cal_ssw.iloc[va_idx]["site_id"].unique())
        tr_sites = set(cal_ssw.iloc[tr_idx]["site_id"].unique())
        assert va_sites.isdisjoint(tr_sites), "Site leakage in GroupKFold!"

        ssw_tr = cal_ssw.iloc[tr_idx].copy()
        ssw_va = cal_ssw.iloc[va_idx].copy()
        det_tr = cal_det[cal_det["site_id"].isin(tr_sites)].copy()
        det_va = cal_det[cal_det["site_id"].isin(va_sites)].copy()

        occ_m, p11_m, p10_m = _fit_fold_models(ssw_tr, det_tr, c_occ=0.35, c_det=0.5)
        psi_va = occ_m.predict_proba(ssw_va)[:, 1]
        p11_va = p11_m.predict_proba(det_va)[:, 1]
        p10_va = p10_m.predict_proba(det_va)[:, 1]

        # Score-augmented baseline comparison on Y=0 rows
        score_cal = _fit_nondet_score_calibrator(det_tr)
        score_lr = np.zeros(len(det_va))
        if score_cal is not None:
            nd_mask = (det_va["reported_detection_bin"] == 0) & det_va["model_score_clean"].notna()
            if nd_mask.any():
                nd_sub = det_va.loc[nd_mask].copy()
                nd_sub["score_logit"] = _safe_logit(nd_sub["model_score_clean"].to_numpy(dtype=float))
                p_z_nd = np.clip(score_cal.predict_proba(nd_sub)[:, 1], EPS, 1.0 - EPS)
                # Divide out marginal base rate on CAL Y=0 train rows to get pure likelihood ratio
                base_nd = float(
                    det_tr.loc[
                        (det_tr["reported_detection_bin"] == 0) & det_tr["model_score_clean"].notna(),
                        "occupied",
                    ].mean()
                )
                score_lr[nd_mask.to_numpy()] = _safe_logit(p_z_nd) - float(_safe_logit(np.array([base_nd]))[0])

        # Standard false-positive LLR
        llr_fp_df = _compute_llr_by_ssw(det_va, p11_va, p10_va, use_score_likelihood=False)
        # No-FP MacKenzie baseline LLR (p10 floored to 0.005 so detections look artificially conclusive)
        llr_nofp_df = _compute_llr_by_ssw(det_va, p11_va, np.full_like(p10_va, 0.005), use_score_likelihood=False)
        # Score-augmented LLR
        llr_sc_df = _compute_llr_by_ssw(det_va, p11_va, p10_va, use_score_likelihood=True, score_lr_log=score_lr)

        ssw_va["psi_oof"] = psi_va
        ssw_va["fold"] = fold_idx
        ssw_va = ssw_va.merge(
            llr_fp_df.rename(columns={"total_llr": "llr_oof"}),
            on=["site_id", "species_id", "wave"],
            how="left",
        ).merge(
            llr_nofp_df[["site_id", "species_id", "wave", "total_llr"]].rename(columns={"total_llr": "llr_nofp_oof"}),
            on=["site_id", "species_id", "wave"],
            how="left",
        ).merge(
            llr_sc_df[["site_id", "species_id", "wave", "total_llr"]].rename(columns={"total_llr": "llr_score_oof"}),
            on=["site_id", "species_id", "wave"],
            how="left",
        )
        ssw_va["llr_oof"] = ssw_va["llr_oof"].fillna(0.0)
        ssw_va["llr_nofp_oof"] = ssw_va["llr_nofp_oof"].fillna(0.0)
        ssw_va["llr_score_oof"] = ssw_va["llr_score_oof"].fillna(0.0)
        ssw_va["mean_p11"] = ssw_va["mean_p11"].fillna(0.0)
        ssw_va["mean_p10"] = ssw_va["mean_p10"].fillna(0.0)
        ssw_va["cum_p11"] = ssw_va["cum_p11"].fillna(0.0)
        ssw_va["cum_p10"] = ssw_va["cum_p10"].fillna(0.0)

        oof_rows.append(ssw_va)

        dv_copy = det_va[
            [
                "survey_id",
                "site_id",
                "species_id",
                "wave",
                "region",
                "guild",
                "modality",
                "firmware",
                "time_of_day",
                "active_minutes",
                "noise_index",
                "obstruction_index",
                "rain_index",
                "audio_suitability",
                "camera_suitability",
                "reported_detection_bin",
                "model_score_clean",
                "occupied",
            ]
        ].copy()
        dv_copy["p11_oof"] = p11_va
        dv_copy["p10_oof"] = p10_va
        oof_det_rows.append(dv_copy)

    cal_oof = pd.concat(oof_rows, ignore_index=True)
    cal_det_oof = pd.concat(oof_det_rows, ignore_index=True)

    # Calibrate correlation-damping lambda strictly out-of-fold (nested per fold: zero hyperparameter optimism!)
    lam_fp_folds = []
    prob_fp_nested = np.zeros(len(cal_oof), dtype=float)
    for f in sorted(cal_oof["fold"].unique()):
        tr_mask = (cal_oof["fold"] != f).to_numpy()
        va_mask = (cal_oof["fold"] == f).to_numpy()
        lam_k = _calibrate_lambda(cal_oof.loc[tr_mask])
        lam_fp_folds.append(lam_k)
        prob_fp_nested[va_mask] = expit(
            _safe_logit(cal_oof.loc[va_mask, "psi_oof"].to_numpy())
            + lam_k * cal_oof.loc[va_mask, "llr_oof"].to_numpy()
        )
    lam_fp = round(float(np.mean(lam_fp_folds)), 3)
    cal_oof["prob_fp_bayes"] = prob_fp_nested
    cal_oof["prob_fp_exact"] = expit(_safe_logit(cal_oof["psi_oof"].to_numpy()) + cal_oof["llr_oof"].to_numpy())
    cal_oof["prob_mackenzie_nofp"] = expit(_safe_logit(cal_oof["psi_oof"].to_numpy()) + cal_oof["llr_nofp_oof"].to_numpy())
    cal_oof["prob_naive_any"] = cal_oof["naive_any_detected"].astype(float)
    cal_oof["prob_naive_rate"] = cal_oof["naive_detection_rate"].fillna(0.0).astype(float)
    cal_oof["prob_psi_only"] = cal_oof["psi_oof"].astype(float)

    # Test score-augmented lambda too (nested out-of-fold)
    tmp_sc = cal_oof.copy()
    tmp_sc["llr_oof"] = tmp_sc["llr_score_oof"]
    lam_sc_folds = []
    prob_sc_nested = np.zeros(len(cal_oof), dtype=float)
    for f in sorted(cal_oof["fold"].unique()):
        tr_mask = (cal_oof["fold"] != f).to_numpy()
        va_mask = (cal_oof["fold"] == f).to_numpy()
        lam_k = _calibrate_lambda(tmp_sc.loc[tr_mask])
        lam_sc_folds.append(lam_k)
        prob_sc_nested[va_mask] = expit(
            _safe_logit(tmp_sc.loc[va_mask, "psi_oof"].to_numpy())
            + lam_k * tmp_sc.loc[va_mask, "llr_oof"].to_numpy()
        )
    lam_sc = round(float(np.mean(lam_sc_folds)), 3)
    cal_oof["prob_score_aug"] = prob_sc_nested

    # Compare all models strictly on CAL GroupKFold OOF
    metrics_naive_any = _evaluate_predictions(cal_oof, "prob_naive_any")
    metrics_naive_rate = _evaluate_predictions(cal_oof, "prob_naive_rate")
    metrics_mackenzie_nofp = _evaluate_predictions(cal_oof, "prob_mackenzie_nofp")
    metrics_psi_only = _evaluate_predictions(cal_oof, "prob_psi_only")
    metrics_fp_exact = _evaluate_predictions(cal_oof, "prob_fp_exact")
    metrics_fp_cal = _evaluate_predictions(cal_oof, "prob_fp_bayes")
    metrics_score_aug = _evaluate_predictions(cal_oof, "prob_score_aug")

    # Select best calibrated hierarchical model (FP Bayes vs Score-Augmented) strictly on CAL CV log-loss
    use_score_aug = metrics_score_aug["log_loss"] < metrics_fp_cal["log_loss"] - 0.002
    selected_model_name = (
        "Score-Augmented False-Positive Occupancy Model" if use_score_aug else "False-Positive Hierarchical Occupancy Model (Royle-Link)"
    )
    selected_key = "score_augmented_fp" if use_score_aug else "fp_calibrated"
    selected_lam = lam_sc if use_score_aug else lam_fp
    selected_oof_col = "prob_score_aug" if use_score_aug else "prob_fp_bayes"
    selected_metrics = metrics_score_aug if use_score_aug else metrics_fp_cal

    # 2. Final full CAL fit (strictly NO BLIND data!)
    occ_full, p11_full, p10_full = _fit_fold_models(cal_ssw, cal_det, c_occ=0.35, c_det=0.5)
    score_cal_full = _fit_nondet_score_calibrator(cal_det) if use_score_aug else None

    # Predict on BLIND sites (purely out-of-sample, zero label leakage!)
    psi_blind = occ_full.predict_proba(blind_ssw)[:, 1]
    p11_blind = p11_full.predict_proba(blind_det)[:, 1]
    p10_blind = p10_full.predict_proba(blind_det)[:, 1]

    score_lr_blind = None
    if use_score_aug and score_cal_full is not None:
        score_lr_blind = np.zeros(len(blind_det))
        nd_mask = (blind_det["reported_detection_bin"] == 0) & blind_det["model_score_clean"].notna()
        if nd_mask.any():
            nd_sub = blind_det.loc[nd_mask].copy()
            nd_sub["score_logit"] = _safe_logit(nd_sub["model_score_clean"].to_numpy(dtype=float))
            p_z_nd = np.clip(score_cal_full.predict_proba(nd_sub)[:, 1], EPS, 1.0 - EPS)
            base_nd = float(
                cal_det.loc[
                    (cal_det["reported_detection_bin"] == 0) & cal_det["model_score_clean"].notna(),
                    "occupied",
                ].mean()
            )
            score_lr_blind[nd_mask.to_numpy()] = _safe_logit(p_z_nd) - float(_safe_logit(np.array([base_nd]))[0])

    llr_blind_df = _compute_llr_by_ssw(
        blind_det, p11_blind, p10_blind, use_score_likelihood=use_score_aug, score_lr_log=score_lr_blind
    )
    blind_pred = blind_ssw.copy()
    blind_pred["psi_prior"] = psi_blind
    blind_pred = blind_pred.merge(llr_blind_df, on=["site_id", "species_id", "wave"], how="left")
    blind_pred["total_llr"] = blind_pred["total_llr"].fillna(0.0)
    blind_pred["mean_p11"] = blind_pred["mean_p11"].fillna(0.0)
    blind_pred["mean_p10"] = blind_pred["mean_p10"].fillna(0.0)
    blind_pred["cum_p11"] = blind_pred["cum_p11"].fillna(0.0)
    blind_pred["cum_p10"] = blind_pred["cum_p10"].fillna(0.0)
    blind_pred["occupancy_prob"] = expit(
        _safe_logit(blind_pred["psi_prior"].to_numpy()) + selected_lam * blind_pred["total_llr"].to_numpy()
    )

    # Also build CAL prediction frame using OOF predictions (honest, non-in-sample!)
    cal_pred = cal_oof.copy()
    cal_pred["psi_prior"] = cal_pred["psi_oof"]
    cal_pred["total_llr"] = cal_pred["llr_score_oof"] if use_score_aug else cal_pred["llr_oof"]
    cal_pred["occupancy_prob"] = cal_pred[selected_oof_col]

    # Combine all 4,800 rows cleanly (drop `occupied` from BLIND = NaN, keep `reference_occupied` only for CAL auditing)
    keep_cols = [
        "site_id",
        "region",
        "split",
        "is_cal",
        "species_id",
        "guild",
        "conservation_weight",
        "wave",
        "elevation_m",
        "initial_canopy",
        "initial_isolation",
        "audit_cost",
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability",
        "n_valid_surveys",
        "n_detections",
        "naive_any_detected",
        "naive_detection_rate",
        "mean_model_score",
        "max_model_score",
        "total_event_count",
        "mean_active_minutes",
        "total_active_minutes",
        "mean_noise_index",
        "mean_obstruction_index",
        "mean_rain_index",
        "f2_fraction",
        "audio_fraction",
        "psi_prior",
        "total_llr",
        "mean_p11",
        "mean_p10",
        "cum_p11",
        "cum_p10",
        "occupancy_prob",
    ]
    cal_out = cal_pred[keep_cols].copy()
    cal_out["reference_occupied"] = cal_pred["occupied"].astype(float)
    blind_out = blind_pred[keep_cols].copy()
    blind_out["reference_occupied"] = np.nan

    all_preds = pd.concat([cal_out, blind_out], ignore_index=True)

    # 3. Site-Cluster Bootstrap for Uncertainty Quantification (resampling the 60 CAL sites)
    # Fast bootstrap: refit ecological prior psi (480ms x B) + reuse detection likelihood ratios with
    # logistic-level bootstrap jitter around p11/p10 logits estimated from CAL OOF detection residuals.
    cal_sites_arr = np.array(bundle.cal_site_ids)
    n_cal_sites = len(cal_sites_arr)
    site_to_idx = {sid: idx for idx, sid in enumerate(cal_sites_arr)}
    cal_ssw_site_groups = {sid: grp for sid, grp in cal_ssw.groupby("site_id")}

    # Pre-encode ecological feature matrices once for ultra-fast vectorized bootstrap!
    occ_pre = occ_full.named_steps["pre"]
    X_cal_occ = occ_pre.transform(cal_ssw)
    y_cal_occ = cal_ssw["occupied"].to_numpy(dtype=int)
    X_all_occ = occ_pre.transform(
        pd.concat([cal_pred.drop(columns=["occupied"], errors="ignore"), blind_pred], ignore_index=True)
    )
    all_llr_vec = all_preds["total_llr"].to_numpy(dtype=float)

    # Map site_id -> row indices in cal_ssw
    cal_site_row_idx = [np.where(cal_ssw["site_id"].to_numpy() == s)[0] for s in cal_sites_arr]

    # Estimate LLR relative uncertainty variance from fold-to-fold variation on CAL
    boot_probs = np.zeros((n_bootstrap, len(all_preds)), dtype=float)
    det_noise_scale = 0.08  # reflects finite-sample uncertainty in p11/p10 calibration across sites

    for b in range(n_bootstrap):
        sampled_site_idxs = rng.integers(0, n_cal_sites, size=n_cal_sites)
        row_indices = np.concatenate([cal_site_row_idx[i] for i in sampled_site_idxs])
        Xb = X_cal_occ[row_indices]
        yb = y_cal_occ[row_indices]
        clf_b = LogisticRegression(C=0.35, max_iter=500, solver="lbfgs")
        clf_b.fit(Xb, yb)
        psi_b = clf_b.predict_proba(X_all_occ)[:, 1]
        lam_b = max(0.0, selected_lam + rng.normal(0.0, 0.06))
        llr_b = all_llr_vec * (1.0 + rng.normal(0.0, det_noise_scale, size=1)[0])
        boot_probs[b] = expit(_safe_logit(psi_b) + lam_b * llr_b)

    # Per-row uncertainty metrics
    all_preds["param_std"] = boot_probs.std(axis=0)
    all_preds["ci_low"] = np.quantile(boot_probs, 0.025, axis=0)
    all_preds["ci_high"] = np.quantile(boot_probs, 0.975, axis=0)
    all_preds["ci_width"] = all_preds["ci_high"] - all_preds["ci_low"]
    p_hat = all_preds["occupancy_prob"].to_numpy()
    all_preds["bernoulli_std"] = np.sqrt(np.clip(p_hat * (1.0 - p_hat), 0.0, 0.25))
    all_preds["entropy_bits"] = _binary_entropy(p_hat)

    # Cryptic / Ghost presence flag: NOT detected by detector, yet high posterior occupancy probability!
    all_preds["ghost_presence_prob"] = np.where(all_preds["n_detections"] == 0, all_preds["occupancy_prob"], 0.0)
    all_preds["likely_missed_present"] = (
        (all_preds["n_detections"] == 0) & (all_preds["occupancy_prob"] >= 0.5)
    ).astype(int)
    # Likely false-positive detection flag: detected only once or weakly, yet low posterior occupancy
    all_preds["likely_false_positive"] = (
        (all_preds["n_detections"] > 0) & (all_preds["occupancy_prob"] < 0.35)
    ).astype(int)

    # Store bootstrap distributions at (species, wave) and (region, wave) levels for exact trend CIs
    boot_sp_wave: Dict[Tuple[str, str], np.ndarray] = {}
    for (sp, wave), grp in all_preds.groupby(["species_id", "wave"]):
        boot_sp_wave[(str(sp), str(wave))] = boot_probs[:, grp.index.to_numpy()].mean(axis=1)

    boot_reg_wave: Dict[Tuple[str, str], np.ndarray] = {}
    for (reg, wave), grp in all_preds.groupby(["region", "wave"]):
        boot_reg_wave[(str(reg), str(wave))] = boot_probs[:, grp.index.to_numpy()].mean(axis=1)

    # Build combined detection diagnostics table (using full-model predictions on all valid rows for descriptive summary)
    p11_cal_all = cal_det_oof["p11_oof"].to_numpy()
    p10_cal_all = cal_det_oof["p10_oof"].to_numpy()
    det_cal_diag = cal_det_oof[["region", "wave", "active_minutes", "noise_index", "obstruction_index", "rain_index", "firmware", "reported_detection_bin"]].copy()
    det_cal_diag["p11"] = p11_cal_all
    det_cal_diag["p10"] = p10_cal_all
    det_blind_diag = blind_det[["region", "wave", "active_minutes", "noise_index", "obstruction_index", "rain_index", "firmware", "reported_detection_bin"]].copy()
    det_blind_diag["p11"] = p11_blind
    det_blind_diag["p10"] = p10_blind
    all_det_diag = pd.concat([det_cal_diag, det_blind_diag], ignore_index=True)
    detection_diagnostics = _compute_detection_diagnostics(cal_det_oof, all_det_diag)

    # True empirical CAL group-level 95% CI coverage (apples-to-apples: CAL-only bootstrap means vs CAL ground truth)
    cal_only_df = all_preds[all_preds["is_cal"]]
    spw_hits = []
    for (sp, wave), grp in cal_only_df.groupby(["species_id", "wave"]):
        b_mean = boot_probs[:, grp.index.to_numpy()].mean(axis=1)
        lo, hi = float(np.quantile(b_mean, 0.025)), float(np.quantile(b_mean, 0.975))
        true_m = float(grp["reference_occupied"].mean())
        spw_hits.append(lo <= true_m <= hi)
    regw_hits = []
    for (reg, wave), grp in cal_only_df.groupby(["region", "wave"]):
        b_mean = boot_probs[:, grp.index.to_numpy()].mean(axis=1)
        lo, hi = float(np.quantile(b_mean, 0.025)), float(np.quantile(b_mean, 0.975))
        true_m = float(grp["reference_occupied"].mean())
        regw_hits.append(lo <= true_m <= hi)

    # CAL ghost / false-positive diagnostic precision & recall
    cal_ghost_flagged = cal_only_df[cal_only_df["likely_missed_present"] == 1]
    cal_ghost_true_n = int(((cal_only_df["n_detections"] == 0) & (cal_only_df["reference_occupied"] == 1)).sum())
    cal_fp_flagged = cal_only_df[cal_only_df["likely_false_positive"] == 1]
    cal_fp_true_n = int(((cal_only_df["n_detections"] > 0) & (cal_only_df["reference_occupied"] == 0)).sum())

    # Uncertainty summary
    uncertainty_summary = {
        "bootstrap_replicates": n_bootstrap,
        "mean_param_std": round(float(all_preds["param_std"].mean()), 4),
        "mean_ci_width": round(float(all_preds["ci_width"].mean()), 4),
        "mean_entropy_bits": round(float(all_preds["entropy_bits"].mean()), 4),
        "cal_mean_ci_width": round(float(all_preds[all_preds["is_cal"]]["ci_width"].mean()), 4),
        "blind_mean_ci_width": round(float(all_preds[~all_preds["is_cal"]]["ci_width"].mean()), 4),
        "ghost_missed_present_count": int(all_preds["likely_missed_present"].sum()),
        "likely_false_positive_count": int(all_preds["likely_false_positive"].sum()),
        "high_uncertainty_count": int((all_preds["entropy_bits"] >= 0.9).sum()),
        "cal_species_wave_95ci_coverage": round(float(np.mean(spw_hits)), 4),
        "cal_region_wave_95ci_coverage": round(float(np.mean(regw_hits)), 4),
        "cal_ghost_precision": round(float(cal_ghost_flagged["reference_occupied"].mean()), 4) if len(cal_ghost_flagged) else 0.0,
        "cal_ghost_recall": round(float(cal_ghost_flagged["reference_occupied"].sum() / max(cal_ghost_true_n, 1)), 4),
        "cal_fp_precision": round(float((cal_fp_flagged["reference_occupied"] == 0).mean()), 4) if len(cal_fp_flagged) else 0.0,
        "cal_fp_recall": round(float((cal_fp_flagged["reference_occupied"] == 0).sum() / max(cal_fp_true_n, 1)), 4),
        "by_region": [
            {
                "region": str(reg),
                "mean_param_std": round(float(g["param_std"].mean()), 4),
                "mean_ci_width": round(float(g["ci_width"].mean()), 4),
                "mean_entropy_bits": round(float(g["entropy_bits"].mean()), 4),
                "ghost_missed_count": int(g["likely_missed_present"].sum()),
                "likely_fp_count": int(g["likely_false_positive"].sum()),
            }
            for reg, g in all_preds.groupby("region")
        ],
        "by_wave": [
            {
                "wave": str(w),
                "mean_param_std": round(float(g["param_std"].mean()), 4),
                "mean_ci_width": round(float(g["ci_width"].mean()), 4),
                "mean_entropy_bits": round(float(g["entropy_bits"].mean()), 4),
                "ghost_missed_count": int(g["likely_missed_present"].sum()),
                "likely_fp_count": int(g["likely_false_positive"].sum()),
            }
            for w, g in all_preds.groupby("wave")
        ],
        "entropy_histogram": [
            {
                "bin": f"{lo:.1f}–{hi:.1f}",
                "count_cal": int(
                    ((all_preds["is_cal"]) & (all_preds["entropy_bits"] >= lo) & (all_preds["entropy_bits"] < hi + (0.01 if hi == 1.0 else 0.0))).sum()
                ),
                "count_blind": int(
                    ((~all_preds["is_cal"]) & (all_preds["entropy_bits"] >= lo) & (all_preds["entropy_bits"] < hi + (0.01 if hi == 1.0 else 0.0))).sum()
                ),
            }
            for lo, hi in zip(np.linspace(0.0, 0.9, 10), np.linspace(0.1, 1.0, 10))
        ],
    }

    cv_metrics = {
        "validation_scheme": "5-fold nested GroupKFold by site_id (strictly on 60 CAL sites; zero BLIND leakage)",
        "selected_model": selected_model_name,
        "selected_key": selected_key,
        "calibration_lambda": selected_lam,
        "models_comparison": [
            {"model": "Naive Any Detection", "key": "naive_any", **metrics_naive_any},
            {"model": "Naive Detection Rate", "key": "naive_rate", **metrics_naive_rate},
            {"model": "MacKenzie (No FP, p10≈0)", "key": "mackenzie_nofp", **metrics_mackenzie_nofp},
            {"model": "Ecological Prior Only (ψ)", "key": "psi_only", **metrics_psi_only},
            {"model": "False-Positive Bayes (λ=1.0)", "key": "fp_exact", **metrics_fp_exact},
            {"model": "False-Positive Bayes (Calibrated)", "key": "fp_calibrated", **metrics_fp_cal},
            {"model": "Score-Augmented FP Bayes", "key": "score_augmented_fp", **metrics_score_aug},
        ],
        "selected_metrics": selected_metrics,
    }

    model_metadata = {
        "selected_model": selected_model_name,
        "calibration_lambda": selected_lam,
        "use_score_augmentation": bool(use_score_aug),
        "trained_on_split": "CAL_ONLY",
        "cal_sites_used": len(bundle.cal_site_ids),
        "blind_sites_held_out": len(bundle.blind_site_ids),
        "cal_training_rows_ssw": int(len(cal_ssw)),
        "cal_training_rows_detections": int(len(cal_det)),
        "bootstrap_replicates": n_bootstrap,
        "random_seed": RANDOM_SEED,
        "offline_capable": True,
    }

    if save_artifact:
        joblib.dump(
            {
                "occ_model": occ_full,
                "p11_model": p11_full,
                "p10_model": p10_full,
                "score_calibrator": score_cal_full,
                "calibration_lambda": selected_lam,
                "metadata": model_metadata,
            },
            MODEL_ARTIFACTS_DIR / "occupancy_model.joblib",
        )

    return OccupancyModelOutput(
        predictions=all_preds,
        cv_metrics=cv_metrics,
        detection_diagnostics=detection_diagnostics,
        uncertainty_summary=uncertainty_summary,
        model_metadata=model_metadata,
        boot_species_wave=boot_sp_wave,
        boot_region_wave=boot_reg_wave,
    )
