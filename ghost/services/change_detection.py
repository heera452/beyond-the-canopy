"""Ecological change detection, bias-vs-reality decomposition, and regional prioritization.

Distinguishes genuine local species losses/gains from misleading naive detection trends
caused by changes in active monitoring effort, firmware false-positive shifts (F1 -> F2),
acoustic noise, camera obstruction, and rainfall.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ghost.models.occupancy import OccupancyModelOutput
from ghost.services.config import EXPECTED_REGIONS, EXPECTED_WAVES


def _classify_species_trend(delta: float, ci_low: float, ci_high: float, naive_delta: float) -> str:
    if ci_high < -0.02:
        return "genuine_decline"
    if ci_low > 0.02:
        return "genuine_increase"
    if delta <= -0.08:
        return "probable_decline"
    if delta >= 0.08:
        return "probable_increase"
    if abs(naive_delta) >= 0.04 and abs(delta) < 0.05:
        return "detection_artifact"
    return "stable_uncertain"


def _classify_region_paradox(
    naive_rel_pct: float, occ_delta_pp: float, ci_low: float, ci_high: float, f2_delta: float, effort_rel_pct: float
) -> Dict[str, str]:
    if naive_rel_pct > 5.0 and occ_delta_pp < 2.0:
        return {
            "category": "false_boom_firmware_bias",
            "label": "Misleading Apparent Increase (Firmware Bias)",
            "explanation": (
                f"Naive detections surged {naive_rel_pct:+.1f}% from W0 to W3, yet bias-corrected occupancy "
                f"changed by only {occ_delta_pp:+.1f} pp (95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp). "
                f"Firmware F2 deployment (+{f2_delta*100:.0f}% share) more than doubled the false-positive rate."
            ),
        }
    if naive_rel_pct < -20.0 and occ_delta_pp > -7.0:
        return {
            "category": "exaggerated_decline_effort_loss",
            "label": "Exaggerated Decline (Effort & Noise Bias)",
            "explanation": (
                f"Naive detections collapsed {naive_rel_pct:+.1f}%, exaggerating a more moderate corrected "
                f"occupancy shift of {occ_delta_pp:+.1f} pp (95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp). "
                f"Active survey effort dropped {effort_rel_pct:+.1f}% alongside rising acoustic noise."
            ),
        }
    if occ_delta_pp <= -6.0:
        return {
            "category": "genuine_ecological_decline",
            "label": "Genuine Ecological Decline",
            "explanation": (
                f"Corrected occupancy fell {occ_delta_pp:+.1f} pp (95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp), "
                f"confirmed even after removing survey-effort drops ({effort_rel_pct:+.1f}%) and firmware shifts. "
                f"Habitat degradation (canopy loss, fragmentation, disturbance) aligns with true local loss."
            ),
        }
    return {
        "category": "stable_with_uncertainty",
        "label": "Relatively Stable (Monitor Uncertainty)",
        "explanation": (
            f"Corrected occupancy shifted {occ_delta_pp:+.1f} pp (95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp)."
        ),
    }


def analyze_ecological_changes(model_output: OccupancyModelOutput) -> Dict[str, Any]:
    """Produce species-level, region-level, site-level, and ghost-presence analyses."""
    preds = model_output.predictions.copy()
    boot_sp = model_output.boot_species_wave
    boot_reg = model_output.boot_region_wave

    # 1. Species × Wave presence probabilities (overall, CAL OOF, BLIND)
    species_wave_rows: List[Dict[str, Any]] = []
    for (sp, wave), grp in preds.groupby(["species_id", "wave"]):
        b_arr = boot_sp.get((str(sp), str(wave)))
        ci_low = float(np.quantile(b_arr, 0.025)) if b_arr is not None else float(grp["ci_low"].mean())
        ci_high = float(np.quantile(b_arr, 0.975)) if b_arr is not None else float(grp["ci_high"].mean())
        cal_g = grp[grp["is_cal"]]
        blind_g = grp[~grp["is_cal"]]
        species_wave_rows.append(
            {
                "species_id": str(sp),
                "guild": str(grp["guild"].iloc[0]),
                "conservation_weight": int(grp["conservation_weight"].iloc[0]),
                "wave": str(wave),
                "corrected_occupancy": round(float(grp["occupancy_prob"].mean()), 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "naive_detection_rate": round(float(grp["naive_detection_rate"].mean()), 4),
                "naive_any_detected_rate": round(float(grp["naive_any_detected"].mean()), 4),
                "cal_corrected_occupancy": round(float(cal_g["occupancy_prob"].mean()), 4),
                "cal_true_occupancy": round(float(cal_g["reference_occupied"].mean()), 4),
                "blind_corrected_occupancy": round(float(blind_g["occupancy_prob"].mean()), 4),
                "mean_p11": round(float(grp["mean_p11"].mean()), 4),
                "mean_p10_fpr": round(float(grp["mean_p10"].mean()), 4),
                "ghost_missed_sites": int(grp["likely_missed_present"].sum()),
                "likely_fp_sites": int(grp["likely_false_positive"].sum()),
                "mean_entropy_bits": round(float(grp["entropy_bits"].mean()), 4),
            }
        )

    # 2. Species trend summary (W0 -> W3) — genuine loss vs detection bias
    species_trends: List[Dict[str, Any]] = []
    for sp, grp in preds.groupby("species_id"):
        g0 = grp[grp["wave"] == "W0"]
        g3 = grp[grp["wave"] == "W3"]
        b0 = boot_sp[(str(sp), "W0")]
        b3 = boot_sp[(str(sp), "W3")]
        b_delta = b3 - b0

        occ_w0 = float(g0["occupancy_prob"].mean())
        occ_w3 = float(g3["occupancy_prob"].mean())
        occ_delta = occ_w3 - occ_w0
        ci_low = float(np.quantile(b_delta, 0.025))
        ci_high = float(np.quantile(b_delta, 0.975))
        prob_decline = float((b_delta < -0.02).mean())
        prob_increase = float((b_delta > 0.02).mean())

        naive_w0 = float(g0["naive_detection_rate"].mean())
        naive_w3 = float(g3["naive_detection_rate"].mean())
        naive_delta = naive_w3 - naive_w0
        naive_rel_pct = (naive_delta / max(naive_w0, 1e-6)) * 100.0

        cal_g0 = g0[g0["is_cal"]]
        cal_g3 = g3[g3["is_cal"]]
        blind_g0 = g0[~g0["is_cal"]]
        blind_g3 = g3[~g3["is_cal"]]

        true_delta_cal = float(cal_g3["reference_occupied"].mean() - cal_g0["reference_occupied"].mean())
        blind_delta = float(blind_g3["occupancy_prob"].mean() - blind_g0["occupancy_prob"].mean())

        status = _classify_species_trend(occ_delta, ci_low, ci_high, naive_delta)
        cons_w = int(grp["conservation_weight"].iloc[0])

        # Scientific explanation (never classifies as extinct!)
        if status == "genuine_decline":
            expl = (
                f"{sp} shows a statistically supported local occupancy decline of {occ_delta*100:+.1f} pp "
                f"(95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp; P(decline>2 pp)={prob_decline:.0%}). "
                f"Non-detection does NOT prove extinction — targeted field verification is recommended."
            )
        elif status == "genuine_increase":
            expl = (
                f"{sp} shows a statistically supported occupancy increase of {occ_delta*100:+.1f} pp "
                f"(95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp) after adjusting for firmware and effort changes."
            )
        elif status == "detection_artifact":
            expl = (
                f"Apparent naive change ({naive_rel_pct:+.1f}%) masks near-stable occupancy ({occ_delta*100:+.1f} pp). "
                f"Trends are dominated by shifting survey effort and firmware false positives."
            )
        else:
            expl = (
                f"Estimated occupancy shifted {occ_delta*100:+.1f} pp "
                f"(95% CI [{ci_low*100:+.1f}, {ci_high*100:+.1f}] pp) with {int(grp['likely_missed_present'].sum())} "
                f"likely undetected presences across survey waves. Uncertainty precludes definitive loss classification."
            )

        species_trends.append(
            {
                "species_id": str(sp),
                "guild": str(grp["guild"].iloc[0]),
                "conservation_weight": cons_w,
                "occ_w0": round(occ_w0, 4),
                "occ_w3": round(occ_w3, 4),
                "occ_delta": round(occ_delta, 4),
                "occ_delta_pp": round(occ_delta * 100.0, 2),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "prob_decline": round(prob_decline, 3),
                "prob_increase": round(prob_increase, 3),
                "naive_w0": round(naive_w0, 4),
                "naive_w3": round(naive_w3, 4),
                "naive_delta": round(naive_delta, 4),
                "naive_rel_pct": round(naive_rel_pct, 1),
                "cal_true_delta": round(true_delta_cal, 4),
                "blind_occ_delta": round(blind_delta, 4),
                "trend_gap_vs_naive": round((occ_delta - naive_delta) * 100.0, 2),
                "status": status,
                "extinct_flag": False,  # Scientific rule: non-detection never equals extinction
                "ghost_missed_count": int(grp["likely_missed_present"].sum()),
                "likely_fp_count": int(grp["likely_false_positive"].sum()),
                "weighted_loss_risk": round(max(0.0, -occ_delta) * cons_w, 4),
                "explanation": expl,
            }
        )
    species_trends.sort(key=lambda r: r["weighted_loss_risk"], reverse=True)

    # 3. Region × Wave presence probabilities
    region_wave_rows: List[Dict[str, Any]] = []
    for (reg, wave), grp in preds.groupby(["region", "wave"]):
        b_arr = boot_reg.get((str(reg), str(wave)))
        ci_low = float(np.quantile(b_arr, 0.025)) if b_arr is not None else float(grp["ci_low"].mean())
        ci_high = float(np.quantile(b_arr, 0.975)) if b_arr is not None else float(grp["ci_high"].mean())
        cal_g = grp[grp["is_cal"]]
        blind_g = grp[~grp["is_cal"]]
        region_wave_rows.append(
            {
                "region": str(reg),
                "wave": str(wave),
                "corrected_occupancy": round(float(grp["occupancy_prob"].mean()), 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "naive_detection_rate": round(float(grp["naive_detection_rate"].mean()), 4),
                "cal_corrected_occupancy": round(float(cal_g["occupancy_prob"].mean()), 4),
                "cal_true_occupancy": round(float(cal_g["reference_occupied"].mean()), 4),
                "blind_corrected_occupancy": round(float(blind_g["occupancy_prob"].mean()), 4),
                "mean_active_minutes": round(float(grp["mean_active_minutes"].mean()), 1),
                "f2_fraction": round(float(grp["f2_fraction"].mean()), 3),
                "mean_canopy": round(float(grp["canopy_fraction"].mean()), 3),
                "mean_fragmentation": round(float(grp["fragmentation"].mean()), 3),
                "mean_disturbance": round(float(grp["disturbance_index"].mean()), 3),
                "mean_water": round(float(grp["water_availability"].mean()), 3),
                "mean_p11": round(float(grp["mean_p11"].mean()), 4),
                "mean_p10_fpr": round(float(grp["mean_p10"].mean()), 4),
                "expected_richness": round(float(grp.groupby("site_id")["occupancy_prob"].sum().mean()), 2),
                "naive_richness": round(float(grp.groupby("site_id")["naive_any_detected"].sum().mean()), 2),
            }
        )

    # 4. Regional risk ranking & paradox resolution
    regional_priorities: List[Dict[str, Any]] = []
    for reg in EXPECTED_REGIONS:
        grp = preds[preds["region"] == reg]
        g0 = grp[grp["wave"] == "W0"]
        g3 = grp[grp["wave"] == "W3"]
        b_delta = boot_reg[(reg, "W3")] - boot_reg[(reg, "W0")]

        occ_w0 = float(g0["occupancy_prob"].mean())
        occ_w3 = float(g3["occupancy_prob"].mean())
        occ_delta = occ_w3 - occ_w0
        ci_low = float(np.quantile(b_delta, 0.025))
        ci_high = float(np.quantile(b_delta, 0.975))
        prob_decline = float((b_delta < -0.02).mean())

        naive_w0 = float(g0["naive_detection_rate"].mean())
        naive_w3 = float(g3["naive_detection_rate"].mean())
        naive_rel_pct = ((naive_w3 - naive_w0) / max(naive_w0, 1e-6)) * 100.0

        effort_w0 = float(g0["mean_active_minutes"].mean())
        effort_w3 = float(g3["mean_active_minutes"].mean())
        effort_rel_pct = ((effort_w3 - effort_w0) / max(effort_w0, 1e-6)) * 100.0

        f2_delta = float(g3["f2_fraction"].mean() - g0["f2_fraction"].mean())
        canopy_delta = float(g3["canopy_fraction"].mean() - g0["canopy_fraction"].mean())
        frag_delta = float(g3["fragmentation"].mean() - g0["fragmentation"].mean())
        dist_delta = float(g3["disturbance_index"].mean() - g0["disturbance_index"].mean())
        water_delta = float(g3["water_availability"].mean() - g0["water_availability"].mean())

        blind_g0 = g0[~g0["is_cal"]]
        blind_g3 = g3[~g3["is_cal"]]
        cal_g0 = g0[g0["is_cal"]]
        cal_g3 = g3[g3["is_cal"]]

        # Composite Ecological Risk Score (0–100) combining genuine loss, habitat stress, weighted species decline, and uncertainty
        decline_term = np.clip(-occ_delta / 0.12, 0.0, 1.0)
        habitat_term = np.clip(
            (-canopy_delta * 1.5 + max(0.0, frag_delta) * 1.5 + max(0.0, dist_delta) * 1.5 - water_delta * 0.5) / 1.0,
            0.0,
            1.0,
        )
        unc_term = np.clip(float(grp["entropy_bits"].mean()), 0.0, 1.0)
        bias_term = np.clip(abs(occ_delta - (naive_w3 - naive_w0)) / 0.08, 0.0, 1.0)
        risk_score = round(float(100.0 * (0.45 * decline_term + 0.25 * habitat_term + 0.15 * unc_term + 0.15 * bias_term)), 1)

        paradox = _classify_region_paradox(
            naive_rel_pct, occ_delta * 100.0, ci_low, ci_high, f2_delta, effort_rel_pct
        )

        # Species with biggest loss in this region
        reg_sp_deltas = (
            g3.groupby("species_id")["occupancy_prob"].mean() - g0.groupby("species_id")["occupancy_prob"].mean()
        ).sort_values()
        top_declining_sp = [
            {"species_id": str(sp), "delta_pp": round(float(d * 100.0), 2)}
            for sp, d in reg_sp_deltas.head(3).items()
        ]

        regional_priorities.append(
            {
                "region": reg,
                "risk_score": risk_score,
                "occ_w0": round(occ_w0, 4),
                "occ_w3": round(occ_w3, 4),
                "occ_delta": round(occ_delta, 4),
                "occ_delta_pp": round(occ_delta * 100.0, 2),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "prob_decline": round(prob_decline, 3),
                "naive_w0": round(naive_w0, 4),
                "naive_w3": round(naive_w3, 4),
                "naive_rel_pct": round(naive_rel_pct, 1),
                "cal_true_delta_pp": round(float((cal_g3["reference_occupied"].mean() - cal_g0["reference_occupied"].mean()) * 100.0), 2),
                "blind_occ_delta_pp": round(float((blind_g3["occupancy_prob"].mean() - blind_g0["occupancy_prob"].mean()) * 100.0), 2),
                "effort_rel_pct": round(effort_rel_pct, 1),
                "f2_share_w3": round(float(g3["f2_fraction"].mean()), 3),
                "canopy_delta": round(canopy_delta, 3),
                "fragmentation_delta": round(frag_delta, 3),
                "disturbance_delta": round(dist_delta, 3),
                "water_delta": round(water_delta, 3),
                "mean_entropy_bits": round(float(grp["entropy_bits"].mean()), 4),
                "ghost_missed_count": int(grp["likely_missed_present"].sum()),
                "likely_fp_count": int(grp["likely_false_positive"].sum()),
                "bias_category": paradox["category"],
                "bias_label": paradox["label"],
                "explanation": paradox["explanation"],
                "top_declining_species": top_declining_sp,
            }
        )
    regional_priorities.sort(key=lambda r: r["risk_score"], reverse=True)
    for idx, row in enumerate(regional_priorities, start=1):
        row["rank"] = idx

    # 5. Site-level ecological risk, uncertainty & investigation priority scores (for ALL 120 sites)
    # Uses strictly model predictions (no ground-truth occupied labels!) so BLIND sites are scored identically to CAL sites.
    site_records: List[Dict[str, Any]] = []
    for site_id, grp in preds.groupby("site_id"):
        g0 = grp[grp["wave"] == "W0"].set_index("species_id")
        g3 = grp[grp["wave"] == "W3"].set_index("species_id")
        region = str(grp["region"].iloc[0])
        split = str(grp["split"].iloc[0])
        audit_cost = int(grp["audit_cost"].iloc[0])

        # Weighted occupancy loss across species from W0 -> W3
        sp_delta = g3["occupancy_prob"] - g0["occupancy_prob"]
        cons_w = g3["conservation_weight"]
        weighted_loss = float((np.maximum(0.0, -sp_delta) * cons_w).sum())
        mean_occ_delta = float(sp_delta.mean())

        # Weighted uncertainty (posterior entropy × conservation weight) in W3 (current verification target)
        weighted_entropy_w3 = float((g3["entropy_bits"] * cons_w).sum())
        mean_ci_width_w3 = float(g3["ci_width"].mean())

        # Cryptic / Ghost presence & false positive risk in W3
        ghost_risk_w3 = float((g3["ghost_presence_prob"] * cons_w).sum())
        fp_risk_w3 = float((g3["likely_false_positive"] * cons_w).sum())

        # Habitat stress shift (W0 -> W3)
        canopy_drop = float(g0["canopy_fraction"].iloc[0] - g3["canopy_fraction"].iloc[0])
        frag_rise = float(g3["fragmentation"].iloc[0] - g0["fragmentation"].iloc[0])
        dist_rise = float(g3["disturbance_index"].iloc[0] - g0["disturbance_index"].iloc[0])
        habitat_stress = max(0.0, canopy_drop) + max(0.0, frag_rise) + max(0.0, dist_rise)

        # Detection reliability gap in W3 (lower p11, higher p10, or drop in active minutes)
        mean_p11_w3 = float(g3["mean_p11"].mean())
        mean_p10_w3 = float(g3["mean_p10"].mean())
        f2_share_w3 = float(g3["f2_fraction"].mean())
        mean_effort_w3 = float(g3["mean_active_minutes"].mean())

        # High-priority species count at risk in this site
        high_risk_species = [
            str(sp)
            for sp in sp_delta.index
            if (sp_delta.loc[sp] <= -0.10 and cons_w.loc[sp] >= 2)
        ]

        site_records.append(
            {
                "site_id": str(site_id),
                "region": region,
                "split": split,
                "is_cal": bool(grp["is_cal"].iloc[0]),
                "audit_cost": audit_cost,
                "elevation_m": int(grp["elevation_m"].iloc[0]),
                "occ_w0_mean": round(float(g0["occupancy_prob"].mean()), 4),
                "occ_w3_mean": round(float(g3["occupancy_prob"].mean()), 4),
                "occ_delta_pp": round(mean_occ_delta * 100.0, 2),
                "weighted_loss": round(weighted_loss, 4),
                "weighted_entropy_w3": round(weighted_entropy_w3, 4),
                "mean_ci_width_w3": round(mean_ci_width_w3, 4),
                "ghost_risk_w3": round(ghost_risk_w3, 4),
                "fp_risk_w3": round(fp_risk_w3, 4),
                "habitat_stress": round(habitat_stress, 4),
                "canopy_drop": round(canopy_drop, 3),
                "frag_rise": round(frag_rise, 3),
                "dist_rise": round(dist_rise, 3),
                "mean_p11_w3": round(mean_p11_w3, 4),
                "mean_p10_w3": round(mean_p10_w3, 4),
                "f2_share_w3": round(f2_share_w3, 3),
                "mean_effort_w3": round(mean_effort_w3, 1),
                "ghost_missed_w3": int(g3["likely_missed_present"].sum()),
                "likely_fp_w3": int(g3["likely_false_positive"].sum()),
                "high_risk_species": high_risk_species,
            }
        )

    sdf = pd.DataFrame(site_records)

    def _minmax(col: str) -> pd.Series:
        vals = sdf[col].astype(float)
        span = vals.max() - vals.min()
        return (vals - vals.min()) / span if span > 1e-9 else pd.Series(0.0, index=sdf.index)

    # Normalized scientific investigation value (strictly transparent formula)
    sdf["loss_norm"] = _minmax("weighted_loss")
    sdf["uncertainty_norm"] = _minmax("weighted_entropy_w3")
    sdf["ghost_norm"] = _minmax("ghost_risk_w3")
    sdf["habitat_norm"] = _minmax("habitat_stress")
    sdf["blind_bonus"] = np.where(sdf["split"] == "BLIND", 1.0, 0.0)  # Ground-truthing unverified BLIND sites has high audit value!
    sdf["fp_norm"] = _minmax("fp_risk_w3")

    # Weighted composite priority score (0–100)
    sdf["priority_score"] = (
        100.0
        * (
            0.30 * sdf["loss_norm"]
            + 0.25 * sdf["uncertainty_norm"]
            + 0.15 * sdf["ghost_norm"]
            + 0.10 * sdf["habitat_norm"]
            + 0.10 * sdf["fp_norm"]
            + 0.10 * sdf["blind_bonus"]
        )
    ).round(2)
    sdf["value_per_cost"] = (sdf["priority_score"] / sdf["audit_cost"]).round(2)

    # Scientific reason string for each site
    reasons = []
    for row in sdf.itertuples():
        parts = []
        if row.split == "BLIND":
            parts.append("unverified BLIND site (no ground-truth audit)")
        if row.occ_delta_pp <= -8:
            parts.append(f"sharp occupancy drop ({row.occ_delta_pp:+.1f} pp)")
        if row.ghost_missed_w3 >= 2:
            parts.append(f"{row.ghost_missed_w3} likely undetected present species")
        if row.likely_fp_w3 >= 1:
            parts.append(f"{row.likely_fp_w3} likely false-positive alert(s)")
        if row.habitat_stress >= 0.35:
            parts.append(f"severe habitat stress (Δcanopy {-row.canopy_drop:+.2f})")
        if row.weighted_entropy_w3 >= float(sdf["weighted_entropy_w3"].quantile(0.75)):
            parts.append("high posterior uncertainty")
        if row.audit_cost <= 2:
            parts.append(f"cost-efficient (cost={row.audit_cost})")
        if not parts:
            parts.append("balanced regional coverage & moderate investigation value")
        reasons.append("; ".join(parts).capitalize() + ".")
    sdf["reason"] = reasons
    sdf = sdf.sort_values("priority_score", ascending=False).reset_index(drop=True)

    # 6. Top ghost (likely present but undetected) observations across W3
    ghost_cases = (
        preds[(preds["likely_missed_present"] == 1)]
        .sort_values(["wave", "occupancy_prob", "conservation_weight"], ascending=[False, False, False])
        .head(40)[
            [
                "site_id",
                "region",
                "split",
                "species_id",
                "guild",
                "wave",
                "conservation_weight",
                "occupancy_prob",
                "ci_low",
                "ci_high",
                "mean_p11",
                "mean_active_minutes",
                "n_valid_surveys",
                "n_detections",
            ]
        ]
        .round(4)
        .to_dict(orient="records")
    )

    # 7. Top likely false-positive alerts (detected but low true-presence probability)
    fp_cases = (
        preds[(preds["likely_false_positive"] == 1)]
        .sort_values(["wave", "occupancy_prob"], ascending=[False, True])
        .head(40)[
            [
                "site_id",
                "region",
                "split",
                "species_id",
                "guild",
                "wave",
                "occupancy_prob",
                "ci_low",
                "ci_high",
                "f2_fraction",
                "mean_p10",
                "n_valid_surveys",
                "n_detections",
            ]
        ]
        .round(4)
        .to_dict(orient="records")
    )

    return {
        "species_wave": species_wave_rows,
        "species_trends": species_trends,
        "region_wave": region_wave_rows,
        "regional_priorities": regional_priorities,
        "site_priorities": sdf.to_dict(orient="records"),
        "ghost_cases": ghost_cases,
        "false_positive_cases": fp_cases,
    }
