"""Exact Integer Linear Programming (MILP) optimizer for field-verification site selection.

Uses scipy.optimize.milp (HiGHS exact solver, completely offline, no external solver required).

Formulation:
  Decision variables: x_i ∈ {0, 1} for each site i ∈ {1, ..., N}
  Objective: maximize Σ_i score_i * x_i
  Hard constraints:
    1. Total budget: Σ_i audit_cost_i * x_i ≤ B  (default B = 30 resource units)
    2. Regional coverage: Σ_{i ∈ region r} x_i ≥ K  for every region r (default K = 2)
    3. Optional split filter (all sites, BLIND only, or CAL only)

Never violates constraints: if infeasible, explicitly reports infeasible status & minimum required budget.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from ghost.services.config import MIN_SITES_PER_REGION, OPTIMIZATION_BUDGET


def optimize_field_verification(
    site_priorities: List[Dict[str, Any]],
    budget: int = OPTIMIZATION_BUDGET,
    min_per_region: int = MIN_SITES_PER_REGION,
    split_filter: str = "all",
    weight_loss: float = 0.30,
    weight_uncertainty: float = 0.25,
    weight_ghost: float = 0.15,
    weight_habitat: float = 0.10,
    weight_fp: float = 0.10,
    weight_blind: float = 0.10,
    excluded_site_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Solve exact 0-1 knapsack with regional lower-bound constraints via HiGHS MILP."""
    df = pd.DataFrame(site_priorities).copy()
    if excluded_site_ids:
        excl = {s.strip().upper() for s in excluded_site_ids}
        df = df[~df["site_id"].isin(excl)].copy()

    if split_filter.lower() == "blind":
        df = df[df["split"] == "BLIND"].copy()
    elif split_filter.lower() == "cal":
        df = df[df["split"] == "CAL"].copy()

    df = df.reset_index(drop=True)
    regions = sorted(df["region"].unique().tolist())

    # Validate feasibility before invoking solver
    if len(df) == 0:
        return {
            "feasible": False,
            "status": "no_candidate_sites",
            "message": "No candidate sites match the selected filters.",
            "budget": budget,
            "min_per_region": min_per_region,
            "selected_sites": [],
        }

    # Check regional cardinality and minimum possible cost
    region_counts = df["region"].value_counts().to_dict()
    insufficient_regions = [r for r in regions if region_counts.get(r, 0) < min_per_region]
    if insufficient_regions:
        return {
            "feasible": False,
            "status": "insufficient_sites_in_region",
            "message": f"Cannot select {min_per_region} sites in region(s): {insufficient_regions}.",
            "budget": budget,
            "min_per_region": min_per_region,
            "selected_sites": [],
        }

    min_possible_cost = int(
        sum(df[df["region"] == r]["audit_cost"].nsmallest(min_per_region).sum() for r in regions)
    )
    if budget < min_possible_cost:
        return {
            "feasible": False,
            "status": "infeasible_budget",
            "message": (
                f"Budget of {budget} resource units is infeasible. Selecting at least {min_per_region} "
                f"sites in each of {len(regions)} regions requires at least {min_possible_cost} units."
            ),
            "budget": budget,
            "min_per_region": min_per_region,
            "minimum_required_budget": min_possible_cost,
            "selected_sites": [],
        }

    # Recompute custom weighted objective score (normalized weights)
    w_sum = max(weight_loss + weight_uncertainty + weight_ghost + weight_habitat + weight_fp + weight_blind, 1e-9)
    scores = 100.0 * (
        (weight_loss / w_sum) * df["loss_norm"].to_numpy(dtype=float)
        + (weight_uncertainty / w_sum) * df["uncertainty_norm"].to_numpy(dtype=float)
        + (weight_ghost / w_sum) * df["ghost_norm"].to_numpy(dtype=float)
        + (weight_habitat / w_sum) * df["habitat_norm"].to_numpy(dtype=float)
        + (weight_fp / w_sum) * df["fp_norm"].to_numpy(dtype=float)
        + (weight_blind / w_sum) * df["blind_bonus"].to_numpy(dtype=float)
    )
    # Tiny deterministic tie-breaker favoring lower cost when scores match
    costs = df["audit_cost"].to_numpy(dtype=float)
    objective_c = -(scores - 1e-5 * costs)

    n = len(df)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb=np.zeros(n), ub=np.ones(n))

    constraints = []
    # 1. Total budget constraint: sum(cost_i * x_i) <= budget
    constraints.append(LinearConstraint(costs.reshape(1, -1), lb=-np.inf, ub=float(budget)))

    # 2. Regional minimum constraints: sum_{i in region} x_i >= min_per_region
    for r in regions:
        mask = (df["region"] == r).to_numpy(dtype=float)
        constraints.append(LinearConstraint(mask.reshape(1, -1), lb=float(min_per_region), ub=np.inf))

    res = milp(c=objective_c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success or res.x is None:
        return {
            "feasible": False,
            "status": f"solver_infeasible: {res.message}",
            "message": f"Optimization infeasible under current constraints: {res.message}",
            "budget": budget,
            "min_per_region": min_per_region,
            "minimum_required_budget": min_possible_cost,
            "selected_sites": [],
        }

    x_bin = np.round(res.x).astype(int)
    selected_df = df[x_bin == 1].copy()
    selected_df["objective_score"] = np.round(scores[x_bin == 1], 2)
    selected_df["value_per_cost_opt"] = np.round(selected_df["objective_score"] / selected_df["audit_cost"], 2)
    selected_df = selected_df.sort_values(["region", "objective_score"], ascending=[True, False])

    total_cost = int(selected_df["audit_cost"].sum())
    remaining_budget = int(budget - total_cost)
    assert total_cost <= budget, "Hard budget constraint violated!"

    regional_summary = []
    for r in regions:
        r_sel = selected_df[selected_df["region"] == r]
        assert len(r_sel) >= min_per_region, f"Regional constraint violated for {r}!"
        regional_summary.append(
            {
                "region": r,
                "selected_count": int(len(r_sel)),
                "meets_minimum": bool(len(r_sel) >= min_per_region),
                "cost_used": int(r_sel["audit_cost"].sum()),
                "total_priority_score": round(float(r_sel["objective_score"].sum()), 2),
                "mean_priority_score": round(float(r_sel["objective_score"].mean()), 2),
                "blind_count": int((r_sel["split"] == "BLIND").sum()),
                "cal_count": int((r_sel["split"] == "CAL").sum()),
            }
        )

    selected_sites = []
    for row in selected_df.itertuples():
        selected_sites.append(
            {
                "site_id": row.site_id,
                "region": row.region,
                "split": row.split,
                "audit_cost": int(row.audit_cost),
                "priority_score": float(row.objective_score),
                "value_per_cost": float(row.value_per_cost_opt),
                "occ_w0_mean": float(row.occ_w0_mean),
                "occ_w3_mean": float(row.occ_w3_mean),
                "occ_delta_pp": float(row.occ_delta_pp),
                "weighted_entropy_w3": float(row.weighted_entropy_w3),
                "ghost_missed_w3": int(row.ghost_missed_w3),
                "likely_fp_w3": int(row.likely_fp_w3),
                "habitat_stress": float(row.habitat_stress),
                "high_risk_species": list(row.high_risk_species),
                "reason": row.reason,
            }
        )

    return {
        "feasible": True,
        "status": "optimal",
        "solver": "scipy.optimize.milp (HiGHS exact 0-1 integer linear program)",
        "budget": int(budget),
        "total_budget_used": total_cost,
        "remaining_budget": remaining_budget,
        "budget_utilization_pct": round(total_cost / max(budget, 1) * 100.0, 1),
        "min_per_region": int(min_per_region),
        "minimum_required_budget": min_possible_cost,
        "split_filter": split_filter,
        "total_sites_selected": len(selected_sites),
        "total_priority_score": round(float(selected_df["objective_score"].sum()), 2),
        "blind_sites_selected": int((selected_df["split"] == "BLIND").sum()),
        "cal_sites_selected": int((selected_df["split"] == "CAL").sum()),
        "constraints_verified": {
            "budget_within_limit": bool(total_cost <= budget),
            "min_two_per_region_met": bool(all(r["selected_count"] >= min_per_region for r in regional_summary)),
            "uses_actual_dataset_costs": True,
        },
        "weights": {
            "loss": round(weight_loss / w_sum, 3),
            "uncertainty": round(weight_uncertainty / w_sum, 3),
            "ghost": round(weight_ghost / w_sum, 3),
            "habitat": round(weight_habitat / w_sum, 3),
            "false_positive": round(weight_fp / w_sum, 3),
            "blind_bonus": round(weight_blind / w_sum, 3),
        },
        "regional_summary": regional_summary,
        "selected_sites": selected_sites,
    }
