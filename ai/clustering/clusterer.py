"""Unsupervised pattern discovery (DBSCAN / K-Means) for unfamiliar EcoSage observations.

Groups similar audio or visual feature vectors separately (never mixing incompatible
vector dimensions across modalities) to surface recurring unknown patterns.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler


def cluster_unfamiliar_observations(
    items: List[Dict[str, Any]],
    modality_prefix: str = "A",
    method: str = "dbscan",
    eps: float = 1.6,
    min_samples: int = 2,
) -> Dict[str, Any]:
    """Cluster feature vectors from unfamiliar observations of a single modality.

    Each item must contain: {"id": int, "vector": List[float], "novelty_score": float}.
    Returns cluster assignments keyed by observation id plus cluster summary metadata.
    """
    if not items:
        return {"assignments": {}, "clusters": [], "method": method, "note": "No observations to cluster."}

    # Ensure matching vector dimensionality (use the most common dimension)
    dim_counts: Dict[int, int] = {}
    for it in items:
        vec = it.get("vector")
        if isinstance(vec, list) and len(vec) > 0:
            dim_counts[len(vec)] = dim_counts.get(len(vec), 0) + 1

    if not dim_counts:
        return {
            "assignments": {},
            "clusters": [],
            "method": method,
            "note": "No stored feature vectors available for clustering.",
        }

    target_dim = max(dim_counts.items(), key=lambda kv: kv[1])[0]
    eligible = [it for it in items if isinstance(it.get("vector"), list) and len(it["vector"]) == target_dim]

    if len(eligible) < 2:
        # Single observation cannot form a multi-sample cluster; assign singleton tag
        only_id = eligible[0]["id"]
        cid = f"CLU-{modality_prefix}-SINGLE-{only_id}"
        return {
            "assignments": {only_id: cid},
            "clusters": [
                {
                    "cluster_id": cid,
                    "modality_prefix": modality_prefix,
                    "count": 1,
                    "avg_novelty": round(float(eligible[0].get("novelty_score", 0.5)), 3),
                    "observation_ids": [only_id],
                    "pattern_type": "Singleton Observation (Need ≥2 similar records)",
                    "priority": "Medium",
                }
            ],
            "method": "singleton",
            "note": "Only 1 unfamiliar observation with compatible features; more samples needed for DBSCAN/K-Means.",
        }

    mat = np.array([it["vector"] for it in eligible], dtype=np.float64)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(mat)

    used_method = method.lower()
    if used_method == "kmeans" or (used_method == "dbscan" and len(eligible) < 3):
        k = min(max(2, len(eligible) // 3), 5, len(eligible))
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
        used_method = f"K-Means (k={k})"
    else:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)
        used_method = f"DBSCAN (eps={eps}, min_samples={min_samples})"

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for it, lbl in zip(eligible, labels):
        groups.setdefault(int(lbl), []).append(it)

    assignments: Dict[int, str] = {}
    clusters_summary: List[Dict[str, Any]] = []

    for lbl, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if lbl == -1:
            cid = f"CLU-{modality_prefix}-OUTLIER"
            pattern_type = "Unique Isolated Anomalies (DBSCAN Noise Points)"
        else:
            cid = f"CLU-{modality_prefix}{lbl + 1:02d}"
            pattern_type = "Recurring Unfamiliar Pattern" if len(members) >= 2 else "Singleton Pattern"

        avg_nov = round(float(np.mean([m.get("novelty_score", 0.5) for m in members])), 3)
        obs_ids = [m["id"] for m in members]
        for oid in obs_ids:
            assignments[oid] = cid

        if len(members) >= 3 or (lbl != -1 and avg_nov >= 0.72):
            priority = "Critical"
        elif len(members) >= 2 or avg_nov >= 0.60:
            priority = "High"
        else:
            priority = "Medium"

        clusters_summary.append(
            {
                "cluster_id": cid,
                "modality_prefix": modality_prefix,
                "count": len(members),
                "avg_novelty": avg_nov,
                "observation_ids": obs_ids,
                "pattern_type": pattern_type,
                "priority": priority,
            }
        )

    return {
        "assignments": assignments,
        "clusters": clusters_summary,
        "method": used_method,
        "feature_dim": target_dim,
        "sample_count": len(eligible),
    }

