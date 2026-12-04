"""Explainable Top-K friend recommender and adaptive degree-based agent."""

from __future__ import annotations

import csv
import io
from typing import Dict, List, Optional, Tuple

from .features import (
    FEATURE_NAMES,
    compute_pair_features,
    degrees_from_adjacency,
    mutual_friends_list,
)

Adjacency = Dict[int, set]

STRATEGY_LABELS = {
    "common_neighbors": "Common Neighbors",
    "adamic_adar": "Adamic-Adar",
    "jaccard_coefficient": "Jaccard Coefficient",
    "preferential_attachment": "Preferential Attachment",
    "random_forest": "Random Forest Ensemble",
}


def adaptive_select_algorithm(degree: int) -> Tuple[str, str]:
    """Select an algorithm from user degree based on the Adaptive Agent rule.

    - degree >= 20 -> common_neighbors
    - 10 <= degree <= 19 -> adamic_adar
    - 3 <= degree <= 9 -> jaccard_coefficient
    - degree < 3 -> preferential_attachment
    """
    if degree >= 20:
        return "common_neighbors", "degree >= 20 -> Common Neighbors"
    if degree >= 10:
        return "adamic_adar", "10 <= degree <= 19 -> Adamic-Adar"
    if degree >= 3:
        return "jaccard_coefficient", "3 <= degree <= 9 -> Jaccard Coefficient"
    return "preferential_attachment", "degree < 3 -> Preferential Attachment"


def _format_explanation(mutual_ids: List[int], preview_limit: int = 5) -> str:
    """Create a human-readable mutual-friend explanation string."""
    count = len(mutual_ids)
    if count == 0:
        return "0 mutual friends (degree-based structural similarity)"
    noun = "mutual friend" if count == 1 else "mutual friends"
    preview = ", ".join(str(uid) for uid in mutual_ids[:preview_limit])
    suffix = f" (+{count - preview_limit} more)" if count > preview_limit else ""
    return f"{count} {noun}: {preview}{suffix}"


def recommend_friends(
    adj: Adjacency,
    user_id: int,
    model=None,
    mode: str = "random_forest",
    top_k: int = 10,
) -> Dict[str, object]:
    """Generate explainable top-K friend recommendations for a user.

    Parameters
    ----------
    adj : dict[int, set[int]]
        Undirected graph adjacency mapping.
    user_id : int
        Target user ID present in `adj`.
    model : optional fitted classifier with `predict_proba`
        Required when `mode == "random_forest"`.
    mode : {"random_forest", "adaptive_agent"}
        Scoring strategy.
    top_k : int
        Maximum number of recommendations to return.
    """
    if user_id not in adj:
        raise ValueError(f"User ID {user_id} was not found in the network graph.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    existing_friends = adj[user_id]
    user_degree = len(existing_friends)
    candidates = sorted(
        node for node in adj if node != user_id and node not in existing_friends
    )

    if not candidates:
        return {
            "summary": {
                "user_id": user_id,
                "existing_friends": user_degree,
                "candidates_evaluated": 0,
                "recommendations_generated": 0,
                "strategy": mode,
                "strategy_detail": STRATEGY_LABELS.get(mode, mode),
            },
            "recommendations": [],
        }

    pairs = [(user_id, cand) for cand in candidates]
    degrees = degrees_from_adjacency(adj)
    feature_rows = compute_pair_features(adj, pairs, degrees=degrees)

    if mode == "random_forest":
        if model is None:
            raise ValueError("A trained Random Forest model is required for 'random_forest' mode.")
        raw_probs = model.predict_proba(feature_rows)
        scores = [float(row[1]) for row in raw_probs]
        strategy_key = "random_forest"
        strategy_detail = "Random Forest Ensemble (CN, JC, AA, PA)"
    elif mode == "adaptive_agent":
        strategy_key, strategy_detail = adaptive_select_algorithm(user_degree)
        col_idx = FEATURE_NAMES.index(strategy_key)
        scores = [float(row[col_idx]) for row in feature_rows]
    else:
        raise ValueError(f"Unsupported recommendation mode: {mode}")

    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda i: (-scores[i], -feature_rows[i][0], candidates[i]),
    )[:top_k]

    recommendations: List[Dict[str, object]] = []
    for rank, idx in enumerate(ranked_indices, start=1):
        cand_id = candidates[idx]
        cn_val, jc_val, aa_val, pa_val = feature_rows[idx]
        mutual_ids = mutual_friends_list(adj, user_id, cand_id)
        recommendations.append(
            {
                "rank": rank,
                "recommended_user": cand_id,
                "score": round(scores[idx], 4),
                "traditional_jaccard": round(jc_val, 4),
                "common_neighbors": int(cn_val),
                "adamic_adar": round(aa_val, 4),
                "preferential_attachment": int(pa_val),
                "mutual_friend_count": len(mutual_ids),
                "mutual_friends": mutual_ids,
                "explanation": _format_explanation(mutual_ids),
            }
        )

    return {
        "summary": {
            "user_id": user_id,
            "existing_friends": user_degree,
            "candidates_evaluated": len(candidates),
            "recommendations_generated": len(recommendations),
            "strategy": strategy_key,
            "strategy_detail": strategy_detail,
        },
        "recommendations": recommendations,
    }


def recommendations_to_csv(recommendations: List[Dict[str, object]]) -> str:
    """Serialize recommendation rows to CSV text."""
    buffer = io.StringIO()
    fieldnames = [
        "rank",
        "recommended_user",
        "score",
        "traditional_jaccard",
        "common_neighbors",
        "adamic_adar",
        "preferential_attachment",
        "mutual_friend_count",
        "explanation",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in recommendations:
        writer.writerow({key: row[key] for key in fieldnames})
    return buffer.getvalue()
