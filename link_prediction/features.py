"""Topological link prediction similarity features."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Adjacency = Dict[int, Set[int]]
Edge = Tuple[int, int]

FEATURE_NAMES = [
    "common_neighbors",
    "jaccard_coefficient",
    "adamic_adar",
    "preferential_attachment",
]


def common_neighbors(neighbors_u: Set[int], neighbors_v: Set[int]) -> int:
    """Count mutual friends: S_CN(u, v) = |Gamma(u) intersect Gamma(v)|."""
    if len(neighbors_u) > len(neighbors_v):
        neighbors_u, neighbors_v = neighbors_v, neighbors_u
    return sum(1 for w in neighbors_u if w in neighbors_v)


def jaccard_coefficient(neighbors_u: Set[int], neighbors_v: Set[int]) -> float:
    """Compute Jaccard similarity; returns 0.0 when union is empty."""
    if not neighbors_u and not neighbors_v:
        return 0.0
    inter = common_neighbors(neighbors_u, neighbors_v)
    union = len(neighbors_u) + len(neighbors_v) - inter
    return inter / union if union > 0 else 0.0


def adamic_adar(
    neighbors_u: Set[int],
    neighbors_v: Set[int],
    degrees: Dict[int, int],
) -> float:
    """Compute Adamic-Adar index, skipping degree <= 1 nodes to avoid log(1) = 0."""
    if len(neighbors_u) > len(neighbors_v):
        neighbors_u, neighbors_v = neighbors_v, neighbors_u
    score = 0.0
    for w in neighbors_u:
        if w in neighbors_v:
            deg_w = degrees.get(w, 0)
            if deg_w > 1:
                score += 1.0 / math.log(deg_w)
    return score


def preferential_attachment(deg_u: int, deg_v: int) -> int:
    """Compute Preferential Attachment: S_PA(u, v) = k_u * k_v."""
    return deg_u * deg_v


def degrees_from_adjacency(adj: Adjacency) -> Dict[int, int]:
    """Return node -> degree mapping for an adjacency dictionary."""
    return {node: len(nbrs) for node, nbrs in adj.items()}


def mutual_friends_list(adj: Adjacency, u: int, v: int) -> List[int]:
    """Return sorted mutual friend IDs between u and v."""
    nbrs_u = adj.get(u, set())
    nbrs_v = adj.get(v, set())
    return sorted(nbrs_u & nbrs_v)


def compute_pair_features(
    adj: Adjacency,
    pairs: Iterable[Edge],
    degrees: Dict[int, int] | None = None,
) -> List[List[float]]:
    """Compute [CN, JC, AA, PA] feature vectors for a sequence of node pairs."""
    deg_map = degrees if degrees is not None else degrees_from_adjacency(adj)
    features: List[List[float]] = []

    for u, v in pairs:
        nbrs_u = adj.get(u, set())
        nbrs_v = adj.get(v, set())
        deg_u = deg_map.get(u, len(nbrs_u))
        deg_v = deg_map.get(v, len(nbrs_v))

        cn = float(common_neighbors(nbrs_u, nbrs_v))
        jc = float(jaccard_coefficient(nbrs_u, nbrs_v))
        aa = float(adamic_adar(nbrs_u, nbrs_v, deg_map))
        pa = float(preferential_attachment(deg_u, deg_v))
        features.append([cn, jc, aa, pa])

    return features
