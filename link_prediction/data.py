"""Dataset loading, network statistics, and reproducible edge splitting."""

from __future__ import annotations

import gzip
import random
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

SNAP_FACEBOOK_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

Edge = Tuple[int, int]
Adjacency = Dict[int, Set[int]]


def canonical_edge(u: int, v: int) -> Edge:
    """Return an undirected edge ordered as (min(u, v), max(u, v))."""
    return (u, v) if u < v else (v, u)


def download_snap_facebook(dest_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    """Download and decompress the Stanford SNAP Facebook combined ego network."""
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    txt_path = target_dir / "facebook_combined.txt"
    if txt_path.exists() and txt_path.stat().st_size > 0:
        return txt_path

    gz_path = target_dir / "facebook_combined.txt.gz"
    if not gz_path.exists():
        req = urllib.request.Request(
            SNAP_FACEBOOK_URL, headers={"User-Agent": "SocialConnectAI/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp, gz_path.open("wb") as out:
            out.write(resp.read())

    with gzip.open(gz_path, "rb") as src, txt_path.open("wb") as dst:
        dst.write(src.read())

    return txt_path


def load_edge_list(path: Path | str) -> Tuple[List[int], List[Edge], Adjacency]:
    """Load an undirected edge list file into sorted nodes, unique edges, and adjacency."""
    edge_set: Set[Edge] = set()
    adj: Adjacency = defaultdict(set)

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            edge = canonical_edge(u, v)
            edge_set.add(edge)
            adj[u].add(v)
            adj[v].add(u)

    nodes = sorted(adj.keys())
    edges = sorted(edge_set)
    return nodes, edges, dict(adj)


def build_adjacency(nodes: Iterable[int], edges: Iterable[Edge]) -> Adjacency:
    """Build an adjacency mapping retaining every node even if isolated after splitting."""
    adj: Adjacency = {node: set() for node in nodes}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return adj


def count_connected_components(adj: Adjacency) -> int:
    """Count connected components via BFS."""
    visited: Set[int] = set()
    components = 0
    for start in adj:
        if start in visited:
            continue
        components += 1
        queue = deque([start])
        visited.add(start)
        while queue:
            node = queue.popleft()
            for nbr in adj[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
    return components


def average_clustering_coefficient(adj: Adjacency) -> float:
    """Compute the average local clustering coefficient across all nodes."""
    if not adj:
        return 0.0
    total = 0.0
    for node, neighbors in adj.items():
        k = len(neighbors)
        if k < 2:
            continue
        nbr_list = list(neighbors)
        triangles = 0
        for idx, u in enumerate(nbr_list):
            u_nbrs = adj[u]
            for v in nbr_list[idx + 1 :]:
                if v in u_nbrs:
                    triangles += 1
        total += (2.0 * triangles) / (k * (k - 1))
    return total / len(adj)


def compute_network_stats(adj: Adjacency, top_n: int = 5) -> Dict[str, object]:
    """Compute structural properties matching Table II of the paper."""
    n_nodes = len(adj)
    n_edges = sum(len(nbrs) for nbrs in adj.values()) // 2
    max_edges = n_nodes * (n_nodes - 1) / 2 if n_nodes > 1 else 1
    density = n_edges / max_edges if n_nodes > 1 else 0.0
    avg_degree = (2.0 * n_edges) / n_nodes if n_nodes > 0 else 0.0
    denom = max(n_nodes - 1, 1)
    top_centrality = sorted(
        ((node, len(nbrs) / denom, len(nbrs)) for node, nbrs in adj.items()),
        key=lambda item: (-item[1], item[0]),
    )[:top_n]
    return {
        "nodes": n_nodes,
        "edges": n_edges,
        "components": count_connected_components(adj),
        "density": density,
        "average_clustering": average_clustering_coefficient(adj),
        "average_degree": avg_degree,
        "top_degree_centrality": [
            {"node": node, "centrality": cent, "degree": deg}
            for node, cent, deg in top_centrality
        ],
    }


def _sample_negative_pairs(
    nodes: List[int],
    forbidden: Set[Edge],
    count: int,
    rng: random.Random,
) -> List[Edge]:
    """Sample unique non-adjacent node pairs disjoint from forbidden edges."""
    n_nodes = len(nodes)
    max_possible = (n_nodes * (n_nodes - 1)) // 2 - len(forbidden)
    if count > max_possible:
        raise ValueError(
            f"Requested {count} negative pairs, but only {max_possible} are available."
        )

    sampled: Set[Edge] = set()
    while len(sampled) < count:
        u = nodes[rng.randrange(n_nodes)]
        v = nodes[rng.randrange(n_nodes)]
        if u == v:
            continue
        pair = canonical_edge(u, v)
        if pair in forbidden or pair in sampled:
            continue
        sampled.add(pair)
    return sorted(sampled)


def split_graph_and_sample_negatives(
    nodes: List[int],
    edges: List[Edge],
    test_ratio: float = 0.2,
    rf_pos_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """Partition edges into G_train, G_fit, and disjoint positive/negative splits.

    Follows Section IV-B of the paper:
    - 80% training edges -> G_train; 20% positive test edges + equal random negatives.
    - 80% of G_train -> G_fit (feature graph); 20% of G_train -> RF positive examples
      + equal unique negative pairs disjoint from test negatives.
    """
    rng = random.Random(seed)
    shuffled_edges = list(edges)
    rng.shuffle(shuffled_edges)

    n_test = round(len(shuffled_edges) * test_ratio)
    n_train = len(shuffled_edges) - n_test
    train_edges = shuffled_edges[:n_train]
    test_pos = shuffled_edges[n_train:]

    rf_shuffled = list(train_edges)
    rng.shuffle(rf_shuffled)
    n_rf_pos = round(len(rf_shuffled) * rf_pos_ratio)
    n_fit = len(rf_shuffled) - n_rf_pos
    fit_edges = rf_shuffled[:n_fit]
    rf_pos = rf_shuffled[n_fit:]

    all_edges_set: Set[Edge] = set(edges)
    test_neg = _sample_negative_pairs(nodes, all_edges_set, len(test_pos), rng)
    forbidden_for_rf = all_edges_set | set(test_neg)
    rf_neg = _sample_negative_pairs(nodes, forbidden_for_rf, len(rf_pos), rng)

    return {
        "g_train": build_adjacency(nodes, train_edges),
        "g_fit": build_adjacency(nodes, fit_edges),
        "train_edges": train_edges,
        "fit_edges": fit_edges,
        "test_pos": test_pos,
        "test_neg": test_neg,
        "rf_pos": rf_pos,
        "rf_neg": rf_neg,
    }
