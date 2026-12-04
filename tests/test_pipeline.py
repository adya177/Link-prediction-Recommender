"""Unit tests for topological features, graph splitting, adaptive agent, and recommender."""

from __future__ import annotations

import math
import unittest

from link_prediction.data import (
    build_adjacency,
    canonical_edge,
    compute_network_stats,
    split_graph_and_sample_negatives,
)
from link_prediction.features import (
    adamic_adar,
    common_neighbors,
    compute_pair_features,
    jaccard_coefficient,
    preferential_attachment,
)
from link_prediction.recommender import (
    adaptive_select_algorithm,
    recommend_friends,
    recommendations_to_csv,
)


class _DummyModel:
    """Deterministic probability stub mimicking sklearn predict_proba."""

    def predict_proba(self, rows):
        probs = []
        for cn, jc, aa, pa in rows:
            score = min(0.99, 0.1 + 0.15 * cn + 0.4 * jc + 0.1 * aa + 0.001 * pa)
            probs.append([1.0 - score, score])
        return probs


class LinkPredictionTests(unittest.TestCase):
    def setUp(self):
        # Two triangles sharing bridge node 2 plus a pendant node 5 attached to 4
        self.nodes = [0, 1, 2, 3, 4, 5]
        self.edges = sorted(
            {
                canonical_edge(0, 1),
                canonical_edge(0, 2),
                canonical_edge(1, 2),
                canonical_edge(2, 3),
                canonical_edge(2, 4),
                canonical_edge(3, 4),
                canonical_edge(4, 5),
            }
        )
        self.adj = build_adjacency(self.nodes, self.edges)

    def test_similarity_indices(self):
        nbrs_0 = self.adj[0]  # {1, 2}
        nbrs_3 = self.adj[3]  # {2, 4}
        degrees = {n: len(nbrs) for n, nbrs in self.adj.items()}

        self.assertEqual(common_neighbors(nbrs_0, nbrs_3), 1)
        self.assertAlmostEqual(jaccard_coefficient(nbrs_0, nbrs_3), 1 / 3)
        self.assertAlmostEqual(adamic_adar(nbrs_0, nbrs_3, degrees), 1.0 / math.log(4))
        self.assertEqual(preferential_attachment(degrees[0], degrees[3]), 4)

    def test_edge_cases_empty_union_and_degree_one_mutual(self):
        self.assertEqual(jaccard_coefficient(set(), set()), 0.0)
        # Mutual node 99 has degree 1 -> skipped in Adamic-Adar to avoid log(1)=0
        self.assertEqual(adamic_adar({99}, {99}, {99: 1}), 0.0)

    def test_network_stats(self):
        stats = compute_network_stats(self.adj)
        self.assertEqual(stats["nodes"], 6)
        self.assertEqual(stats["edges"], 7)
        self.assertEqual(stats["components"], 1)
        self.assertGreater(stats["average_clustering"], 0.0)

    def test_split_graph_disjoint_negatives(self):
        # Build a slightly larger graph (12 nodes, 24 edges) so 80/20 splits leave room for negatives
        nodes = list(range(12))
        edges = sorted(
            {
                canonical_edge(i, (i + 1) % 12) for i in nodes
            }
            | {canonical_edge(i, (i + 2) % 12) for i in nodes}
        )
        splits = split_graph_and_sample_negatives(nodes, edges, seed=42)
        all_edges = set(edges)
        test_neg = set(splits["test_neg"])
        rf_neg = set(splits["rf_neg"])

        self.assertEqual(len(splits["test_pos"]), len(splits["test_neg"]))
        self.assertEqual(len(splits["rf_pos"]), len(splits["rf_neg"]))
        self.assertTrue(all_edges.isdisjoint(test_neg))
        self.assertTrue(all_edges.isdisjoint(rf_neg))
        self.assertTrue(test_neg.isdisjoint(rf_neg))

    def test_adaptive_agent_degree_thresholds(self):
        self.assertEqual(adaptive_select_algorithm(20)[0], "common_neighbors")
        self.assertEqual(adaptive_select_algorithm(10)[0], "adamic_adar")
        self.assertEqual(adaptive_select_algorithm(19)[0], "adamic_adar")
        self.assertEqual(adaptive_select_algorithm(3)[0], "jaccard_coefficient")
        self.assertEqual(adaptive_select_algorithm(9)[0], "jaccard_coefficient")
        self.assertEqual(adaptive_select_algorithm(2)[0], "preferential_attachment")

    def test_recommend_friends_explainable_and_csv(self):
        res = recommend_friends(
            self.adj, user_id=0, model=_DummyModel(), mode="random_forest", top_k=3
        )
        self.assertEqual(res["summary"]["user_id"], 0)
        self.assertEqual(res["summary"]["existing_friends"], 2)
        self.assertEqual(len(res["recommendations"]), 3)
        # Candidate 3 and 4 share mutual friend 2 with user 0; 5 shares none
        top_ids = [row["recommended_user"] for row in res["recommendations"]]
        self.assertIn(3, top_ids[:2])
        self.assertIn(4, top_ids[:2])
        self.assertIn("mutual friend", res["recommendations"][0]["explanation"])

        csv_out = recommendations_to_csv(res["recommendations"])
        self.assertIn("recommended_user", csv_out)
        self.assertIn("explanation", csv_out)

    def test_invalid_user_raises(self):
        with self.assertRaises(ValueError):
            recommend_friends(self.adj, user_id=9999, mode="adaptive_agent")

    def test_compute_pair_features_shape(self):
        feats = compute_pair_features(self.adj, [(0, 3), (0, 5)])
        self.assertEqual(len(feats), 2)
        self.assertEqual(len(feats[0]), 4)


if __name__ == "__main__":
    unittest.main()
