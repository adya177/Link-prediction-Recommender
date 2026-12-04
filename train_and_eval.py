"""End-to-end training, evaluation, and artifact generation for SocialConnect AI."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from link_prediction.data import (
    compute_network_stats,
    download_snap_facebook,
    load_edge_list,
    split_graph_and_sample_negatives,
)
from link_prediction.model import (
    build_feature_dataset,
    evaluate_individual_indices,
    evaluate_random_forest,
    train_random_forest,
)
from link_prediction.recommender import recommend_friends, recommendations_to_csv


def run_pipeline(
    data_path: Path | None = None,
    artifacts_dir: Path = Path("artifacts"),
    sample_user_id: int = 10,
    top_k: int = 10,
) -> dict:
    """Download/load SNAP Facebook data, train Random Forest, evaluate, and save artifacts."""
    resolved_data = data_path or download_snap_facebook()
    nodes, edges, adj = load_edge_list(resolved_data)
    stats = compute_network_stats(adj)

    print("SNAP Facebook Network Properties:")
    print(f"  Nodes: {stats['nodes']:,} | Edges: {stats['edges']:,} | Components: {stats['components']}")
    print(
        f"  Density: {stats['density']:.4f} | Avg Clustering: {stats['average_clustering']:.4f} "
        f"| Avg Degree: {stats['average_degree']:.2f}"
    )

    splits = split_graph_and_sample_negatives(nodes, edges, seed=42)
    g_train = splits["g_train"]
    g_fit = splits["g_fit"]

    individual_auc = evaluate_individual_indices(
        g_train, splits["test_pos"], splits["test_neg"]
    )
    print("\nIndividual Link Prediction ROC-AUC on G_train:")
    for name, auc in individual_auc.items():
        print(f"  {name:24s}: {auc:.4f}")

    x_train, y_train = build_feature_dataset(g_fit, splits["rf_pos"], splits["rf_neg"])
    x_test, y_test = build_feature_dataset(g_fit, splits["test_pos"], splits["test_neg"])

    clf = train_random_forest(x_train, y_train)
    rf_metrics = evaluate_random_forest(clf, x_test, y_test)
    print("\nRandom Forest Ensemble Evaluation (Test Set):")
    print(
        f"  Accuracy: {rf_metrics['accuracy']:.4f} | Precision: {rf_metrics['precision']:.4f} "
        f"| Recall: {rf_metrics['recall']:.4f} | F1: {rf_metrics['f1_score']:.4f} "
        f"| ROC-AUC: {rf_metrics['roc_auc']:.4f}"
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with (artifacts_dir / "rf_model.pkl").open("wb") as handle:
        pickle.dump(clf, handle)

    summary_payload = {
        "network_stats": stats,
        "split_sizes": {
            "train_edges_g_train": len(splits["train_edges"]),
            "fit_edges_g_fit": len(splits["fit_edges"]),
            "rf_train_pairs": len(y_train),
            "test_pairs": len(y_test),
        },
        "individual_roc_auc": individual_auc,
        "random_forest_metrics": rf_metrics,
    }
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    recs = recommend_friends(
        g_fit, user_id=sample_user_id, model=clf, mode="random_forest", top_k=top_k
    )
    csv_text = recommendations_to_csv(recs["recommendations"])
    (artifacts_dir / f"recommendations_user_{sample_user_id}.csv").write_text(
        csv_text, encoding="utf-8"
    )
    print(f"\nTop-{top_k} Recommendations for User {sample_user_id}:")
    for row in recs["recommendations"]:
        print(
            f"  #{row['rank']:2d} User {row['recommended_user']:4d} | "
            f"RF Prob: {row['score']:.4f} | Jaccard: {row['traditional_jaccard']:.4f} | "
            f"{row['explanation']}"
        )

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the SocialConnect AI link prediction recommender."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to an undirected edge-list file (defaults to SNAP Facebook download).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where trained model and metrics will be saved.",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        default=10,
        help="Sample user ID for generating top-K recommendations.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of friend recommendations to generate.",
    )
    args = parser.parse_args()
    run_pipeline(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        sample_user_id=args.user_id,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
