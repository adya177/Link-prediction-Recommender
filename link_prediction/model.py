"""Random Forest ensemble training and link prediction evaluation."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .features import FEATURE_NAMES, compute_pair_features

Edge = Tuple[int, int]
Adjacency = Dict[int, set]


def build_feature_dataset(
    adj: Adjacency,
    pos_pairs: Sequence[Edge],
    neg_pairs: Sequence[Edge],
) -> Tuple[List[List[float]], List[int]]:
    """Build feature matrix X and binary labels y (1 = link, 0 = non-link)."""
    pairs = list(pos_pairs) + list(neg_pairs)
    labels = [1] * len(pos_pairs) + [0] * len(neg_pairs)
    features = compute_pair_features(adj, pairs)
    return features, labels


def train_random_forest(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    n_estimators: int = 200,
    max_depth: int = 20,
    min_samples_split: int = 5,
    min_samples_leaf: int = 2,
    random_state: int = 42,
):
    """Train the Random Forest Classifier configured per Section IV-D."""
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    return clf


def evaluate_random_forest(
    clf,
    x_test: Sequence[Sequence[float]],
    y_test: Sequence[int],
) -> Dict[str, object]:
    """Compute classification, ROC-AUC, confusion matrix, and feature importance metrics."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = clf.predict(x_test)
    y_prob = clf.predict_proba(x_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()
    importances = {
        name: float(val) for name, val in zip(FEATURE_NAMES, clf.feature_importances_)
    }
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm,
        "feature_importances": importances,
    }


def evaluate_individual_indices(
    adj: Adjacency,
    pos_pairs: Sequence[Edge],
    neg_pairs: Sequence[Edge],
) -> Dict[str, float]:
    """Evaluate ROC-AUC of each individual link prediction index directly."""
    from sklearn.metrics import roc_auc_score

    x_mat, y_true = build_feature_dataset(adj, pos_pairs, neg_pairs)
    results: Dict[str, float] = {}
    for col_idx, name in enumerate(FEATURE_NAMES):
        scores = [row[col_idx] for row in x_mat]
        results[name] = float(roc_auc_score(y_true, scores))
    return results
