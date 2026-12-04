"""SocialConnect AI — Link Prediction for Social Recommendation Systems."""

from .data import (
    SNAP_FACEBOOK_URL,
    compute_network_stats,
    download_snap_facebook,
    load_edge_list,
    split_graph_and_sample_negatives,
)
from .features import (
    FEATURE_NAMES,
    adamic_adar,
    common_neighbors,
    compute_pair_features,
    jaccard_coefficient,
    preferential_attachment,
)
from .recommender import (
    adaptive_select_algorithm,
    recommend_friends,
    recommendations_to_csv,
)

__all__ = [
    "SNAP_FACEBOOK_URL",
    "FEATURE_NAMES",
    "download_snap_facebook",
    "load_edge_list",
    "compute_network_stats",
    "split_graph_and_sample_negatives",
    "common_neighbors",
    "jaccard_coefficient",
    "adamic_adar",
    "preferential_attachment",
    "compute_pair_features",
    "adaptive_select_algorithm",
    "recommend_friends",
    "recommendations_to_csv",
]
