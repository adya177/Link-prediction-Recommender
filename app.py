"""SocialConnect AI — Gradio Web Application for Explainable Friend Recommendations."""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Tuple

import gradio as gr
import pandas as pd

from link_prediction.data import (
    download_snap_facebook,
    load_edge_list,
    split_graph_and_sample_negatives,
)
from link_prediction.model import build_feature_dataset, train_random_forest
from link_prediction.recommender import recommend_friends, recommendations_to_csv

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "rf_model.pkl"

_STATE: dict[str, Any] = {}


def _ensure_loaded() -> Tuple[dict, object]:
    """Lazily load G_fit and the trained Random Forest classifier."""
    if "g_fit" in _STATE and "model" in _STATE:
        return _STATE["g_fit"], _STATE["model"]

    edge_path = download_snap_facebook()
    nodes, edges, _ = load_edge_list(edge_path)
    splits = split_graph_and_sample_negatives(nodes, edges, seed=42)
    g_fit = splits["g_fit"]

    if MODEL_PATH.exists():
        with MODEL_PATH.open("rb") as handle:
            clf = pickle.load(handle)
    else:
        x_train, y_train = build_feature_dataset(
            g_fit, splits["rf_pos"], splits["rf_neg"]
        )
        clf = train_random_forest(x_train, y_train)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as handle:
            pickle.dump(clf, handle)

    _STATE["g_fit"] = g_fit
    _STATE["model"] = clf
    return g_fit, clf


def generate_recommendations(
    user_id_raw: int | float | str,
    strategy: str,
    top_k: int,
):
    """Gradio callback generating top-K recommendations, summary markdown, and CSV file."""
    try:
        user_id = int(user_id_raw)
    except (TypeError, ValueError):
        empty = pd.DataFrame(
            columns=["Recommended User", "ML Probability", "Traditional Score", "Explanation"]
        )
        return "Invalid input: please enter an integer User ID (0–4038).", empty, None

    g_fit, clf = _ensure_loaded()
    mode = "random_forest" if strategy == "Random Forest Ensemble" else "adaptive_agent"

    try:
        result = recommend_friends(
            g_fit, user_id=user_id, model=clf, mode=mode, top_k=int(top_k)
        )
    except ValueError as exc:
        empty = pd.DataFrame(
            columns=["Recommended User", "ML Probability", "Traditional Score", "Explanation"]
        )
        return f"Error: {exc}", empty, None

    summary = result["summary"]
    rows = result["recommendations"]

    score_label = "ML Probability" if mode == "random_forest" else "Agent Score"
    table_df = pd.DataFrame(
        [
            {
                "Recommended User": row["recommended_user"],
                score_label: row["score"],
                "Traditional Score": row["traditional_jaccard"],
                "Explanation": row["explanation"],
            }
            for row in rows
        ]
    )

    csv_text = recommendations_to_csv(rows)
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix=f"socialconnect_user_{user_id}_",
        delete=False,
        encoding="utf-8",
    )
    tmp.write(csv_text)
    tmp.close()

    summary_md = (
        f"### Network Analysis Summary\n"
        f"- **User ID:** `{summary['user_id']}`\n"
        f"- **Existing Friends (in $G_{{fit}}$):** `{summary['existing_friends']}`\n"
        f"- **Candidates Evaluated:** `{summary['candidates_evaluated']:,}`\n"
        f"- **Recommendations Generated:** `{summary['recommendations_generated']}`\n"
        f"- **Strategy:** {summary['strategy_detail']}"
    )
    return summary_md, table_df, tmp.name


def build_app() -> gr.Blocks:
    """Create the SocialConnect AI Gradio interface."""
    with gr.Blocks(title="SocialConnect AI — Explainable Friend Recommender") as demo:
        gr.Markdown(
            "# SocialConnect AI\n"
            "Explainable top-K friend recommender powered by topological similarity indices "
            "(Common Neighbors, Jaccard, Adamic-Adar, Preferential Attachment) and a Random Forest ensemble "
            "on the Stanford SNAP Facebook network."
        )
        with gr.Row():
            user_input = gr.Number(value=10, precision=0, label="User ID (0–4038)")
            strategy_input = gr.Radio(
                choices=["Random Forest Ensemble", "Adaptive Degree Agent"],
                value="Random Forest Ensemble",
                label="Recommendation Strategy",
            )
            top_k_input = gr.Slider(minimum=1, maximum=25, step=1, value=10, label="Top K")

        run_btn = gr.Button("Generate Friend Recommendations", variant="primary")
        summary_out = gr.Markdown()
        table_out = gr.Dataframe(interactive=False, wrap=True)
        csv_out = gr.File(label="Download Recommendations (CSV)")

        run_btn.click(
            fn=generate_recommendations,
            inputs=[user_input, strategy_input, top_k_input],
            outputs=[summary_out, table_out, csv_out],
        )
    return demo


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    build_app().launch(server_name="0.0.0.0", server_port=port)
