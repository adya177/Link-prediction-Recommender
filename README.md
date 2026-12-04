# SocialConnect AI — Link Prediction for Social Recommendation Systems

An explainable friend recommendation system built on the **Stanford SNAP Facebook** ego-network (`4,039` users, `88,234` friendships). It extracts four classical topological similarity scores with NetworkX/Python, combines them via a **Random Forest Classifier**, and delivers explainable top-10 friend suggestions with mutual-friend reasons through a **Gradio** web app and an interactive **GitHub Pages** dashboard.

---

## Live Interactive Dashboard

The static web dashboard in [index.html](index.html) is ready for GitHub Pages (`adya177.github.io/Link-prediction-Recommender`) and includes:
- **Interactive Friend Recommender:** Switch between **Random Forest Ensemble** and **Adaptive Degree Agent**, inspect mutual-friend explanations, view the local ego-network graph, and export recommendations to CSV.
- **Empirical Benchmarks:** ROC-AUC comparisons, Random Forest confusion matrix, and feature importance charts.
- **Methodology & Formulas:** Mathematical definitions and graph partitioning breakdown.

---

## Architecture & Pipeline

1. **Load SNAP Facebook Graph** (`4,039` nodes, `88,234` undirected edges, `1` connected component).
2. **Network Analysis:** Density (`0.0108`), average clustering coefficient (`0.6055`), average degree (`43.69`), and top hub users (`107`, `1684`, `1912`).
3. **Edge Splitting & Disjoint Negative Sampling (`seed=42`):**
   - **80/20 Split:** `70,587` training edges in $G_{\text{train}}$ and `17,647` positive test edges, paired with `17,647` uniform random non-adjacent negative test pairs (`35,294` total test pairs).
   - **Feature Graph ($G_{\text{fit}}$):** `70,587` training edges split 80/20 into `56,469` feature-extraction edges and `14,118` positive RF training pairs + `14,118` disjoint negative pairs (`28,236 × 4` training matrix). Test features are extracted on $G_{\text{fit}}$ to prevent leakage and keep feature distributions consistent.
4. **Topological Similarity Features:**
   - **Common Neighbors:** $S_{CN}(u, v) = |\Gamma(u) \cap \Gamma(v)|$
   - **Jaccard Coefficient:** $S_{JC}(u, v) = \frac{|\Gamma(u) \cap \Gamma(v)|}{|\Gamma(u) \cup \Gamma(v)|}$
   - **Adamic-Adar:** $S_{AA}(u, v) = \sum_{w \in \Gamma(u) \cap \Gamma(v),\, k_w > 1} \frac{1}{\log k_w}$
   - **Preferential Attachment:** $S_{PA}(u, v) = k_u \cdot k_v$
5. **Random Forest Ensemble:** `200` trees, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`.
6. **Explainable Recommender & Adaptive Agent:**
   - Ranks non-friend candidates by predicted probability (or Adaptive Agent degree heuristic), includes Jaccard baseline scores, lists mutual friends as human-readable explanations, and exports results to CSV.

### Adaptive Degree Agent Rules

| User Degree ($k_u$) | Selected Algorithm |
| --- | --- |
| $k_u \ge 20$ | Common Neighbors |
| $10 \le k_u \le 19$ | Adamic-Adar |
| $3 \le k_u \le 9$ | Jaccard Coefficient |
| $k_u < 3$ | Preferential Attachment |

---

## Experimental Results (SNAP Facebook, 35,294 Test Pairs)

### Individual Similarity Indices (ROC-AUC on $G_{\text{train}}$)

| Algorithm | ROC-AUC |
| --- | --- |
| **Adamic-Adar** | **0.9912** |
| Common Neighbors | 0.9900 |
| Jaccard Coefficient | 0.9881 |
| Preferential Attachment | 0.8309 |

### Random Forest Ensemble (on $G_{\text{fit}}$)

| Metric | Value |
| --- | --- |
| **Accuracy** | **0.9683** |
| **Precision** | **0.9707** |
| **Recall** | **0.9657** |
| **F1-Score** | **0.9682** |
| **ROC-AUC** | **0.9873** |

- **Confusion Matrix:** `17,132` TN · `515` FP · `605` FN · `17,042` TP
- **Feature Importances:** Adamic-Adar (`0.511`), Common Neighbors (`0.310`), Jaccard (`0.157`), Preferential Attachment (`0.022`)

---

## Technologies Used

- **Language & Core:** Python 3.12
- **Graph & ML Stack:** NetworkX, scikit-learn, Pandas, NumPy, Matplotlib
- **Web App & Notebook:** Gradio (`app.py`), Jupyter / Google Colab (`PE4.ipynb`)
- **Static Dashboard:** HTML5, Tailwind CSS, Chart.js, Canvas 2D (`index.html`)
- **Testing:** Python `unittest` (`tests/test_pipeline.py`)

---

## Project Structure

```text
Link-prediction-Recommender/
├── app.py                     # SocialConnect AI Gradio web application
├── train_and_eval.py          # End-to-end training, evaluation & CSV export CLI
├── PE4.ipynb                  # Reproducible Colab/Jupyter notebook (Steps 1–8)
├── index.html                 # Static interactive dashboard for GitHub Pages
├── .nojekyll                   # Bypass Jekyll processing on GitHub Pages
├── render.yaml                # Render Blueprint for live Gradio deployment
├── requirements.txt           # Python dependencies
├── link_prediction/
│   ├── __init__.py            # Package exports
│   ├── data.py                # SNAP Facebook loader, graph stats & edge splitting
│   ├── features.py            # CN, Jaccard, Adamic-Adar & Preferential Attachment
│   ├── model.py               # Random Forest training & evaluation metrics
│   └── recommender.py         # Top-K explainable recommender, Adaptive Agent & CSV
└── tests/
    └── test_pipeline.py       # Unit tests for features, splits, agent & recommender
```

---

## Getting Started

### 1. Install Dependencies

```bash
git clone https://github.com/adya177/Link-prediction-Recommender.git
cd Link-prediction-Recommender
pip install -r requirements.txt
```

### 2. Run Training & Evaluation Pipeline

Downloads the Stanford SNAP Facebook dataset to `data/`, trains the Random Forest model, prints evaluation metrics, saves artifacts to `artifacts/`, and outputs Top-10 recommendations for User `10`:

```bash
python train_and_eval.py --user-id 10 --top-k 10
```

### 3. Launch the SocialConnect AI Gradio Web App

```bash
python app.py
```

Or deploy permanently on **Render** using [render.yaml](render.yaml) (`pip install -r requirements.txt` → `python app.py`).

### 4. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```
