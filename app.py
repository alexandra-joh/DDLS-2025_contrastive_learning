import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import numpy as np
import os

# =========================================================
# Page setup
# =========================================================
st.set_page_config(page_title="Plate-Aware Contrastive Learning Explorer", layout="wide")
st.title("🧠 Plate-Aware Contrastive Learning Explorer")

st.markdown("""
This app lets you **explore precomputed embeddings and metrics**  
from your contrastive learning pipeline — no training required.

You can:
- Load precomputed embeddings (train/val/test)
- Visualize UMAPs colored by treatment, plate, or batch
- Inspect quantitative metrics
""")

# =========================================================
# File selection
# =========================================================
out_dir = "/home/alex/PycharmProjects/Batch_correction/DDLS-2025_contrastive_learning/outputs/artifacts"

options = ["embeddings_train.csv", "embeddings_val.csv", "embeddings_test.csv"]
available = [f for f in options if os.path.exists(os.path.join(out_dir, f))]

if not available:
    st.error(f"No embedding CSV files found in {out_dir}. Please run the pipeline first.")
    st.stop()

file_choice = st.selectbox("Select embedding file:", available)
emb_path = os.path.join(out_dir, file_choice)

emb_df = pd.read_csv(emb_path)
st.success(f"Loaded {len(emb_df)} embeddings from {file_choice}")

# =========================================================
# Sidebar controls
# =========================================================
st.sidebar.header("UMAP Parameters")
color_by = st.sidebar.selectbox("Color points by:", ["row", "plate", "batch"])
n_neighbors = st.sidebar.slider("UMAP n_neighbors", 5, 50, 15)
min_dist = st.sidebar.slider("UMAP min_dist", 0.0, 1.0, 0.1)
metric = st.sidebar.selectbox("UMAP metric", ["euclidean", "cosine", "manhattan"])

# =========================================================
# UMAP computation
# =========================================================
st.subheader("📉 UMAP Visualization")

X = emb_df.iloc[:, :128].values
Xs = StandardScaler().fit_transform(X)
umap_model = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=42)
emb2 = umap_model.fit_transform(Xs)

fig, ax = plt.subplots(figsize=(7, 6))
if color_by == "row":
    scatter = ax.scatter(emb2[:, 0], emb2[:, 1], c=emb_df["row"], cmap="tab10", s=12)
elif color_by == "batch":
    scatter = ax.scatter(emb2[:, 0], emb2[:, 1], c=pd.factorize(emb_df["batch"])[0], cmap="tab20", s=12)
else:
    scatter = ax.scatter(emb2[:, 0], emb2[:, 1], c=pd.factorize(emb_df["plate"])[0], cmap="tab20", s=12)

ax.set_title(f"UMAP colored by {color_by}")
st.pyplot(fig)

# =========================================================
# Metrics
# =========================================================
st.subheader("📈 Quantitative Metrics")

def compute_metrics(emb_df):
    X = emb_df.iloc[:, :128].values
    rows, plates = emb_df["row"].values, emb_df["plate"].values
    metrics = {}
    try:
        metrics["Silhouette (Treatment)"] = silhouette_score(X, rows)
    except Exception:
        metrics["Silhouette (Treatment)"] = np.nan
    try:
        plate_ids, _ = pd.factorize(plates)
        metrics["Silhouette (Plate)"] = silhouette_score(X, plate_ids)
    except Exception:
        metrics["Silhouette (Plate)"] = np.nan
    try:
        k = min(10, len(X) - 1)
        nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
        _, idxs = nbrs.kneighbors(X)
        purities = [np.mean(rows[idxs[i, 1:]] == rows[i]) for i in range(len(X))]
        metrics["KNN Treatment Purity Mean"] = float(np.mean(purities))
    except Exception:
        metrics["KNN Treatment Purity Mean"] = np.nan
    return metrics

metrics = compute_metrics(emb_df)
st.dataframe(pd.DataFrame(metrics, index=["Value"]).T)

# =========================================================
# About
# =========================================================
st.markdown("""
---
### ℹ️ About
Developed as part of the **Plate-Aware Contrastive Learning** project.  
This tool visualizes learned embeddings and metrics for easy model evaluation.
""")
