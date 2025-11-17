Plate-Aware Contrastive Learning for Batch Correction in Microscopy Data
Author: Alexandra Johannesson
Affiliation: DDLS 2025 – Data-Driven Life Science

 ---Overview
This repository contains an end-to-end framework for learning batch-invariant morphological embeddings from multiplex macrophage fluorescence microscopy data.
We adapt contrastive representation learning (InfoNCE) using cross-plate treatment replicates as positive pairs. 

---Features
Patch extraction from multi-channel TIFFs
ResNet18-based contrastive encoder
Plate-aware positive pair selection
UMAP visualization before/after training
Variance decomposition (ANOVA) to quantify plate/treatment/batch effects
Streamlit app for interactive exploration
Fully reproducible pipelines with seeds + environment files

---Repository Structure
data/                   # example dataset (10 patches)
outputs/            
        /artifacts      # outputs from training, e.g. images, embeddings, metrics
        /model          # final weights
        /patches_demo   # patches.csv
docs/                   # project report
app.py
contrastive_learning.py
environment.yml
README.md
requirements.py

---Installation
Option 1 — Conda (recommended)
conda env create -f environment.yml
conda activate plateaware
Option 2 — pip
pip install -r requirements.txt

---Running the Pipeline
python src/contrastive_learning.py \
    --root /path/to/Max_proj \
    --out ./outputs \
    --epochs 20 \
    --batch_size 32 \
    --seed 42

---Streamlit App
streamlit run src/app.py
Access at: http://localhost:8501

---Outputs
Patch distribution plots
UMAP embeddings (before/after)
Silhouette & purity metrics
Variance decomposition plots
Final model weights + embeddings

---Reproducibility
Fixed seeds
Fully logged pipeline (training_log.txt)
Deterministic PyTorch flags
Complete environment specification

---License
MIT License — free for research and educational use.
