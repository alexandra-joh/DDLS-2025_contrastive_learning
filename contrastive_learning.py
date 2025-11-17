
"""
Contrastive Learning — Full Pipeline

What this script produces (all in outputs/):
- patches_demo/patch_index.csv
- artifacts/
    - run_meta.json
    - dataset_splits.json
    - training_log.txt
    - dist_by_row.png / dist_by_plate.png / dist_by_batch.png
    - dist_by_row_{split}.png / dist_by_plate_{split}.png / dist_by_batch_{split}.png
    - embeddings_pre_test.csv
    - umap_before_test_row.png / ..._plate.png / ..._batch.png
    - metrics_before_test.json
    - embeddings_train.csv / embeddings_val.csv / embeddings_test.csv
    - umap_after_{split}_row.png / ..._plate.png / ..._batch.png
    - metrics_train.json / metrics_val.json / metrics_test.json
    - performance_metrics.csv
    - variance_before_summary.csv / variance_after_summary.csv
    - variance_compare.csv / variance_compare.png
- model/final_weights.pth
"""

# =========================================================
# Imports
# =========================================================
import os, re, json, random, sys, time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import tifffile as tiff

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import torchvision.models as models
import torchvision.transforms.functional as TF

import matplotlib.pyplot as plt
import seaborn as sns
import umap

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split

import statsmodels.api as sm
from statsmodels.formula.api import ols

# =========================================================
# Configuration
# =========================================================
# Root data folder containing Batch_* subfolders
DATA_ROOT = '/data/smb_share/CELL_PROFILING/research/Diana/Pfizer_Analysis/Max_proj'

# Output root
OUT_ROOT  = '/home/alex/PycharmProjects/Batch_correction/DDLS-2025_contrastive_learning/outputs'
PATCH_DIR = os.path.join(OUT_ROOT, 'patches_demo')
ART_DIR   = os.path.join(OUT_ROOT, 'artifacts')
MODEL_DIR = os.path.join(OUT_ROOT, 'model')
for d in [OUT_ROOT, PATCH_DIR, ART_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# Map of plate row -> treatment name
ROW_TREATMENT_MAP = {
    1: 'PBS', 2: 'IFNy', 3: 'IL4_IL13', 4: 'TGFb',
    5: 'IL1b', 6: 'LPS', 7: 'R848', 8: 'IL10'
}

# Patch / sampling parameters
PATCH_SIZE = 128
PATCHES_PER_FOV = 4
N_FOVS_PER_ROW_BATCH_PLATE = 2

# Training device & seeds
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print(f"Using device: {device}")

# =========================================================
# Logging helpers
# =========================================================
class Tee:
    """Mirror prints to a file while keeping stdout."""
    def __init__(self, filepath):
        self.file = open(filepath, 'a', buffering=1)
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def close(self):
        self.file.close()

TRAIN_LOG = os.path.join(ART_DIR, 'training_log.txt')
# Reset log file at start
with open(TRAIN_LOG, 'w') as _f:
    _f.write(f"Training log started {datetime.now().isoformat()}\n")
tee = Tee(TRAIN_LOG)
sys.stdout = tee

# =========================================================
# IO helpers
# =========================================================
def save_figure(fig, fname, dpi=300):
    path = os.path.join(ART_DIR, fname)
    fig.savefig(path, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print(f"[saved] {path}")

def save_json(obj, fname):
    path = os.path.join(ART_DIR, fname)
    with open(path, 'w') as f: json.dump(obj, f, indent=2)
    print(f"[saved] {path}")

def save_csv(df, fname):
    path = os.path.join(ART_DIR, fname)
    df.to_csv(path, index=False)
    print(f"[saved] {path}")

# =========================================================
# Filename parsing & loading (images already max-projected)
# =========================================================
FNAME_RE = re.compile(r'r(\d+)c(\d+)f(\d+)-ch(\d+)', re.ASCII)

def parse_filename(filepath):
    base = os.path.basename(filepath)
    m = FNAME_RE.match(base)
    if not m:
        return None
    row, col, fov, ch = map(int, m.groups())
    if ch == 1:  # exclude ch1
        return None
    plate_dir = os.path.basename(os.path.dirname(filepath))
    batch_dir = os.path.basename(os.path.dirname(os.path.dirname(filepath)))
    treatment = ROW_TREATMENT_MAP.get(row, 'Unknown')
    return dict(row=row, col=col, fov=fov, ch=ch,
                plate=plate_dir, batch=batch_dir,
                treatment=treatment, path=filepath)

def load_mip_group(file_group):
    """Load 3 channels (2–4) already max-projected on disk, stack HxWxC."""
    parsed = [parse_filename(p) for p in file_group]
    if any(p is None for p in parsed):
        raise ValueError("Bad file in group (or ch1 included).")
    file_group_sorted = sorted(file_group, key=lambda x: parse_filename(x)['ch'])
    imgs = [tiff.imread(f) for f in file_group_sorted]
    return np.stack(imgs, axis=-1)  # H x W x 3

# =========================================================
# Grouping & selection
# =========================================================
def discover_fov_groups(tiff_files):
    fov_groups = defaultdict(list)
    for f in tiff_files:
        meta = parse_filename(f)
        if meta is None:
            continue
        key = (meta['batch'], meta['plate'], meta['row'], meta['col'], meta['fov'])
        fov_groups[key].append(f)
    # Keep only full channel sets {2,3,4}
    good = {k: v for k, v in fov_groups.items()
            if set(parse_filename(p)['ch'] for p in v) >= {2,3,4}}
    return good

def select_demo_keys_balanced(fov_groups, n_per=N_FOVS_PER_ROW_BATCH_PLATE):
    by_row_batch_plate = defaultdict(list)
    for key in fov_groups.keys():
        row, batch, plate = key[2], key[0], key[1]
        by_row_batch_plate[(row, batch, plate)].append(key)
    selected = []
    for _, keys in by_row_batch_plate.items():
        keys_sorted = sorted(keys)
        selected.extend(keys_sorted[:n_per])
    random.shuffle(selected)
    return selected

# =========================================================
# Patch extraction (DAPI-guided when possible)
# =========================================================
def extract_patches_from_groups(fov_groups, selected_keys, out_dir, patches_per_fov=PATCHES_PER_FOV):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for key in selected_keys:
        files = fov_groups[key]
        m0 = parse_filename(files[0])
        try:
            img = load_mip_group(files)   # H x W x 3
        except Exception as e:
            print(f"[skip] {key}: {e}")
            continue
        H, W, _ = img.shape
        dapi = img[..., 0]
        # DAPI-guided centers (fallback random)
        try:
            from skimage.filters import threshold_otsu
            thresh = threshold_otsu(dapi)
            ys, xs = np.where(dapi > thresh)
            coords = list(zip(ys, xs))
            random.shuffle(coords)
            centers = coords[:patches_per_fov]
            if len(centers) < patches_per_fov:
                centers += [(random.randint(PATCH_SIZE//2, H - PATCH_SIZE//2),
                             random.randint(PATCH_SIZE//2, W - PATCH_SIZE//2))
                            for _ in range(patches_per_fov - len(centers))]
        except Exception:
            centers = [(random.randint(PATCH_SIZE//2, H - PATCH_SIZE//2),
                        random.randint(PATCH_SIZE//2, W - PATCH_SIZE//2))
                       for _ in range(patches_per_fov)]

        for cy, cx in centers:
            y0, x0 = max(0, cy-PATCH_SIZE//2), max(0, cx-PATCH_SIZE//2)
            y1, x1 = y0+PATCH_SIZE, x0+PATCH_SIZE
            if y1>H: y0,y1=H-PATCH_SIZE,H
            if x1>W: x0,x1=W-PATCH_SIZE,W
            patch = img[y0:y1, x0:x1, :]
            out_name = f'patch_{len(rows):07d}.npy'
            out_path = os.path.join(out_dir, out_name)
            np.save(out_path, patch.astype(np.float32))
            rows.append(dict(batch=m0['batch'], plate=m0['plate'],
                             row=m0['row'], col=m0['col'], fov=m0['fov'],
                             treatment=m0['treatment'], patch_path=out_path))
    df = pd.DataFrame(rows)
    index_csv = os.path.join(out_dir, 'patch_index.csv')
    df.to_csv(index_csv, index=False)
    print(f"Extracted {len(df)} patches -> {index_csv}")
    return index_csv

# =========================================================
# Dataset (per-patch, per-channel min-max normalization)
# =========================================================
class PatchIndexDataset(Dataset):
    def __init__(self, index_csv):
        self.df = pd.read_csv(index_csv)
        self.by_row = defaultdict(list)
        for i, r in self.df.iterrows():
            self.by_row[int(r['row'])].append(i)

    def __len__(self): return len(self.df)

    def load_patch(self, idx):
        arr = np.load(self.df.loc[idx, 'patch_path']).astype(np.float32)  # H x W x C
        for c in range(arr.shape[2]):
            mn, mx = arr[..., c].min(), arr[..., c].max()
            if mx > mn:
                arr[..., c] = (arr[..., c] - mn) / (mx - mn)
        return torch.tensor(arr.transpose(2,0,1)).float()  # C x H x W

    def sample_positive_idx(self, anchor_idx):
        row = int(self.df.loc[anchor_idx, 'row'])
        plate = self.df.loc[anchor_idx, 'plate']
        batch = self.df.loc[anchor_idx, 'batch']
        candidates = [i for i in self.by_row[row]
                      if (self.df.loc[i, 'plate'] != plate or self.df.loc[i, 'batch'] != batch)]
        if not candidates:
            candidates = [i for i in self.by_row[row] if i != anchor_idx]
        return random.choice(candidates) if candidates else None

    def __getitem__(self, idx):
        anc = self.load_patch(idx)
        pos_idx = self.sample_positive_idx(idx)
        pos = self.load_patch(pos_idx) if pos_idx is not None else anc.clone()
        # Single simple augmentation: horizontal flip (applied consistently to both)
        if random.random() < 0.5:
            anc = torch.flip(anc, [2])
            pos = torch.flip(pos, [2])
        return anc, pos, idx

# Subset wrapper
class SplitDataset(Dataset):
    def __init__(self, base_dataset, idxs):
        self.dataset = base_dataset
        self.idxs = list(idxs)
    def __len__(self): return len(self.idxs)
    def __getitem__(self, i): return self.dataset[self.idxs[i]]

# =========================================================
# Exploration plots
# =========================================================
def countplot_and_save(series_name, df, split_tag=None):
    # series_name: 'row' | 'plate' | 'batch'
    title_map = {
        'row': 'Patch distribution by treatment (row)',
        'plate': 'Patch distribution by plate',
        'batch': 'Patch distribution by batch',
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    if series_name == 'plate':
        order = df['plate'].value_counts().index
        sns.countplot(y='plate', data=df, order=order, ax=ax)
    else:
        sns.countplot(x=series_name, data=df, ax=ax)
    ax.set_title(title_map[series_name] + (f" — {split_tag}" if split_tag else ""))
    fname = f"dist_by_{series_name}" + (f"_{split_tag}" if split_tag else "") + ".png"
    save_figure(fig, fname)

def explore_dataset(index_csv, splits=None):
    df = pd.read_csv(index_csv)
    print("\n--- Dataset Summary ---")
    print("Total patches:", len(df))
    print("Distribution by row (treatment):\n", df['row'].value_counts())
    print("Distribution by plate:\n", df['plate'].value_counts())
    print("Distribution by batch:\n", df['batch'].value_counts())
    # Overall plots
    countplot_and_save('row', df)
    countplot_and_save('plate', df)
    countplot_and_save('batch', df)
    # Also per-split plots if provided
    if splits is not None:
        for name, idxs in splits.items():
            sdf = df.loc[idxs]
            countplot_and_save('row', sdf, name)
            countplot_and_save('plate', sdf, name)
            countplot_and_save('batch', sdf, name)

# =========================================================
# Training (contrastive InfoNCE)
# =========================================================
def train_contrastive(dataset, epochs=20, batch_size=32, lr=1e-4):
    encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    encoder.fc = nn.Identity()
    projector = nn.Sequential(nn.Linear(512,512), nn.ReLU(), nn.Linear(512,128))
    encoder.to(device); projector.to(device)

    opt = torch.optim.AdamW(list(encoder.parameters()) + list(projector.parameters()), lr=lr)

    for ep in range(epochs):
        perm = list(range(len(dataset)))
        random.shuffle(perm)
        running_loss = 0.0
        for i in range(0, len(perm), batch_size):
            idxs = perm[i:i+batch_size]
            batch_items = [dataset[j] for j in idxs]
            anchors, positives, _ = zip(*batch_items)
            anchors = torch.stack(anchors).to(device)
            positives = torch.stack(positives).to(device)
            za = F.normalize(projector(encoder(anchors)), dim=1)
            zp = F.normalize(projector(encoder(positives)), dim=1)
            sims = torch.matmul(za, zp.T) / 0.1
            labels = torch.arange(sims.shape[0], device=device)
            loss = F.cross_entropy(sims, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            running_loss += float(loss.item())
        print(f"Epoch {ep+1}/{epochs}, mean_loss={running_loss/max(1,len(perm)):.4f}")
    return encoder, projector

# =========================================================
# Embeddings & metrics
# =========================================================
def _get_meta_from_subset(ds, i):
    if hasattr(ds, 'dataset') and hasattr(ds, 'idxs'):
        base = ds.dataset
        idx = ds.idxs[i]
        return (int(base.df.loc[idx,'row']), base.df.loc[idx,'plate'], base.df.loc[idx,'batch'])
    else:
        return (int(ds.df.loc[i,'row']), ds.df.loc[i,'plate'], ds.df.loc[i,'batch'])

def extract_embeddings_to_df(dataset, encoder, projector):
    encoder.eval(); projector.eval()
    embs, rows, plates, batches = [], [], [], []
    with torch.no_grad():
        for i in range(len(dataset)):
            patch = dataset[i][0].unsqueeze(0).to(device)  # 1 x C x H x W
            z = projector(encoder(patch)).cpu().numpy().squeeze()
            embs.append(z)
            r, p, b = _get_meta_from_subset(dataset, i)
            rows.append(r); plates.append(p); batches.append(b)
    df = pd.DataFrame(np.vstack(embs))
    df['row'], df['plate'], df['batch'] = rows, plates, batches
    return df

def compute_metrics(emb_df):
    X = emb_df.iloc[:, :128].values
    rows  = emb_df['row'].values
    plates = emb_df['plate'].values
    batches = emb_df['batch'].values
    m = {}
    try: m['Silhouette (Treatment)'] = float(silhouette_score(X, rows))
    except: m['Silhouette (Treatment)'] = np.nan
    try:
        plate_ids, _ = pd.factorize(plates)
        m['Silhouette (Plate)'] = float(silhouette_score(X, plate_ids))
    except: m['Silhouette (Plate)'] = np.nan
    try:
        batch_ids, _ = pd.factorize(batches)
        m['Silhouette (Batch)'] = float(silhouette_score(X, batch_ids))
    except: m['Silhouette (Batch)'] = np.nan
    try:
        k = min(10, len(X)-1)
        nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
        _, idxs = nbrs.kneighbors(X)
        purities = [np.mean(rows[idxs[i,1:]] == rows[i]) for i in range(len(X))]
        m['KNN Treatment Purity Mean'] = float(np.mean(purities))
    except: m['KNN Treatment Purity Mean'] = np.nan
    return m

# =========================================================
# Variance decomposition (ANOVA per embedding dimension)
# =========================================================
# =========================================================
# Variance decomposition (ANOVA per embedding dimension) — FIXED VERSION
# =========================================================
def variance_decomposition(emb_df, verbose=False):
    """Run per-dimension ANOVA with robust handling of numeric/string column names."""
    results = []

    # Ensure proper handling of numeric embedding columns
    emb_cols = [c for c in emb_df.columns if str(c).isdigit()]
    emb_cols = emb_cols[:128]  # limit to 128 dimensions

    if verbose:
        print(f"→ Running ANOVA on {len(emb_cols)} embedding dims...")

    for col in emb_cols:
        df_tmp = emb_df[[col, 'row', 'batch', 'plate']].dropna()
        if df_tmp[col].nunique() <= 1:
            continue
        try:
            # Correct quoting: works for both int and string col names
            formula = f"Q({col})" if isinstance(col, (int, np.integer)) else f"Q('{col}')"
            model = ols(f"{formula} ~ C(row) + C(batch) + C(plate)", data=df_tmp).fit()
            anova = sm.stats.anova_lm(model, typ=2)
            ss_total = anova['sum_sq'].sum()
            for factor in ['C(row)', 'C(batch)', 'C(plate)']:
                if factor in anova.index:
                    results.append({
                        'dimension': col,
                        'factor': factor.replace('C(', '').replace(')', ''),
                        'var_explained': float(anova.loc[factor, 'sum_sq'] / ss_total)
                        if ss_total > 0 else np.nan
                    })
        except Exception as e:
            if verbose:
                print(f"  [skip col {col}] {e}")
            continue

    var_df = pd.DataFrame(results)
    if var_df.empty:
        print("⚠️ No valid ANOVA results — check column names or embeddings.")
    else:
        print(f"✅ ANOVA complete for {var_df['dimension'].nunique()} dimensions")

    summary = (
        var_df.groupby('factor', as_index=False)['var_explained']
        .mean()
        .sort_values('var_explained', ascending=False)
        if not var_df.empty else pd.DataFrame(columns=['factor','var_explained'])
    )
    return summary, var_df


def plot_var_compare(vd_compare):
    fig, ax = plt.subplots(figsize=(6,4))
    dfm = vd_compare.melt(id_vars='factor',
                          value_vars=['var_explained_before','var_explained_after'],
                          var_name='stage', value_name='var_explained')
    sns.barplot(data=dfm, x='factor', y='var_explained', hue='stage', ax=ax)
    ax.set_ylabel('Mean variance explained')
    ax.set_title('Variance Decomposition: Before vs After')
    return fig

# =========================================================
# UMAP utilities
# =========================================================
def plot_umap_and_save(emb_df, title, color_by, fname):
    X = emb_df.iloc[:, :128].values
    Xs = StandardScaler().fit_transform(X)
    emb2 = umap.UMAP(n_components=2, random_state=42).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6,5))
    if color_by == 'row':
        c = emb_df['row'].values; cmap = 'tab10'
    elif color_by == 'plate':
        c = pd.factorize(emb_df['plate'])[0]; cmap = 'tab20'
    elif color_by == 'batch':
        c = pd.factorize(emb_df['batch'])[0]; cmap = 'tab20'
    else:
        c = emb_df['row'].values; cmap = 'tab10'
    sc = ax.scatter(emb2[:,0], emb2[:,1], c=c, cmap=cmap, s=10, alpha=0.85)
    ax.set_title(f"{title} — colored by {color_by}")
    ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2')
    cb = plt.colorbar(sc, ax=ax, shrink=0.8)
    save_figure(fig, fname)
    return emb2

# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    # --- Run meta
    run_meta = {
        'timestamp': datetime.now().isoformat(),
        'data_root': DATA_ROOT,
        'out_root': OUT_ROOT,
        'patch_dir': PATCH_DIR,
        'artifacts_dir': ART_DIR,
        'model_dir': MODEL_DIR,
        'patch_size': PATCH_SIZE,
        'patches_per_fov': PATCHES_PER_FOV,
        'n_fovs_per_row_batch_plate': N_FOVS_PER_ROW_BATCH_PLATE,
        'seed': SEED,
        'device': str(device)
    }
    save_json(run_meta, 'run_meta.json')

    # --- 1) Discover TIFFs (restricted to Batch_* and excluding ch1)
    t0 = time.time()
    all_tiff_files = []
    for batch_name in os.listdir(DATA_ROOT):
        batch_path = os.path.join(DATA_ROOT, batch_name)
        if not os.path.isdir(batch_path) or not batch_name.startswith('Batch_'):
            continue
        for root, _, files in os.walk(batch_path):
            for f in files:
                if f.lower().endswith(('.tif', '.tiff')) and '-ch1' not in f:
                    all_tiff_files.append(os.path.join(root, f))
    all_tiff_files.sort()
    print(f"[scan] found {len(all_tiff_files)} TIFFs in {time.time()-t0:.1f}s")

    # --- 2) Group FOVs & select balanced keys
    groups = discover_fov_groups(all_tiff_files)
    print(f"[groups] {len(groups)} complete (ch2-4) FOV groups")
    keys = select_demo_keys_balanced(groups)
    print(f"[select] {len(keys)} FOVs chosen for extraction")

    # --- 3) Extract patches -> patch_index.csv
    index_csv = extract_patches_from_groups(groups, keys, PATCH_DIR)

    # --- 4) Build dataset + splits (stratify by treatment/row)
    base_ds = PatchIndexDataset(index_csv)
    df_index = pd.read_csv(index_csv)
    train_idx, test_idx = train_test_split(df_index.index, test_size=0.20, stratify=df_index['row'], random_state=SEED)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.20, stratify=df_index.loc[train_idx,'row'], random_state=SEED)
    splits = {'train': list(map(int, train_idx)), 'val': list(map(int, val_idx)), 'test': list(map(int, test_idx))}
    save_json(splits, 'dataset_splits.json')

    # Exploration figures (overall + per split)
    explore_dataset(index_csv, splits=splits)

    train_ds = SplitDataset(base_ds, splits['train'])
    val_ds   = SplitDataset(base_ds, splits['val'])
    test_ds  = SplitDataset(base_ds, splits['test'])

    # --- 5) BEFORE: Pre-training embeddings (ImageNet encoder + fresh projector)
    print("\n[emb] computing PRE-TRAINING embeddings (test split)...")
    encoder_pre = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    encoder_pre.fc = nn.Identity()
    proj_pre = nn.Sequential(nn.Linear(512,512), nn.ReLU(), nn.Linear(512,128))
    encoder_pre.to(device); proj_pre.to(device)
    emb_pre_test = extract_embeddings_to_df(test_ds, encoder_pre, proj_pre)
    save_csv(emb_pre_test, 'embeddings_pre_test.csv')

    # UMAPs BEFORE (test) — by row/plate/batch
    plot_umap_and_save(emb_pre_test, "UMAP BEFORE (test)", 'row',   'umap_before_test_row.png')
    plot_umap_and_save(emb_pre_test, "UMAP BEFORE (test)", 'plate', 'umap_before_test_plate.png')
    plot_umap_and_save(emb_pre_test, "UMAP BEFORE (test)", 'batch', 'umap_before_test_batch.png')

    # Metrics BEFORE (test)
    metrics_pre = compute_metrics(emb_pre_test)
    save_json(metrics_pre, 'metrics_before_test.json')

    # Variance decomposition BEFORE
    vd_before_summary, vd_before_details = variance_decomposition(emb_pre_test)
    save_csv(vd_before_summary, 'variance_before_summary.csv')

    # --- 6) Train contrastive model (with single flip augmentation)
    print("\n[train] training contrastive model...")
    encoder, projector = train_contrastive(train_ds, epochs=20, batch_size=32, lr=1e-4)

    # Save final weights
    torch.save({'encoder': encoder.state_dict(),
                'projector': projector.state_dict(),
                'meta': run_meta}, os.path.join(MODEL_DIR, 'final_weights.pth'))
    print(f"[saved] {os.path.join(MODEL_DIR, 'final_weights.pth')}")

    # --- 7) AFTER: Post-training embeddings
    print("\n[emb] computing POST-TRAINING embeddings...")
    emb_train = extract_embeddings_to_df(train_ds, encoder, projector)
    emb_val   = extract_embeddings_to_df(val_ds,   encoder, projector)
    emb_test  = extract_embeddings_to_df(test_ds,  encoder, projector)
    save_csv(emb_train, 'embeddings_train.csv')
    save_csv(emb_val,   'embeddings_val.csv')
    save_csv(emb_test,  'embeddings_test.csv')

    # UMAPs AFTER — by row/plate/batch for each split
    for name, emb in [('train', emb_train), ('val', emb_val), ('test', emb_test)]:
        plot_umap_and_save(emb, f"UMAP AFTER ({name})", 'row',   f"umap_after_{name}_row.png")
        plot_umap_and_save(emb, f"UMAP AFTER ({name})", 'plate', f"umap_after_{name}_plate.png")
        plot_umap_and_save(emb, f"UMAP AFTER ({name})", 'batch', f"umap_after_{name}_batch.png")

    # Metrics AFTER
    m_train = compute_metrics(emb_train)
    m_val   = compute_metrics(emb_val)
    m_test  = compute_metrics(emb_test)
    save_json(m_train, 'metrics_train.json')
    save_json(m_val,   'metrics_val.json')
    save_json(m_test,  'metrics_test.json')

    # Combined performance table
    perf = pd.DataFrame([
        {'split':'pre_test', **metrics_pre},
        {'split':'train', **m_train},
        {'split':'val',   **m_val},
        {'split':'test',  **m_test},
    ])
    save_csv(perf, 'performance_metrics.csv')

    # Variance decomposition AFTER (test)
    vd_after_summary, vd_after_details = variance_decomposition(emb_test)
    save_csv(vd_after_summary, 'variance_after_summary.csv')

    # Compare BEFORE vs AFTER (fixed)
    print("\n[variance] comparing BEFORE vs AFTER (fixed)...")
    vd_compare = pd.merge(
        vd_before_summary,
        vd_after_summary,
        on="factor",
        suffixes=("_before", "_after"),
        how="outer"
    )
    save_csv(vd_compare, 'variance_compare.csv')
    fig = plot_var_compare(vd_compare)
    save_figure(fig, 'variance_compare.png')

    # Log clear summary to console
    if not vd_compare.empty:
        print("\n--- Variance Comparison ---")
        print(vd_compare)
    else:
        print("⚠️ variance_compare.csv is empty — check embedding columns.")

    # --- 8) Done
    print("\nAll artifacts saved under:")
    print(f" - {ART_DIR}")
    print(f" - {MODEL_DIR}")
    print(f" - {PATCH_DIR}")

    # Restore stdout
    sys.stdout = tee.stdout
    tee.close()
