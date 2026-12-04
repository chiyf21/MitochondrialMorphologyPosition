"""Rebuild the Fig3 atlas from the exact K=6 experiment groups."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from umap import UMAP

data, out = map(Path, sys.argv[1:])
base = data / "gc34_k6_mean_lr_baseline_20261203"
frame = pd.read_csv(base / "cohort.csv")
x = np.load(base / "instance_features.npy", mmap_mode="r")
members = np.load(base / "groups.npz")["rows"]
assert len(frame) == len(x) == len(members) == 16342
assert x.shape[1] == 1536 and frame.record_id.is_unique
assert np.array_equal(members[:, 0], np.arange(len(frame)))
valid = members >= 0
idx = members.clip(min=0)
body = frame.body_id.to_numpy()
comp = frame.compartment.to_numpy()
assert np.all(body[idx][valid] == np.broadcast_to(body[:, None], idx.shape)[valid])
assert np.all(comp[idx][valid] == np.broadcast_to(comp[:, None], idx.shape)[valid])
freq = np.bincount(members[valid], minlength=len(frame))[idx].astype(float)
weights = valid * freq ** -0.5
weights /= weights.sum(axis=1, keepdims=True)
group_embeddings = np.empty_like(x)
for start in range(0, len(x), 128):
    sl = slice(start, start + 128)
    group_embeddings[sl] = (x[idx[sl]] * weights[sl, :, None]).sum(axis=1)
# One point per distinct member set. All center-level copies remain in the lookup table.
canonical = np.sort(members, axis=1)
_, first, inverse = np.unique(canonical, axis=0, return_index=True, return_inverse=True)
np.testing.assert_allclose(group_embeddings, group_embeddings[first][inverse], rtol=1e-6, atol=1e-6)
unique = group_embeddings[first]
meta = frame.iloc[first].reset_index(drop=True)
pca = PCA(50, svd_solver="randomized", random_state=20261125)
spectral_features = normalize(pca.fit_transform(unique))
knn_dist, knn_idx = NearestNeighbors(n_neighbors=31, n_jobs=4).fit(spectral_features).kneighbors(spectral_features)
pairs = [np.flatnonzero(row != i)[:30] for i, row in enumerate(knn_idx)]
knn_idx = np.stack(pairs)
knn_dist = np.take_along_axis(knn_dist, knn_idx, axis=1)
sigma = np.maximum(knn_dist[:, 6], 1e-8)
rows = np.repeat(np.arange(len(unique)), 30)
cols = knn_idx.ravel()
values = np.exp(-knn_dist ** 2 / (sigma[:, None] * sigma[knn_idx]))
affinity = csr_matrix((values.ravel(), (rows, cols)), shape=(len(unique), len(unique)))
affinity = affinity.maximum(affinity.T)
affinity.setdiag(0)
affinity.eliminate_zeros()
degree = np.asarray(affinity.sum(axis=1)).ravel()
normalized_affinity = diags(1 / np.sqrt(degree)) @ affinity @ diags(1 / np.sqrt(degree))
eigenvalues, eigenvectors = eigsh(normalized_affinity, k=24, which="LA", tol=1e-6,
                                  v0=np.random.default_rng(25).normal(size=len(unique)))
order = np.argsort(eigenvalues)[::-1]
labels = KMeans(24, n_init=20, random_state=20261125).fit_predict(
    normalize(eigenvectors[:, order])) + 1
umap_coordinates = UMAP(n_neighbors=30, min_dist=0.1, metric="cosine",
                       random_state=20261120, n_jobs=1).fit_transform(unique)
out.mkdir(parents=True, exist_ok=True)
unique_table = meta[["record_id", "body_id", "cell_type", "compartment"]].copy()
unique_table["members"] = [json.dumps(canonical[i][canonical[i] >= 0].tolist()) for i in first]
unique_table["multiplicity"] = np.bincount(inverse)[inverse]
unique_table["cluster"] = labels
unique_table["umap_1"], unique_table["umap_2"] = umap_coordinates.T
unique_table.to_csv(out / "unique_experiment_groups.csv", index=False)
center_table = frame[["record_id", "body_id", "cell_type", "compartment", "fold"]].copy()
center_table["group_index"] = inverse
center_table["cluster"] = labels[inverse]
center_table["umap_1"], center_table["umap_2"] = umap_coordinates[inverse].T
center_table.to_csv(out / "center_group_lookup.csv", index=False)
pd.crosstab(unique_table.cell_type, unique_table.cluster).to_csv(out / "celltype_by_cluster.csv")
pd.DataFrame({"cluster": np.arange(1, 25),
              "groups": np.bincount(labels, minlength=25)[1:]}).to_csv(out / "cluster_sizes.csv", index=False)
plt.rcParams["pdf.fonttype"] = 42
palette = [*plt.get_cmap("tab20").colors, *plt.get_cmap("tab20b").colors,
           *plt.get_cmap("tab20c").colors]
def plot(column, categories, colors, stem):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.axis("off")
    handles = []
    for category, color in zip(categories, colors):
        q = unique_table[column].to_numpy() == category
        ax.scatter(*umap_coordinates[q].T, color=color, s=5, alpha=.72, lw=0, rasterized=True)
        handles.append(Line2D([], [], marker="o", ls="", color=color, label=str(category), ms=6))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    fig = plt.figure(figsize=(5, 6))
    fig.legend(handles=handles, loc="center", ncol=2 if len(categories) > 10 else 1,
               frameon=False)
    fig.savefig(out / f"{stem}_legend.pdf", bbox_inches="tight")
    plt.close(fig)
cell_types = ["unlabeled", *sorted(set(unique_table.cell_type) - {"unlabeled"})]
plot("cluster", list(range(1, 25)), palette[:24], "group_umap_cluster")
plot("cell_type", cell_types, ["#c8cccf", *palette[:len(cell_types)-1]], "group_umap_celltype")
manifest = {
    "source": "gc34_k6_mean_lr_baseline_20261203/groups.npz and instance_features.npy",
    "centers": len(frame), "unique_member_sets": len(first), "input_dimension": x.shape[1],
    "group_rule": "exact K=6 experiment membership, same neuron, same reviewed compartment, skeleton-connected, pairwise path distance <80 um",
    "embedding": "member_both weighted mean, inverse square-root group-membership frequency normalized within group",
    "duplicate_display": "one UMAP point per distinct member set; center_group_lookup.csv maps every experimental center to its point",
    "spectral": {"k": 24, "knn": 30, "local_scale_neighbor": 7, "pca": 50, "pca_seed": 20261125, "kmeans_n_init": 20, "kmeans_seed": 20261125},
    "umap": {"neighbors": 30, "min_dist": 0.1, "metric": "cosine", "seed": 20261120},
    "limitations": "K=24 is displayed as Fig3 reference; group-level K stability was not swept."
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"centers={len(frame)} unique_groups={len(first)} neurons={frame.body_id.nunique()} labeled_types={sorted(set(frame.cell_type)-{'unlabeled'})}")
