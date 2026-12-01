"""Compare hiding C1 to refitting PCA and UMAP on FISH2 without C1."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from umap import UMAP

from .spherical_k10 import CONDITION, KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "assignments", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    config = json.loads((args.baseline / "config.json").read_text())
    baseline_rows = pd.read_csv(args.baseline / "cluster_assignments.csv", usecols=KEYS,
                                dtype={"body_id": str})
    rows = pd.read_csv(args.assignments, dtype={"body_id": str})
    embedding = np.load(config["embedding"], mmap_mode="r", allow_pickle=False)
    xy_full = np.load(args.baseline / "umap.npy", allow_pickle=False)
    if (not rows[KEYS].equals(baseline_rows) or not rows.record_id.is_unique
            or not np.array_equal(rows.embedding_row, np.arange(len(rows)))
            or embedding.shape != (len(rows), 1536) or xy_full.shape != (len(rows), 2)
            or set(rows[CONDITION]) != set(range(10))):
        raise ValueError("Embedding, UMAP and original K=10 assignments must align")

    keep = rows[CONDITION].ne(0).to_numpy()
    labels = rows.loc[keep, CONDITION].to_numpy()
    old_xy = xy_full[keep]
    seed = config["umap"]["random_state"]
    with threadpool_limits(limits=4):
        pca = PCA(n_components=50, random_state=seed, svd_solver="randomized")
        scores = normalize(pca.fit_transform(normalize(embedding[keep])).astype("float32"))
        new_xy = UMAP(**config["umap"]).fit_transform(scores)
    # Rotate/reflect for a side-by-side view, following the same instance IDs.
    old_center = old_xy.mean(axis=0)
    centered = new_xy - new_xy.mean(axis=0)
    rotation, _ = orthogonal_procrustes(centered, old_xy - old_center)
    aligned_xy = centered @ rotation + old_center

    neighbors = 15
    before = cKDTree(old_xy).query(old_xy, k=neighbors + 1)[1][:, 1:]
    after = cKDTree(aligned_xy).query(aligned_xy, k=neighbors + 1)[1][:, 1:]
    overlap = (before[:, :, None] == after[:, None, :]).any(axis=2).mean(axis=1)

    args.output.mkdir(parents=True, exist_ok=False)
    table = rows.loc[keep].copy()
    table["cluster"] = "C" + (labels + 1).astype(str)
    table[["original_umap_1", "original_umap_2"]] = old_xy
    table[["refit_umap_1", "refit_umap_2"]] = aligned_xy
    table["shared_15_neighbor_fraction"] = overlap
    table.to_csv(args.output / "umap_coordinates.csv", index=False)
    summary = dict(total=len(rows), excluded=int((~keep).sum()), retained=int(keep.sum()),
                   retained_neurons=int(table.body_id.nunique()),
                   cluster_counts=table.cluster.value_counts().sort_index().to_dict(),
                   median_shared_15_neighbor_fraction=float(np.median(overlap)),
                   pca50_explained_variance=float(pca.explained_variance_ratio_.sum()),
                   umap=config["umap"], assignments=str(args.assignments.resolve()),
                   embedding=config["embedding"], baseline=str(args.baseline.resolve()))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), layout="constrained", sharex=True, sharey=True)
    colors = np.asarray(plt.get_cmap("tab10").colors)
    order = np.random.default_rng(seed).permutation(len(labels))
    for ax, xy, title in zip(axes, (old_xy, aligned_xy), ("Original UMAP · C1 hidden", "Refitted PCA50 + UMAP · C1 excluded")):
        ax.scatter(*xy[order].T, c=colors[labels[order]], s=2.7,
                   alpha=.63, linewidths=0, rasterized=True)
        ax.set(title=title, aspect="equal", xticks=[], yticks=[])
        ax.spines[["top", "right"]].set_visible(False)
    handles = [axes[1].scatter([], [], color=colors[k], s=24, label=f"C{k + 1}")
               for k in sorted(set(labels))]
    axes[1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(args.output / f"FISH2_e043_UMAP_without_C1.{suffix}", dpi=260)
    plt.close(fig)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
