import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

atlas, old = map(Path, sys.argv[1:])
points = pd.read_csv(atlas / "unique_experiment_groups.csv")
lookup = pd.read_csv(atlas / "center_group_lookup.csv")
lookup["group_index"] = lookup.group_index.astype(int)
lookup["group_index"] -= lookup.group_index.min()
lookup = lookup.merge(points[["umap_1","umap_2","cluster"]], left_on="group_index", right_index=True, suffixes=("","_unique"))
for readout in ["top_true_probability", "top_contribution"]:
    selected = pd.read_csv(old / f"{readout}.csv")
    selected = selected.merge(lookup[["record_id","body_id","umap_1_unique","umap_2_unique","cluster_unique"]],
                              on=["record_id","body_id"], validate="one_to_one")
    selected.to_csv(atlas / f"{readout}_experiment_groups.csv", index=False)
    fig, axes = plt.subplots(2,5,figsize=(14,6),layout="constrained")
    for celltype,ax in zip(sorted(selected.cell_type.unique()),axes.flat):
        ax.scatter(points.umap_1,points.umap_2,s=1,color="#d4d8da",alpha=.7,lw=0,rasterized=True)
        q=selected[selected.cell_type==celltype]
        ax.scatter(q.umap_1_unique,q.umap_2_unique,s=32,color="#c64c26",edgecolor="white",linewidth=.45)
        ax.set_title(celltype)
        ax.axis("off")
        ax.set_aspect("equal")
    title="Top group predictions" if readout=="top_true_probability" else "Top neuron classification contributions"
    fig.suptitle(title+" · Exact K=6 experiment groups")
    for ext in ["pdf","png"]: fig.savefig(atlas/f"{readout}_experiment_groups.{ext}",dpi=180)
    plt.close(fig)
