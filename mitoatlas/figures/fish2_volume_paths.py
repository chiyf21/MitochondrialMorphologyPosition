"""Show measured examples along three illustrative FISH2 UMAP volume paths."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load
from .fish2_selected_mesh_grid import projected

XY = ["umap_1", "umap_2"]
# Approximate positions in the frozen square layout, with local volume targets in µm³.
ROUTES = {
    "A": ("#A44700", ((.15,.83,.018),(.27,.79,.035),(.40,.71,.052),(.53,.64,.075),(.70,.64,.13))),
    "B": ("#92295E", ((.21,.48,.022),(.33,.49,.037),(.46,.48,.049),(.59,.48,.066),(.74,.44,.11))),
    "C": ("#222B31", ((.34,.30,.039),(.46,.28,.070),(.59,.25,.12),(.73,.20,.23),(.91,.13,1.2))),
}


def connect(xy, log_volume, source, target, edge_start, edge_end, edge_length):
    start, end = xy[source], xy[target]
    axis = end - start
    phase = np.clip((xy - start) @ axis / (axis @ axis), 0, 1)
    path_reference = start + phase[:, None] * axis
    distance = np.linalg.norm(xy - path_reference, axis=1)
    expected = (1 - phase) * log_volume[source] + phase * log_volume[target]
    penalty = 1 + 50 * distance + 1.5 * np.abs(log_volume - expected)
    weight = edge_length * (penalty[edge_start] + penalty[edge_end]) / 2
    graph = csr_matrix((weight, (edge_start, edge_end)), shape=(len(xy), len(xy)))
    _, parent = dijkstra(graph, directed=True, indices=source, return_predecessors=True)
    nodes = [target]
    while nodes[-1] != source:
        previous = parent[nodes[-1]]
        if previous < 0:
            raise ValueError("No local UMAP neighbor path between anchor points")
        nodes.append(previous)
    return nodes[::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates_with_volume", "qc_dataset", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    index = args.qc_dataset / "instance_map.csv"
    positions = table(args.coordinates_with_volume)
    meta = table(index)[KEYS + ["mask_path", "em_path", "cell_type"]]
    data = positions.merge(meta, on=KEYS, how="left", validate="one_to_one")
    if data[["mask_path", "em_path"]].isna().any().any():
        raise ValueError("Some UMAP instances lack source paths")
    xy = data[XY].to_numpy()
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    xy = (xy - center) / (np.ptp(xy, axis=0).max() * 1.1) + .5
    volume = data.volume_um3.to_numpy()
    log_volume = np.log(volume)
    norm = LogNorm(*np.quantile(volume,[.01,.99]), clip=True)
    cmap = LinearSegmentedColormap.from_list("volume", plt.get_cmap("GnBu")(np.linspace(.23,1,256)))
    distance, neighbors = cKDTree(xy).query(xy, k=21)
    edge_start = np.repeat(np.arange(len(xy)), 20)
    edge_end = neighbors[:,1:].ravel()
    edge_length = np.maximum(distance[:,1:].ravel(), 1e-9)

    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_axes([0,0,1,1], xlim=(0,1), ylim=(0,1), aspect="equal")
    ax.set_axis_off()
    order = np.random.default_rng(20261120).permutation(len(xy))
    ax.scatter(*xy[order].T,c=volume[order],cmap=cmap,norm=norm,
               s=2,alpha=.44,linewidths=0,rasterized=True)

    mesh_fig, mesh_axes = plt.subplots(3,5,figsize=(10,5.0))
    mesh_fig.subplots_adjust(left=.11,right=.98,top=.91,bottom=.17,wspace=.08,hspace=.34)
    mesh_fig.text(.545,.978,"Increasing volume",ha="center",va="top",fontsize=12)
    anchors, graph_nodes, meshes = [], [], []
    used = set()
    for i, (route, (ink, targets)) in enumerate(ROUTES.items()):
        halo = [effects.withStroke(linewidth=4.5, foreground="white")]
        chosen = []
        for j,(x,y,target) in enumerate(targets):
            r = np.linalg.norm(xy - [x,y],axis=1)
            dv = np.abs(log_volume - np.log(target))
            candidates = np.flatnonzero((r <= .042) & (dv <= .14))
            by_cost = candidates[np.argsort((r[candidates]/.042)**2+(dv[candidates]/.14)**2)]
            for ix in by_cost:
                row = data.iloc[ix]
                if row.body_id in used:
                    continue
                try:
                    asset = load(row, smooth_mesh=True)
                except (OSError, ValueError):
                    continue
                if asset is not None:
                    break
            else:
                raise ValueError(f"No valid representative for {route}{j+1}")
            used.add(row.body_id)
            chosen.append(ix)
            triangles, colors = projected(*asset[:2],color=cmap(norm(volume[ix])))
            meshes.append((mesh_axes[i,j],triangles,colors,volume[ix]))
            anchors.append(dict(route=route,step=j+1,label=f"{route}{j+1}",
                                **row[KEYS+XY+["cell_type","volume_um3"]].to_dict(),
                                component_fraction=asset[-1],distance_to_guide=r[ix],
                                target_volume_um3=target))
        if np.any(np.diff(volume[chosen]) <= 0):
            raise ValueError(f"Anchor volumes must strictly increase on route {route}")
        mesh_axes[i,0].text(-.28,.5,route,transform=mesh_axes[i,0].transAxes,
                             ha="center",va="center",color=ink,fontweight="bold",fontsize=21)
        for j,(start,end) in enumerate(zip(chosen,chosen[1:]),1):
            nodes = connect(xy,log_volume,start,end,edge_start,edge_end,edge_length)
            path = xy[nodes]
            ax.plot(*path.T,color=ink,lw=1.65,zorder=3,path_effects=halo)
            graph_nodes.extend(dict(route=route,segment=j,vertex=k,**data.iloc[ix][KEYS+XY+["volume_um3"]].to_dict())
                               for k,ix in enumerate(nodes,1))
        for j,ix in enumerate(chosen,1):
            ax.scatter(*xy[ix],s=136,c=ink,edgecolors="white",linewidths=1.2,zorder=5)
            ax.text(*xy[ix],str(j),ha="center",va="center",color="white",
                    fontsize=8,fontweight="bold",zorder=6)
        x,y=xy[chosen[0]]
        ax.text(x-.024,y+.022,route,ha="right",color=ink,weight="bold",
                fontsize=13,path_effects=halo,zorder=7)
        end, previous = xy[chosen[-1]], xy[nodes[-2]]
        ax.annotate("",xy=end,xytext=previous,arrowprops=dict(arrowstyle="->",color=ink,lw=1.7),
                    zorder=4)

    bound = max(abs(triangles).max() for _,triangles,_,_ in meshes)*1.07
    for axs,triangles,colors,vol in meshes:
        axs.add_collection(PolyCollection(triangles,facecolors=colors,edgecolors="none",rasterized=True))
        axs.set(xlim=(-bound,bound),ylim=(-bound*.67,bound*.67),aspect="equal")
        axs.set_axis_off()
        axs.text(.5,-.05,f"{vol:.3g}",ha="center",va="top",transform=axs.transAxes,fontsize=10)
    # Draw the ruler in the same data coordinates as the meshes.
    ruler=mesh_axes[-1,-1]
    ruler.plot([bound-1,bound],[-bound*.95]*2,linewidth=2,c="#222B31",
               solid_capstyle="butt",clip_on=False)
    ruler.text(bound-.5,-bound*1.02,"1 µm",ha="center",va="top",fontsize=9)
    mesh_fig.text(.545,.049,"Volume (µm³)",ha="center",fontsize=10)

    args.output.mkdir(parents=True,exist_ok=False)
    for stem,panel in (("FISH2_volume_paths_UMAP",fig),("FISH2_volume_paths_meshes",mesh_fig)):
        for ext in ("pdf","png"):
            panel.savefig(args.output/f"{stem}.{ext}",dpi=300)
        plt.close(panel)
    pd.DataFrame(anchors).to_csv(args.output/"anchors.csv",index=False)
    pd.DataFrame(graph_nodes).to_csv(args.output/"path_vertices.csv",index=False)
    dump(args.output/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),inputs={str(p):sha(p) for p in [args.coordinates_with_volume,index]},
        routes=ROUTES,neighbors=20,anchor_volume_rule="Strictly increasing across 5 real specimens. Intermediate graph vertices are illustrative."))
    print(pd.DataFrame(anchors).pivot(index="route",columns="step",values="volume_um3").to_string())


if __name__ == "__main__":
    main()
