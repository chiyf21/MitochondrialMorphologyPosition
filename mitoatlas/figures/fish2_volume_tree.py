"""Draw a branching volume-gradient illustration on the fixed FISH2 UMAP."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load
from .fish2_selected_mesh_grid import projected
from .fish2_volume_paths import XY, connect

# Parent, preferred square-layout coordinates, target volume, and mesh column/row.
NODES = [
    (None, .18,.52,.018, 0,1.5),
    (1,    .31,.55,.028, 1,1.5),
    (2,    .38,.66,.041, 2,2.5),
    (3,    .34,.76,.056, 3,3),
    (4,    .34,.85,.081, 4,3),
    (3,    .53,.65,.078, 3,2),
    (6,    .73,.66,.190, 4,2),
    (2,    .49,.46,.042, 2,.5),
    (8,    .62,.48,.065, 3,1),
    (9,    .77,.45,.130, 4,1),
    (8,    .66,.28,.145, 3,0),
    (11,   .91,.13,1.20, 4,0),
]
INK = ["#30383D"]*2 + ["#AA4900"]*5 + ["#8E2C69"]*5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates_with_volume", "qc_dataset", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    index = args.qc_dataset / "instance_map.csv"
    data = table(args.coordinates_with_volume).merge(
        table(index)[KEYS+["mask_path","em_path","cell_type"]], on=KEYS,
        how="left", validate="one_to_one")
    if data[["mask_path","em_path"]].isna().any().any():
        raise ValueError("Some UMAP points lack source paths")
    xy = data[XY].to_numpy()
    center = (xy.max(axis=0)+xy.min(axis=0))/2
    xy = (xy-center)/(np.ptp(xy,axis=0).max()*1.1)+.5
    volume = data.volume_um3.to_numpy()
    log_volume = np.log(volume)
    cmap = LinearSegmentedColormap.from_list("volume",plt.get_cmap("GnBu")(np.linspace(.23,1,256)))
    norm = LogNorm(*np.quantile(volume,[.01,.99]),clip=True)
    distance,neighbors = cKDTree(xy).query(xy,k=21)
    edge_start = np.repeat(np.arange(len(xy)),20)
    edge_end = neighbors[:,1:].ravel()
    edge_length = np.maximum(distance[:,1:].ravel(),1e-9)

    plt.rcParams["pdf.fonttype"] = 42
    umap_fig = plt.figure(figsize=(6,6))
    ax = umap_fig.add_axes([0,0,1,1],xlim=(0,1),ylim=(0,1),aspect="equal")
    ax.set_axis_off()
    order = np.random.default_rng(20261120).permutation(len(xy))
    ax.scatter(*xy[order].T,c=volume[order],cmap=cmap,norm=norm,s=2,alpha=.44,
               linewidths=0,rasterized=True)

    samples,meshes,chosen,vertices = [],[],{},[]
    used = set()
    for node,(parent,x,y,target,col,row) in enumerate(NODES,1):
        radial = np.linalg.norm(xy-[x,y],axis=1)
        error = np.abs(log_volume-np.log(target))
        eligible = (radial<=.042) & (error<=.14)
        if parent is not None:
            eligible &= volume>volume[chosen[parent]]
        candidates = np.flatnonzero(eligible)
        cost = (radial[candidates]/.042)**2 + (error[candidates]/.14)**2
        for ix in candidates[np.argsort(cost)]:
            record = data.iloc[ix]
            if record.body_id in used:
                continue
            try:
                asset = load(record,smooth_mesh=True)
            except (OSError,ValueError):
                continue
            if asset is not None:
                break
        else:
            raise ValueError(f"Could not find a mesh for node {node}")
        used.add(record.body_id)
        chosen[node] = ix
        meshes.append(projected(*asset[:2],color=cmap(norm(volume[ix]))))
        samples.append(dict(node=node,parent=parent,
            **record[KEYS+XY+["cell_type","volume_um3"]].to_dict(),
            component_fraction=asset[-1],target_volume_um3=target))
        if parent is not None:
            path = connect(xy,log_volume,chosen[parent],ix,edge_start,edge_end,edge_length)
            ink = INK[node-1]
            ax.plot(*xy[path].T,color=ink,lw=1.6,
                    path_effects=[effects.withStroke(linewidth=4,foreground="white")],zorder=3)
            for position,p in enumerate(path):
                vertices.append(dict(parent=parent,child=node,vertex=position,
                                     **data.iloc[p][KEYS+XY+["volume_um3"]].to_dict()))
    for node,ix in chosen.items():
        ax.scatter(*xy[ix],s=180,c=INK[node-1],edgecolors="white",linewidths=1.25,zorder=5)
        ax.text(*xy[ix],str(node),ha="center",va="center",color="white",weight="bold",fontsize=8,zorder=6)

    bound = max(abs(triangles).max() for triangles,_ in meshes)*1.08
    dx,dy = 2.5*bound,1.75*bound
    mesh_fig,mesh_ax = plt.subplots(figsize=(11,5.8))
    mesh_fig.subplots_adjust(left=.025,right=.975,bottom=.08,top=.94)
    mesh_ax.set(xlim=(-dx*.5,dx*4.55),ylim=(-dy*.8,dy*3.65),aspect="equal")
    mesh_ax.set_axis_off()
    for node,((parent,_,_,_,col,row),(triangles,colors)) in enumerate(zip(NODES,meshes),1):
        x,y = col*dx,row*dy
        if parent is not None:
            px,py = NODES[parent-1][-2:]
            mesh_ax.annotate("",xy=(x-.78*bound,y),xytext=(px*dx+.78*bound,py*dy),
                             arrowprops=dict(arrowstyle="->",lw=1.05,color=INK[node-1],alpha=.57),zorder=1)
        mesh_ax.add_collection(PolyCollection(triangles+[x,y],facecolors=colors,
                                               edgecolors="none",rasterized=True,zorder=2))
        mesh_ax.text(x,y+.64*bound,str(node),ha="center",weight="bold",
                     color=INK[node-1],fontsize=11)
        mesh_ax.text(x,y-.58*bound,f"{volume[chosen[node]]:.3g}",ha="center",fontsize=10)
    mesh_ax.text(2*dx,3.52*dy,"Volume (µm³)",ha="center",va="center",fontsize=12)
    mesh_ax.plot([4.46*dx-1,4.46*dx],[-.62*dy]*2,color="#30383D",lw=2)
    mesh_ax.text(4.46*dx-.5,-.68*dy,"1 µm",ha="center",va="top",fontsize=9)

    args.output.mkdir(parents=True,exist_ok=False)
    for name,figure in (("FISH2_volume_tree_UMAP",umap_fig),("FISH2_volume_tree_meshes",mesh_fig)):
        for ext in ("pdf","png"):
            figure.savefig(args.output/f"{name}.{ext}",dpi=300)
        plt.close(figure)
    pd.DataFrame(samples).astype({"parent":"Int64"}).to_csv(args.output/"nodes.csv",index=False)
    pd.DataFrame(vertices).to_csv(args.output/"path_vertices.csv",index=False)
    dump(args.output/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         arguments=vars(args),inputs={str(p):sha(p) for p in (args.coordinates_with_volume,index)},
         nodes=NODES,neighbors=20,selection="Manually guided tree; real anchor volumes increase on each edge."))
    print(pd.DataFrame(samples)[["node","parent","volume_um3"]].to_string(index=False))


if __name__=="__main__":
    main()
