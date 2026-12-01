"""Render user-picked FISH2 specimens in spatial order along the volume tree."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load
from .fish2_selected_mesh_grid import projected
from .fish2_volume_paths import XY

SEGMENTS = {"Trunk": (2,), "Upper fork": (3,), "Lower fork": (8,),
            "A": (4,5), "B": (6,7), "C": (9,10), "D": (11,12)}


def along(point, line):
    delta = np.diff(line,axis=0)
    size = np.linalg.norm(delta,axis=1)
    phase = np.clip(np.einsum("ij,ij->i", point-line[:-1],delta)/np.maximum(size**2,1e-20),0,1)
    distance = np.linalg.norm(point-line[:-1]-phase[:,None]*delta,axis=1)
    i = distance.argmin()
    return size[:i].sum()+phase[i]*size[i], distance[i]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates","tree","dataset","candidates","selection","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    full=table(args.coordinates)
    chosen=table(args.selection)
    candidates=table(args.candidates)
    fields=["key",*KEYS,"edge"]
    selected=chosen[fields].merge(candidates,on=fields,validate="one_to_one")
    if len(selected)!=len(chosen) or not chosen.record_id.is_unique or selected.empty:
        raise ValueError("The exported selections must uniquely match dashboard candidates")
    idx=args.dataset/"instance_map.csv"
    selected=selected.merge(table(idx)[KEYS+["mask_path","em_path"]],on=KEYS,validate="one_to_one")
    if len(selected)!=len(chosen):
        raise ValueError("Missing source masks")
    lines={int(edge):part.sort_values("vertex")[XY].to_numpy()
           for edge,part in table(args.tree).groupby("child")}
    cmap=plt.get_cmap("cividis")
    norm=LogNorm(*full.volume_um3.quantile([.01,.99]),clip=True)
    plt.rcParams["pdf.fonttype"]=42
    fig=plt.figure(figsize=(6,6))
    xy=full[XY].to_numpy()
    center=(xy.max(axis=0)+xy.min(axis=0))/2
    rad=np.ptp(xy,axis=0).max()*.55
    ax=fig.add_axes([0,0,1,1],xlim=(center[0]-rad,center[0]+rad),
                    ylim=(center[1]-rad,center[1]+rad),aspect="equal")
    ax.set_axis_off()
    order=np.random.default_rng(20261120).permutation(len(xy))
    ax.scatter(*xy[order].T,c=full.volume_um3.iloc[order],cmap=cmap,norm=norm,
               s=2,alpha=.56,linewidths=0,rasterized=True)
    for width,color in ((3.7,"white"),(1.45,"#27292e")):
        for line in lines.values():
            ax.plot(*line.T,color=color,lw=width,solid_capstyle="round")
    ax.scatter(*selected[XY].to_numpy().T,s=22,facecolors="none",edgecolors="white",linewidths=1.8,zorder=4)
    ax.scatter(*selected[XY].to_numpy().T,s=22,facecolors="none",edgecolors="#26282c",linewidths=.65,zorder=5)
    legend=plt.figure(figsize=(5.2,1.2))
    bar=legend.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=legend.add_axes([.10,.60,.80,.20]),
            orientation="horizontal",extend="both",ticks=[.02,.05,.1,.2,.5,1],format="%.2g")
    bar.minorticks_off()
    bar.set_label("Volume (µm³)",fontsize=12)
    all_meshes,manifest={},[]
    for name,edges in SEGMENTS.items():
        offset=0
        ordered=[]
        for edge in edges:
            line=lines[edge]
            for row in selected.loc[selected.edge.eq(edge)].itertuples(index=False):
                dist,off=along(np.array([row.umap_1,row.umap_2]),line)
                ordered.append((offset+dist,off,row))
            offset+=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
        all_meshes[name]=[]
        for step,(distance,off,row) in enumerate(sorted(ordered,key=lambda item:item[0]),1):
            asset=load(row,smooth_mesh=True)
            if asset is None:
                raise ValueError(f"Invalid selected mesh {row.key}")
            triangles,colors=projected(*asset[:2],color=cmap(norm(row.volume_um3)))
            all_meshes[name].append((triangles,colors,row.volume_um3))
            manifest.append(dict(segment=name,step=step,key=row.key,record_id=row.record_id,body_id=row.body_id,
                edge=row.edge,volume_um3=row.volume_um3,path_distance=distance,off_path_distance=off))
    if len(manifest)!=len(selected):
        raise ValueError("Some selected points did not map to a rendered segment")

    # Keep a single physical scale across all strips with widths set by the actual meshes.
    mesh_fig,ma=plt.subplots(figsize=(12,7))
    mesh_fig.subplots_adjust(.06,.055,.98,.965)
    extent=0
    max_height=max(abs(t[:,:,1]).max() for group in all_meshes.values() for t,_,_ in group)
    row_spacing=max(1.18,2*max_height+.55)
    for j,(name,meshes) in enumerate(all_meshes.items()):
        y=(len(SEGMENTS)-1-j)*row_spacing
        ma.text(-.25,y,name,ha="right",va="center",fontsize=10)
        x=0
        ma.plot([-.02,-.02],[y-.14,y+.14],color="#b9bdc0",lw=.8)
        for tri,colors,volume in meshes:
            half=max(abs(tri[:,:,0]).max(),.52)
            ma.add_collection(PolyCollection(tri+[x+half,y],facecolors=colors,
                                             edgecolors="none",rasterized=True))
            label_y=y-max_height-.10
            ma.text(x+half,label_y,f"{volume:.3g}",ha="center",va="top",fontsize=8)
            x+=2*half+.18
        extent=max(extent,x)
    ma.set(xlim=(-2.1,extent+.18),ylim=(-row_spacing*.9,row_spacing*(len(SEGMENTS)-.38)),aspect="equal")
    ma.set_axis_off()
    ma.text(0,row_spacing*(len(SEGMENTS)-.65),"Along the UMAP path →     Volume (µm³)",fontsize=11)
    ma.plot([extent-1.18,extent-.18],[-row_spacing*.62]*2,color="#27292e",lw=1.7)
    ma.text(extent-.68,-row_spacing*.70,"1 µm",ha="center",va="top",fontsize=9)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,panel in (("FISH2_reviewed_tree_UMAP",fig),("FISH2_reviewed_tree_meshes",mesh_fig),
                       ("FISH2_volume_colorbar",legend)):
        for ext in ("pdf","png"):
            panel.savefig(args.out/f"{name}.{ext}",dpi=300)
        plt.close(panel)
    pd.DataFrame(manifest).to_csv(args.out/"ordered_selections.csv",index=False)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),inputs={str(p):sha(p) for p in (args.coordinates,args.tree,args.candidates,args.selection,idx)},
        instances=len(selected),segments=SEGMENTS,palette="cividis",volume_scale="log, P1–P99",
        order="Cumulative distance along the assigned polyline, from trunk toward leaf."))


if __name__=="__main__":
    main()
