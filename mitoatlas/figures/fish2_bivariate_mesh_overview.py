"""Render the reviewed FISH2 overview with volume on X and complexity on Y."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load
from .fish2_selected_mesh_grid import projected

CORNERS=("#4542C2","#FFADD9","#59C8D2","#A9C6E7")
PORTRAIT=(7.6,9.6)


def color(x,y):
    a,b,c,d=np.array([to_rgb(v) for v in CORNERS])
    return (1-y)*((1-x)*a+x*b)+y*((1-x)*c+x*d)


def arrow(ax,start,end,vertical=False):
    points=np.linspace(start,end,96)
    n=len(points)-1
    ax.add_collection(LineCollection(np.stack([points[:-1],points[1:]],axis=1),
        colors=[color(0,t) if vertical else color(t,0) for t in np.linspace(0,1,n)],
        linewidths=3.3))
    x,y=end
    offsets=[(-.095,-.015),(.095,-.015),(0,.20)] if vertical else [(-.015,.095),(-.015,-.095),(.20,0)]
    ax.add_patch(Polygon(np.array(offsets)+[x,y],facecolor=color(0,1) if vertical else color(1,0),
                         edgecolor="none"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("selection","dataset","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    index=args.dataset/"instance_map.csv"
    picks=table(args.selection)
    rows=picks.merge(table(index)[KEYS+["em_path","mask_path"]],on=KEYS,validate="one_to_one")
    if (len(rows)!=len(picks) or len(rows)!=88 or not rows.record_id.is_unique
            or set(zip(rows.display_row,rows.display_col))!={(i,j) for i in range(1,12) for j in range(1,9)}):
        raise ValueError("The selected 11 volume × 8 complexity cells must be unique and complete")
    mesh={}
    half_x,half_y=np.zeros(11),np.zeros(8)
    for row in rows.itertuples(index=False):
        v,c=row.display_row-1,row.display_col-1
        asset=load(row,smooth_mesh=True)
        if asset is None:
            raise ValueError(f"Could not render {row.record_id}")
        xy,ink=projected(*asset[:2],color=color(v/10,c/7))
        xy=xy[...,::-1].copy()
        xy[...,0]*=-1
        w,h=np.abs(xy).max(axis=(0,1))
        half_x[v]=max(half_x[v],w)
        half_y[c]=max(half_y[c],h)
        mesh[(v,c)]=(xy,ink)
    gap=max(half_y.max()*.15,.055)
    steps_x=2*half_x+gap
    # Keep the portrait layout compact at one scale after the in-plane rotation.
    target_height=(steps_x.sum()+1.15)*PORTRAIT[1]/PORTRAIT[0]-1.30
    between=max(gap,(target_height-2*half_y.sum())/(len(half_y)-1))
    steps_y=2*half_y+between
    xs=np.cumsum(steps_x)-steps_x/2
    ys=np.cumsum(steps_y)-steps_y/2-between/2
    w,h=steps_x.sum(),steps_y.sum()-between
    plt.rcParams["pdf.fonttype"]=42
    canvas=(min(PORTRAIT[0],PORTRAIT[1]*(w+1.15)/(h+1.30)),PORTRAIT[1])
    fig=plt.figure(figsize=canvas)
    ax=fig.add_axes([.012,.02,.976,.964],xlim=(-.95,w+.20),ylim=(-1.12,h+.18),aspect="equal")
    ax.set_axis_off()
    for (v,c),(xy,ink) in mesh.items():
        ax.add_collection(PolyCollection(xy+[xs[v],ys[c]],facecolors=ink,
                                         edgecolors="none",rasterized=True))
    origin=(-.20,-.24)
    arrow(ax,origin,(w*.64,-.24))
    arrow(ax,origin,(-.20,h*.88),vertical=True)
    ax.text(w*.30,-.69,"Volume",ha="center",va="center",fontsize=14)
    ax.text(-.57,h*.46,"Outer-shape complexity",ha="center",va="center",rotation=90,fontsize=14)
    ax.plot([w-1.04,w-.04],[-.28]*2,color="#242A30",linewidth=2.3,solid_capstyle="butt")
    ax.text(w-.54,-.42,"1 µm",ha="center",va="top",fontsize=10)

    legend,lax=plt.subplots(figsize=(3.12,2.76))
    legend.subplots_adjust(left=.25,bottom=.27,right=.93,top=.91)
    values=np.linspace(0,1,101)
    lax.imshow(np.array([[color(x,y) for x in values] for y in values]),origin="lower",
               extent=[0,1,0,1],interpolation="bilinear")
    lax.set_xticks([0,1],["Low","High"])
    lax.set_yticks([0,1],["Low","High"])
    lax.set(xlabel="Volume",ylabel="Outer-shape complexity")
    lax.tick_params(length=0,labelsize=9,pad=5)
    for spine in lax.spines.values():
        spine.set_visible(False)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,panel in (("FISH2_morphology_volume_complexity",fig),("FISH2_morphology_bivariate_legend",legend)):
        for ext in ("pdf","png"):
            panel.savefig(args.out/f"{name}.{ext}",dpi=300,transparent=True)
        plt.close(panel)
    picked=rows.drop(columns=["em_path","mask_path"]).assign(
        overview_volume_column=rows.display_row,overview_complexity_level=rows.display_col)
    picked.to_csv(args.out/"shown_instances.csv",index=False)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         arguments=vars(args),input_hashes={str(p):sha(p) for p in (args.selection,index)},
         palette_corners=CORNERS,figure_size_inches=canvas,mesh_rotation_degrees=90,scale_um=1,instances=len(picked),
         color_rule="Bilinear interpolation in relative volume and complexity display levels."))


if __name__=="__main__":
    main()
