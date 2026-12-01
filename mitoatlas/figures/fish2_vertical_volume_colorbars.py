"""Export longer standalone vertical volume colorbars for manuscript placement."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Polygon
import numpy as np

from fish2_downstream.common import dump,sha,table
from .fish2_volume_tree_vertical import PALETTE


def export(out,name,cmap,norm,ticks,labels,*,arrow=False):
    fig=plt.figure(figsize=(1.96,6.88))
    ax=fig.add_axes([.66,.115,.145,.86])
    bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=ax,orientation="vertical",ticks=ticks)
    bar.ax.invert_yaxis()
    bar.set_ticks(ticks,labels=labels)
    bar.ax.yaxis.tick_left()
    bar.ax.tick_params(labelsize=18,width=1.0,length=4,pad=5)
    bar.minorticks_off()
    if arrow:
        bar.outline.set_visible(False)
        # One continuous outline around a wider arrowhead at the high-volume end.
        edge="#22232B"
        ax.add_patch(Polygon([(-.38,0),(1.38,0),(.5,-.092)],facecolor=cmap(1.0),
                             edgecolor="none",transform=ax.transAxes,clip_on=False))
        ax.plot([0,1,1,1.38,.5,-.38,0,0],[1,1,0,0,-.092,0,0,1],
                transform=ax.transAxes,clip_on=False,color=edge,lw=1.15,zorder=5)
    fig.text(.105,.54,"Volume (µm³, log scale)",rotation=90,ha="center",va="center",fontsize=15)
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=300,transparent=True)
    plt.close(fig)


def export_umap(out,cmap,norm):
    fig=plt.figure(figsize=(6.88,1.28))
    ax=fig.add_axes([.10,.59,.80,.23])
    bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=ax,
                     orientation="horizontal",ticks=[.02,.05,.1,.2,.5,1],format="%.2g")
    bar.ax.tick_params(labelsize=18,width=1.0,length=4,pad=4)
    bar.minorticks_off()
    bar.set_label("Volume (µm³, log scale)",fontsize=15,labelpad=4)
    for ext in ("pdf","png"):
        fig.savefig(out/f"FISH2_UMAP_volume_colorbar.{ext}",dpi=300,transparent=True)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    v=table(args.selection).volume_um3
    lo,hi=float(v.min()),float(v.max())
    args.out.mkdir(parents=True,exist_ok=False)
    plt.rcParams["pdf.fonttype"]=42
    umap=LinearSegmentedColormap.from_list("GnBu",plt.get_cmap("GnBu")(np.linspace(1,.23,256)))
    mesh=LinearSegmentedColormap.from_list("volume",PALETTE)
    export_umap(args.out,umap,LogNorm(lo,hi,clip=True))
    export(args.out,"FISH2_paths_mesh_volume_colorbar",mesh,LogNorm(lo,.2,clip=True),
           [.02,.05,.1,.2],["0.02","0.05","0.1","≥0.2"],arrow=True)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        input=str(args.selection),input_hash=sha(args.selection),umap_range_um3=[lo,hi],
        mesh_range_um3=[lo,.2],direction="top small, bottom large",tick_font_pt=18,label_font_pt=15,umap_arrow=False,umap_orientation="horizontal"))


if __name__=="__main__":
    main()
