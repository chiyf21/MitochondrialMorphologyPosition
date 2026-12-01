"""Render selected FISH2 mitochondria at a shared orthographic physical scale."""
import argparse
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
import numpy as np
import pandas as pd

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, SCALE, load
from .fish2_mito_large_volume_review import geometry

CELLS=["grid_row","grid_col"]


def projected(verts, faces, color="#76aeb4"):
    azimuth,elevation=np.deg2rad([-72,22])
    right=np.array([-np.sin(azimuth),np.cos(azimuth),0])
    up=np.array([-np.cos(azimuth)*np.sin(elevation),-np.sin(azimuth)*np.sin(elevation),np.cos(elevation)])
    eye=np.cross(right,up)
    points=verts@np.column_stack([right,up,eye])
    triangles=points[faces]
    centers=triangles.mean(axis=1)
    order=np.argsort(centers[:,2])
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths=np.linalg.norm(normal,axis=1)
    glow=np.abs(normal@np.array([-.35,.42,.83]))/np.maximum(lengths,1e-12)
    colors=np.asarray(to_rgb(color))*(.65+.35*glow[:,None])
    center=(points[:,:2].max(axis=0)+points[:,:2].min(axis=0))/2
    return triangles[order,:,:2]-center,colors[order]


def compact_grid(canvases, show_direction=False):
    half_width=np.zeros(8)
    half_height=np.zeros(max(row for row,_ in canvases))
    for (row,col),(triangles,_) in canvases.items():
        w,h=np.abs(triangles).max(axis=(0,1))
        half_width[col-1]=max(half_width[col-1],w)
        half_height[row-1]=max(half_height[row-1],h)
    gap=max(half_height.max()*.18,.055)
    cell_widths=2*half_width+gap
    cell_heights=2*half_height+gap
    xs=np.cumsum(cell_widths)-.5*cell_widths
    height=cell_heights.sum()
    ys=height-(np.cumsum(cell_heights)-.5*cell_heights)
    width=cell_widths.sum()
    bar=.5 if width<12 else 1
    bottom=max(.55,gap*3)
    fig=plt.figure(figsize=(10.8,10.8*(height+bottom)/(width+.65)))
    ax=fig.add_axes([.057,.055,.927,.93])
    for (row,col),(triangles,colors) in canvases.items():
        offset=np.array([xs[col-1],ys[row-1]])
        ax.add_collection(PolyCollection(triangles+offset,facecolors=colors,
                                          edgecolors="none",rasterized=True))
    ax.set(xlim=(-gap,width+gap),ylim=(-bottom,height+gap),aspect="equal")
    ax.set_axis_off()
    ax.text(-gap*.4,height/2,"Volume",rotation=90,ha="right",va="center",fontsize=12)
    ax.text(width*.5,-bottom*.70,"Outer-shape complexity",ha="center",va="center",fontsize=12)
    if show_direction:
        ax.annotate("",xy=(-gap*.35,height*.20),xytext=(-gap*.35,height*.80),
                    arrowprops=dict(arrowstyle="-|>",lw=.85,color="#4a5355"))
        ax.annotate("",xy=(width*.91,-bottom*.30),xytext=(width*.15,-bottom*.30),
                    arrowprops=dict(arrowstyle="-|>",lw=.85,color="#4a5355"))
    x=width-bar
    ax.plot([x,x+bar],[-.28*bottom]*2,color="#1f2b31",lw=2,solid_capstyle="butt")
    ax.text(x+bar/2,-.40*bottom,f"{bar:g} µm",ha="center",va="top",fontsize=9)
    return fig,bar


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--selection",type=Path,action="append",required=True,
                   help="Exported selection CSV. Later lists take precedence for overlapping grid cells.")
    p.add_argument("--compact",action="store_true",help="Dense layout with shared scale and no per-instance annotations")
    p.add_argument("--volume-style",action="store_true",
                   help="Compact overview with volume colors and larger volumes below")
    p.add_argument("--display-order",action="store_true",help="Use CSV row numbers as top-to-bottom positions")
    args=p.parse_args()
    if args.volume_style and not args.compact:
        p.error("--volume-style requires --compact")
    if args.display_order and not args.volume_style:
        p.error("--display-order requires --volume-style")
    index=args.dataset/"instance_map.csv"
    files=[]
    for selection in args.selection:
        frame=table(selection)
        max_row = 11 if args.display_order else 8
        if (frame.empty or frame.duplicated(CELLS).any() or not frame.grid_row.isin(range(1,max_row+1)).all()
                or not frame.grid_col.isin(range(1,9)).all()):
            raise ValueError(f"Expected at most one selected record per valid grid cell in {selection}")
        files.append(frame.assign(selection_file=selection.name))
    all_picks=pd.concat(files,ignore_index=True)
    replaced=all_picks.loc[all_picks.duplicated(CELLS,keep="last")]
    picks=all_picks.drop_duplicates(CELLS,keep="last").sort_values(CELLS)
    paths=table(index)[KEYS+["mask_path","em_path","voxel_count","voxel_size_xyz_nm","array_axis_order"]]
    picks=picks.merge(paths,on=KEYS,how="left",validate="many_to_one")
    if (picks.mask_path.isna().any() or not picks.voxel_size_xyz_nm.eq("8,8,30").all()
            or not picks.array_axis_order.eq("ZYX").all() or not picks.record_id.is_unique):
        raise ValueError("Selections do not uniquely match FISH2 QC instances and their physical geometry")
    args.out.mkdir(parents=True,exist_ok=False)
    picks["raw_mask_volume_um3"]=picks.voxel_count*np.prod(SCALE)/1e9
    if args.volume_style:
        cmap=LinearSegmentedColormap.from_list("volume",["#4542C2","#FFADD9"])
        norm=LogNorm(vmin=picks.raw_mask_volume_um3.min(),vmax=picks.raw_mask_volume_um3.max())
    display_rows = picks.grid_row if args.display_order else 9-picks.grid_row
    canvases={}
    for row,display_row in zip(picks.itertuples(),display_rows):
        asset=geometry(row) if str(row.key).startswith("L") else load(row,smooth_mesh=True)
        if asset is None:
            raise ValueError(f"No valid surface for {row.record_id}")
        if args.volume_style:
            canvases[(display_row,row.grid_col)]=projected(
                *asset[:2],color=cmap(norm(row.raw_mask_volume_um3)))
        else:
            canvases[(row.grid_row,row.grid_col)]=projected(*asset[:2])
    bound=max(abs(mesh).max() for mesh,_ in canvases.values())*1.08
    limits=(-bound,bound)
    plt.rcParams["pdf.fonttype"]=42
    if args.compact:
        fig,bar=compact_grid(canvases,show_direction=args.volume_style)
    else:
        fig, axes=plt.subplots(8,8,figsize=(12,12),layout="constrained")
        fig.get_layout_engine().set(w_pad=.012,h_pad=.016,wspace=.03,hspace=.035)
        fig.suptitle("Selected FISH2 mitochondria · shared physical scale",fontsize=17,fontweight="bold")
        for row in picks.itertuples():
            ax=axes[row.grid_row-1,row.grid_col-1]
            faces,colors=canvases[(row.grid_row,row.grid_col)]
            ax.add_collection(PolyCollection(faces,facecolors=colors,edgecolors="none",rasterized=True))
            volume=row.voxel_count*np.prod(SCALE)/1e9
            ax.text(.50,.015,f"{volume:.3g} µm³",ha="center",va="bottom",transform=ax.transAxes,fontsize=8,color="#354b54")
            ax.text(.025,.98,f"{row.grid_row}.{row.grid_col}",va="top",transform=ax.transAxes,fontsize=7,color="#61717c")
        for ax in axes.flat:
            ax.set(xlim=limits,ylim=(limits[0]-bound*.29,limits[1]+bound*.20),aspect="equal")
            ax.set_axis_off()
        bar=1 if bound<4 else 2 if bound<9 else 5
        ax=axes[-1,0]
        ax.plot([-bound*.94,-bound*.94+bar],[-bound*.99]*2,color="#1f2b31",lw=1.7)
        ax.text(-bound*.94,-bound*.94,f"{bar} µm",fontsize=7,va="bottom")
    for ext in ("pdf","png"):
        fig.savefig(args.out/f"FISH2_selected_meshes_shared_scale.{ext}",dpi=270)
    plt.close(fig)
    if args.volume_style:
        legend=plt.figure(figsize=(5.2,1.2))
        bar_artist=legend.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=legend.add_axes([.10,.60,.80,.20]),
                        orientation="horizontal",ticks=[tick for tick in (.02,.05,.1,.2) if norm.vmin<=tick<=norm.vmax],format="%.2g")
        bar_artist.minorticks_off()
        bar_artist.ax.tick_params(labelsize=11,length=3,pad=4)
        bar_artist.set_label("Volume (µm³)",fontsize=12,labelpad=6)
        for ext in ("pdf","png"):
            legend.savefig(args.out/f"FISH2_volume_colorbar.{ext}",dpi=270)
        plt.close(legend)
        picks["display_row"]=display_rows
        picks["display_col"]=picks.grid_col
    picks.drop(columns=["mask_path","em_path"]).to_csv(args.out/"plotted_selections.csv",index=False)
    if not replaced.empty:
        replaced.to_csv(args.out/"replaced_grid_entries.csv",index=False)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),selection_hashes={str(f):sha(f) for f in args.selection},instances=len(picks),
        replaced_entries=len(replaced),axes_extent_um=2*bound,scale_bar_um=bar,
        volume_range_um3=[picks.raw_mask_volume_um3.min(),picks.raw_mask_volume_um3.max()],
        note="Common orthographic view of independently aligned surfaces. Native mask volumes are recorded in the CSV; compact mode omits per-instance labels."))
    print(f"{len(picks)} instances; {len(replaced)} replaced cells; "
          f"{picks.raw_mask_volume_um3.min():.5g}–{picks.raw_mask_volume_um3.max():.5g} µm³")


if __name__=="__main__":
    main()
