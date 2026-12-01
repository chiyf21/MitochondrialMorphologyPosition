"""Render a log-volume UMAP and a compact vertical tree near its branches."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load
from .fish2_selected_mesh_grid import projected
from .fish2_volume_paths import XY
from .fish2_reviewed_volume_branches import along

PALETTE = ("#4542C2", "#FFADD9")
SCALE = .046
HEIGHT = 1.63
BAR_UM = 3
# Segment names agree with the review export. Each terminal segment maps to branch 1–4.
LANDING = {
    "Trunk": (.480,.981,.855),
    "Upper fork": (.242,.855,.670),
    "Lower fork": (.718,.855,.670),
    "A": (.353,.670,.288),
    "B": (.115,.670,.194),
    "C": (.829,.670,.211),
    "D": (.591,.670,.063),
}
BRANCH_NODES = {"A":(3,5), "B":(3,7), "C":(8,10), "D":(8,12),
                "Trunk":(1,2), "Upper fork":(2,3), "Lower fork":(2,8)}


def gradient(ax, xy, low, high, cmap, norm, linewidth):
    widths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    length=np.r_[0,np.cumsum(widths)]
    phases=(length[:-1]+length[1:])/(2*length[-1])
    colors=cmap(norm(np.exp(np.log(low)+(np.log(high)-np.log(low))*phases)))
    segments=np.stack([xy[:-1],xy[1:]],axis=1)
    ax.add_collection(LineCollection(segments,colors=colors,linewidths=linewidth,
                                    capstyle="round",zorder=4))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("coordinates","tree","dataset","ordered","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--root-additions",type=Path,help="CSV exported by the root review page")
    parser.add_argument("--mesh-color-max",type=float,default=.2,help="Upper saturation point in µm³")
    parser.add_argument("--replace",nargs=2,action="append",default=[],metavar=("OLD","NEW"),
                        help="Replace one review key with another on the same UMAP edge")
    args=parser.parse_args()
    data=table(args.coordinates)
    index=args.dataset/"instance_map.csv"
    ordered=table(args.ordered).assign(source="user_reviewed")
    node_vol=table(args.tree/"nodes.csv").set_index("node").volume_um3
    paths=table(args.tree/"path_vertices.csv")
    lines={int(edge): part.sort_values("vertex")[XY].to_numpy()
           for edge,part in paths.groupby("child")}
    candidates=table(args.candidates)
    candidates=candidates[~candidates.record_id.isin(ordered.record_id)
        & candidates.volume_um3.between(ordered.volume_um3.min(),ordered.volume_um3.max())
        & candidates.component_fraction.ge(.999)]
    # M081 shows a detached fragment in the rendered surface despite its native mask fraction.
    candidates=candidates[~candidates.key.eq("M081")]
    additions=[]
    for branch,edges in zip("ABCD",((4,5),(6,7),(9,10),(11,12))):
        options=[]
        offset=0
        for edge in edges:
            line=lines[edge]
            for row in candidates[candidates.edge.eq(edge)].itertuples(index=False):
                progress, off=along(np.array([row.umap_1,row.umap_2]),line)
                options.append((row,offset+progress,off))
            offset+=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
        positions=ordered.loc[ordered.segment.eq(branch),"path_distance"].tolist()
        for _ in range(6):
            row,progress,_=max(options,key=lambda x:min(abs(x[1]-p) for p in positions)-.65*x[2])
            additions.append(dict(segment=branch,key=row.key,record_id=row.record_id,body_id=row.body_id,
                                  volume_um3=row.volume_um3,path_distance=progress,source="supplemental"))
            options=[x for x in options if x[0].record_id!=row.record_id]
            positions.append(progress)
    all_rows=pd.concat([ordered,pd.DataFrame(additions)],ignore_index=True)
    if args.root_additions:
        review=table(args.root_additions)
        key_fields=["key",*KEYS,"edge"]
        root_names={2:"Trunk",3:"Upper fork",8:"Lower fork"}
        confirmed=review[key_fields].merge(table(args.candidates),on=key_fields,validate="one_to_one")
        if (review.empty or len(confirmed)!=len(review)
                or not confirmed.edge.isin(root_names).all()
                or confirmed.record_id.isin(all_rows.record_id).any()):
            raise ValueError("Root additions must uniquely match new candidates on the three shared edges")
        for row in confirmed.itertuples(index=False):
            progress,_=along(np.array([row.umap_1,row.umap_2]),lines[row.edge])
            all_rows.loc[len(all_rows),["segment","key",*KEYS,"volume_um3","path_distance","source"]]=[
                root_names[row.edge],row.key,row.record_id,row.body_id,row.volume_um3,progress,"user_root_reviewed"]
    candidate_by_key=table(args.candidates).set_index("key",verify_integrity=True)
    for old,new in args.replace:
        target=all_rows.index[all_rows.key.eq(old)]
        if (len(target)!=1 or new in set(all_rows.key) or old not in candidate_by_key.index
                or new not in candidate_by_key.index):
            raise ValueError(f"Invalid specimen replacement: {old} → {new}")
        prev,row=candidate_by_key.loc[old],candidate_by_key.loc[new]
        if prev.edge!=row.edge:
            raise ValueError(f"Replacement must use the same UMAP edge: {old} → {new}")
        i=target[0]
        line=lines[row.edge]
        previous_progress,_=along(prev[XY].to_numpy(dtype=float),line)
        progress,_=along(row[XY].to_numpy(dtype=float),line)
        all_rows.loc[i,"path_distance"]+=progress-previous_progress
        all_rows.loc[i,["key",*KEYS,"volume_um3","source"]]=[
            new,row.record_id,row.body_id,row.volume_um3,"replacement"]
    selection=all_rows.merge(table(index)[KEYS+["mask_path","em_path"]],on=KEYS,validate="one_to_one")
    if len(selection)!=len(all_rows) or not selection.record_id.is_unique:
        raise ValueError("Missing or duplicated specimen")
    cmap=LinearSegmentedColormap.from_list("volume",PALETTE)
    minimum,maximum=selection.volume_um3.min(),selection.volume_um3.max()
    if not minimum < args.mesh_color_max:
        parser.error("--mesh-color-max must exceed the minimum selected volume")
    points_norm=LogNorm(minimum,maximum,clip=True)
    norm=LogNorm(minimum,args.mesh_color_max,clip=True)
    points_cmap=LinearSegmentedColormap.from_list("GnBu",plt.get_cmap("GnBu")(np.linspace(1,.23,256)))
    plt.rcParams["pdf.fonttype"]=42

    fig=plt.figure(figsize=(6,6))
    xy=data[XY].to_numpy()
    center=(xy.max(axis=0)+xy.min(axis=0))/2
    radius=np.ptp(xy,axis=0).max()*.55
    ax=fig.add_axes([0,0,1,1],xlim=(center[0]-radius,center[0]+radius),
                    ylim=(center[1]-radius,center[1]+radius),aspect="equal")
    ax.set_axis_off()
    order=np.random.default_rng(20261120).permutation(len(xy))
    ax.scatter(*xy[order].T,c=data.volume_um3.iloc[order],cmap=points_cmap,norm=points_norm,
               alpha=.70,s=1.65,linewidths=0,rasterized=True)
    lines={}
    for (parent,child),group in paths.groupby(["parent","child"]):
        line=group.sort_values("vertex")[XY].to_numpy()
        lines[child]=(parent,line)
        ax.plot(*line.T,c="white",lw=5,solid_capstyle="round",zorder=3)
    for child,(parent,line) in lines.items():
        gradient(ax,line,node_vol[parent],node_vol[child],cmap,norm,2.7)
    mesh_fig=plt.figure(figsize=(6.1,10.2))
    ma=mesh_fig.add_axes([.018,.017,.964,.961],xlim=(.035,1.035),ylim=(.012,1.016*HEIGHT),aspect="equal")
    ma.set_axis_off()
    for endpoints,y,node in (((.242,.718),.855,2),((.115,.353),.670,3),((.591,.829),.670,8)):
        ma.plot(endpoints,[y*HEIGHT,y*HEIGHT],color=cmap(norm(node_vol[node])),lw=2.1,
                solid_capstyle="round",zorder=3)
    shown=[]
    for name,(x,top,bottom) in LANDING.items():
        top,bottom=top*HEIGHT,bottom*HEIGHT
        parent,child=BRANCH_NODES[name]
        yy=np.linspace(top,bottom,140)
        gradient(ma,np.column_stack([np.full_like(yy,x),yy]),node_vol[parent],node_vol[child],cmap,norm,2.1)
        group=selection[selection.segment.eq(name)].sort_values(["volume_um3","path_distance","record_id"])
        # Use schematic spacing to show the ascending measured volumes.
        positions=np.linspace(top-.014,bottom+.018,len(group))
        if name=="D":
            positions[-4:]+=np.array([.003,.009,.021,-.006])
        for step,(y,row) in enumerate(zip(positions,group.itertuples(index=False)),1):
            asset=load(row,smooth_mesh=True)
            if asset is None:
                raise ValueError(f"Invalid selected mesh {row.key}")
            color=cmap(norm(row.volume_um3))
            tri,lit=projected(*asset[:2],color=color)
            tri*=SCALE
            tx=x+.029-tri[:,:,0].min()
            ma.add_collection(PolyCollection(tri+[tx,y],facecolors=lit,edgecolors="none",
                                              rasterized=True,zorder=5))
            shown.append(dict(segment=name,branch=dict(zip("ABCD",range(1,5))).get(name),
                             key=row.key,record_id=row.record_id,volume_um3=row.volume_um3,
                             path_distance=row.path_distance,source=row.source,display_step=step))
    if len(shown)!=len(selection) or len(shown)!=len({r["record_id"] for r in shown}):
        raise ValueError("Figure omitted or duplicated reviewed specimens")
    bar_left,bar_y=.858,.048
    bar_right=bar_left+BAR_UM*SCALE
    ma.plot([bar_left,bar_right],[bar_y]*2,lw=2.7,color="#2D303A",solid_capstyle="butt")
    ma.text((bar_left+bar_right)/2,bar_y-.011,f"{BAR_UM} µm",ha="center",va="top",fontsize=10)
    mesh_fig.canvas.draw()
    ends=ma.transData.transform([(bar_left,bar_y),(bar_right,bar_y)])
    bar_inches=(ends[1,0]-ends[0,0])/mesh_fig.dpi
    ruler=plt.figure(figsize=(bar_inches+.42,.40))
    start,end=.21/(bar_inches+.42),1-.21/(bar_inches+.42)
    ruler.add_artist(plt.Line2D([start,end],[.69,.69],transform=ruler.transFigure,
                                lw=2.7,color="#2D303A",solid_capstyle="butt"))
    ruler.text(.5,.53,f"{BAR_UM} µm",ha="center",va="top",fontsize=10)
    legends=[]
    for key,c,normalizer in (("FISH2_UMAP_volume_colorbar",points_cmap,points_norm),
                             ("FISH2_paths_mesh_volume_colorbar",cmap,norm)):
        legend=plt.figure(figsize=(5.1,1.15))
        saturates=normalizer is norm and maximum>normalizer.vmax
        ticks=[t for t in (.02,.05,.1,.2,.5,1) if normalizer.vmin<=t<=normalizer.vmax]
        if saturates and normalizer.vmax not in ticks:
            ticks.append(normalizer.vmax)
        bar=legend.colorbar(ScalarMappable(norm=normalizer,cmap=c),cax=legend.add_axes([.10,.59,.80,.22]),
            orientation="horizontal",ticks=ticks,format="%.2g",extend="max" if saturates else "neither")
        if saturates:
            bar.set_ticks(ticks,labels=[f"{t:.2g}" if t!=normalizer.vmax else f"≥{t:.2g}" for t in ticks])
        bar.minorticks_off()
        bar.ax.tick_params(labelsize=9,length=2,pad=3)
        bar.set_label("Volume (µm³, log scale)",fontsize=10,labelpad=4)
        legends.append((key,legend))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,panel in (("FISH2_UMAP_unnumbered_branches",fig),("FISH2_vertical_mesh_tree",mesh_fig),
                       ("FISH2_mesh_scale_3um",ruler),*legends):
        for ext in ("pdf","png"):
            panel.savefig(args.out/f"{name}.{ext}",dpi=300)
        plt.close(panel)
    pd.DataFrame(shown).astype({"branch":"Int64"}).to_csv(args.out/"shown_instances.csv",index=False)
    inputs=[args.coordinates,args.ordered,args.candidates,index,args.tree/"nodes.csv",args.tree/"path_vertices.csv"]
    if args.root_additions:
        inputs.append(args.root_additions)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),inputs={str(p):sha(p) for p in inputs},scale=SCALE,palette=PALETTE,
        point_color="Reversed GnBu, log volume",bar_um=BAR_UM,bar_inches=bar_inches,mesh_color_max=args.mesh_color_max,
        mesh_order="Ascending volume per displayed segment",line_colors="Log interpolation between original tree anchor volumes"))


if __name__=="__main__":
    main()
