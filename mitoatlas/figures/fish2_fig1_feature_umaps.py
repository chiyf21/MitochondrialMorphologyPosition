"""Color the fixed Fig1 FISH2 UMAP by the reviewed handcrafted features."""
import argparse
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd

from fish2_downstream.common import dump, sha, table

KEYS=["record_id","body_id"]
XY=["umap_1","umap_2"]
# Stem, input column, panel label, native-to-display conversion, ticks.
FEATURES=(
    ("SBI","SBI","SBI",1,False,[-.30,-.20,-.10,0,.10]),
    ("Diameter","mito diameter","Diameter (µm)",1e-3,True,[.4,.6,1,2,4]),
    ("PC1_length","PC1 Length","PC1 length (µm)",1e-3,True,[.4,.6,1,2,4]),
    ("PC1_cross_sectional_area","PC1 CA","PC1 cross-sectional area (µm²)",1e-6,True,[.02,.05,.10,.20,.40]),
    ("Surface_area","mito SA","Surface area (µm²)",1e-6,True,[.3,.5,1,2,5,10]),
    ("PC1_symmetry","PC1 symmetry","PC1 symmetry",1,False,[.05,.15,.25,.35,.45,.50]),
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates","features","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    coords=table(args.coordinates)
    feature_names=[column for _,column,*_ in FEATURES]
    features=table(args.features)[KEYS+feature_names]
    if len(features.merge(coords[KEYS],on=KEYS,validate="one_to_one"))!=len(features):
        raise ValueError("Some feature keys are outside the Fig1 QC cohort")
    data=coords.merge(features,on=KEYS,how="left",sort=False,validate="one_to_one")
    xy=data[XY].to_numpy()
    if not np.isfinite(xy).all():
        raise ValueError("UMAP coordinates must be finite")
    center=(xy.max(axis=0)+xy.min(axis=0))/2
    radius=np.ptp(xy,axis=0).max()*.55
    order=np.random.default_rng(20261120).permutation(len(xy))
    cmap=LinearSegmentedColormap.from_list("GnBu",plt.get_cmap("GnBu")(np.linspace(1,.23,256)))
    plt.rcParams["pdf.fonttype"]=42
    args.output.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for stem,col,label,mult,log,ticks in FEATURES:
        value=data[col]*mult
        valid=np.isfinite(value).to_numpy()
        low,high=value[valid].quantile([.01,.99])
        if not low<high or (log and low<=0):
            raise ValueError(f"Invalid color limits for {col}")
        norm=(LogNorm if log else Normalize)(vmin=low,vmax=high,clip=True)
        fig=plt.figure(figsize=(6,6))
        ax=fig.add_axes([0,0,1,1],xlim=(center[0]-radius,center[0]+radius),
                        ylim=(center[1]-radius,center[1]+radius),aspect="equal")
        ax.set_axis_off()
        ix=order[valid[order]]
        ax.scatter(*xy[~valid].T,s=1.65,c="#D0D0D0",linewidths=0,rasterized=True)
        ax.scatter(*xy[ix].T,c=value.iloc[ix].clip(low,high),s=1.65,cmap=cmap,norm=norm,
                   alpha=.70,linewidths=0,rasterized=True)
        legend=plt.figure(figsize=(6.88,1.28))
        ca=legend.add_axes([.10,.59,.80,.23])
        bar=legend.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=ca,orientation="horizontal",
                            ticks=FixedLocator([tick for tick in ticks if low<=tick<=high]),
                            format=FormatStrFormatter("%.2g"))
        bar.minorticks_off()
        bar.ax.tick_params(labelsize=18,width=1,length=4,pad=4)
        bar.set_label(f"{label} — log scale" if log else label,fontsize=15,labelpad=4)
        for suffix in ("pdf","png"):
            fig.savefig(args.output/f"FISH2_UMAP_{stem}.{suffix}",dpi=300,transparent=True)
            legend.savefig(args.output/f"FISH2_UMAP_{stem}_colorbar.{suffix}",dpi=300,transparent=True)
        plt.close(fig)
        plt.close(legend)
        summaries.append(dict(feature=col,display_label=label,scale="log" if log else "linear",
            n_values=int(valid.sum()),n_missing=int((~valid).sum()),low_p01=low,high_p99=high,
            minimum=value[valid].min(),maximum=value[valid].max(),n_below=int((value<low).sum()),
            n_above=int((value>high).sum())))
    pd.DataFrame(summaries).to_csv(args.output/"color_ranges.csv",index=False)
    data.loc[data[feature_names].isna().any(axis=1),KEYS+feature_names].to_csv(
        args.output/"missing_features.csv",index=False)
    dump(args.output/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),input_hashes={str(p):sha(p) for p in (args.coordinates,args.features)},
        points=len(data),palette="Fig1 reversed GnBu",color_saturation="1st and 99th percentiles"))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
