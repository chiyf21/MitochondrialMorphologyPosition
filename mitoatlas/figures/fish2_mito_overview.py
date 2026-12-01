"""Draw paired FISH2 morphology and EM overviews on a volume/elongation grid."""
import argparse
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from fish2_downstream.common import dump, sha, table

KEYS = ["record_id", "body_id"]
SCALE = (30, 8, 8)


def load(row, smooth_mesh=False):
    mask = np.load(row.mask_path, mmap_mode="r") > 0
    em = np.load(row.em_path, mmap_mode="r")
    if mask.shape != em.shape or len(mask.shape)!=3 or min(mask.shape)<3:
        return None
    components,n = ndi.label(mask)
    sizes = np.bincount(components.ravel())[1:]
    if not n or sizes.max()/sizes.sum()<.99:
        return None
    mask = components==sizes.argmax()+1
    if smooth_mesh:
        # Use physical smoothing lengths and interpolate more finely than the native Z spacing.
        padded = np.pad(mask, ((4,4),(9,9),(9,9))).astype(np.float32)
        sample_nm = 12
        resized = ndi.zoom(padded, np.asarray(SCALE)/sample_nm, order=1,
                           grid_mode=True, mode="grid-constant")
        spacing = np.asarray(SCALE)*np.asarray(padded.shape)/np.asarray(resized.shape)
        field = ndi.gaussian_filter(resized, np.array([30,18,18])/spacing)
        # Pick the isovalue from the original physical volume to limit smoothing shrinkage.
        count = int(round(mask.sum()*np.prod(SCALE)/np.prod(spacing)))
        level = float(np.partition(field.ravel(), field.size-count)[field.size-count])
    else:
        sample_nm = 18
        resized = ndi.zoom(np.pad(mask,2).astype(np.float32),np.array(SCALE)/sample_nm,order=1)
        field = ndi.gaussian_filter(resized,.65)
        spacing, level = np.full(3,sample_nm), .5
    verts, faces, _, _ = marching_cubes(field,level,spacing=spacing/1000,
                                        step_size=1,allow_degenerate=False)
    verts -= verts.mean(axis=0)
    _, basis = np.linalg.eigh(np.cov(verts.T))
    verts = verts @ basis[:,::-1]
    # Use a right-handed frame so surface lighting is consistent.
    if np.linalg.det(basis[:,::-1])<0:
        verts[:,2] *= -1
    z = int(mask.sum(axis=(1,2)).argmax())
    return verts,faces,np.asarray(em[z]),mask[z],z,float(sizes.max()/sizes.sum())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--shape-axis",choices=("elongation","surface-complexity"),default="elongation")
    args=parser.parse_args()
    feat=args.dataset/"handcrafted_features22.csv"
    index=args.dataset/"instance_map.csv"
    lengths=["PC1 Length","PC3 Length"]
    rows=table(feat)[KEYS+["size","mito SA",*lengths]].merge(
        table(index)[KEYS+["em_path","mask_path","array_axis_order","voxel_size_xyz_nm"]],on=KEYS,validate="one_to_one")
    rows=rows.loc[rows.array_axis_order.eq("ZYX") & rows.voxel_size_xyz_nm.eq("8,8,30")
                  & rows[["size","mito SA",*lengths]].gt(0).all(axis=1)].copy()
    rows["elongation"]=rows[lengths[0]]/rows[lengths[1]]
    rows["surface_complexity"]=rows["mito SA"]/np.cbrt(36*np.pi*rows["size"]**2)
    feature = "surface_complexity" if args.shape_axis=="surface-complexity" else "elongation"
    axis_label = ("Relative surface area (outer-shape complexity)" if feature=="surface_complexity"
                  else "Elongation  (PC1 / PC3 length)")
    volume_octiles = pd.qcut(rows["size"],8,labels=range(1,9))
    shape_octiles = pd.qcut(rows[feature],8,labels=range(1,9))
    coverage = pd.crosstab(volume_octiles,shape_octiles).sort_index(ascending=False)
    print("8x8 cohort counts by volume and shape octile")
    print(coverage.to_string())
    print("Spearman",rows[["size","surface_complexity","elongation"]].corr(method="spearman").round(3))
    print("Relative surface area percentiles", rows.surface_complexity.quantile([.01,.50,.99]).to_dict())
    cols=("Low","Mid-low","Mid-high","High")
    row_names=("Large","Medium","Small")
    rows["vbin"]=pd.qcut(rows["size"],3,labels=row_names[::-1])
    rows["ebin"]=pd.qcut(rows[feature],4,labels=cols)
    used=set()
    assets=[]
    for v in row_names:
        for e in cols:
            group=rows.loc[rows.vbin.eq(v)&rows.ebin.eq(e)].copy()
            shape=np.log(group[["size",feature]])
            distance=((shape-shape.median())/shape.std()).pow(2).sum(axis=1)
            candidates=group.assign(distance=distance).sort_values(["distance","record_id"])
            for row in candidates.itertuples():
                if row.body_id in used:
                    continue
                asset=load(row,smooth_mesh=feature=="surface_complexity")
                if asset is not None:
                    break
            else:
                raise ValueError(f"No representative for {v}, {e}")
            used.add(row.body_id)
            assets.append((row,asset))
    assert len(assets)==12 and len(used)==12
    args.out.mkdir(parents=True,exist_ok=False)
    coverage.to_csv(args.out/"grid8_cohort_counts.csv")
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig=plt.figure(figsize=(12,6.15))
    left,right=(fig.add_gridspec(3,4,left=a,right=b,bottom=.08,top=.86,wspace=.08,hspace=.07)
                for a,b in ((.091,.488),(.571,.98)))
    fig.text(.091,.941,"a   3D outer morphology",fontsize=17,weight="bold")
    fig.text(.571,.941,"b   Matched EM sections",fontsize=17,weight="bold")
    fig.text(.018,.48,"Volume",rotation=90,ha="center",fontsize=11)
    for start,end in ((.091,.488),(.571,.98)):
        fig.text((start+end)/2,.033,axis_label,ha="center",fontsize=11)
    domain=max(abs(verts).max() for _,(verts,*_) in assets)*1.06
    manifest=[]
    for i,(row,(verts,faces,em,mask,z,purity)) in enumerate(assets):
        ri,ci=divmod(i,4)
        ax=fig.add_subplot(left[ri,ci],projection="3d",proj_type="ortho")
        ax.view_init(elev=22,azim=-72)
        tris=verts[faces]
        poly=Poly3DCollection(tris,facecolors="#66a6ae",shade=True,
                              rasterized=True)
        poly.set_edgecolor("none")
        ax.add_collection3d(poly)
        ax.set(xlim=(-domain,domain),ylim=(-domain,domain),zlim=(-domain,domain))
        ax.set_box_aspect((1,1,1),zoom=1.68)
        ax.set_axis_off()
        # Measure the horizontal projected mesh scale in the orthographic view.
        if i==8:
            from mpl_toolkits.mplot3d import proj3d
            ax.apply_aspect()
            p0=np.array(proj3d.proj_transform(0,0,0,ax.get_proj())[:2])
            p1=np.array(proj3d.proj_transform(1,0,0,ax.get_proj())[:2])
            length=np.linalg.norm(ax.transData.transform(p1)-ax.transData.transform(p0))
            f=length/(fig.dpi*fig.get_figwidth())
            x=ax.get_position().x0+.008
            y=ax.get_position().y0+.004
            fig.add_artist(plt.Line2D([x,x+f],[y,y],transform=fig.transFigure,c="#202633",lw=2))
            fig.text(x,y-.018,"1 µm",fontsize=8)
        tile=fig.add_subplot(right[ri,ci])
        low,high=np.percentile(em,[2,98])
        tile.imshow(em,cmap="gray",vmin=low,vmax=high,interpolation="nearest")
        tile.contour(np.pad(mask,1),levels=[.5],colors=["#6de0df"],linewidths=.52,
                     origin=None,extent=(-1,mask.shape[1],-1,mask.shape[0]))
        h,w=em.shape
        bar_nm=300 if w*.008<1 else 500
        x0=w*.065
        y0=h*.90
        tile.plot([x0,x0+bar_nm/8],[y0,y0],color="black",linewidth=3)
        tile.plot([x0,x0+bar_nm/8],[y0,y0],color="white",linewidth=1.45)
        tile.text(x0,y0-h*.045,f"{bar_nm} nm",color="white",fontsize=6,
                  bbox=dict(facecolor="black",alpha=.75,pad=.7,edgecolor="none"))
        tile.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5))
        tile.set_axis_off()
        if ri==0:
            for grid in (left,right):
                cell=grid[0,ci].get_position(fig)
                fig.text((cell.x0+cell.x1)/2,.879,cols[ci],ha="center",fontsize=10)
        if ci==0:
            box=ax.get_position()
            fig.text(.082,(box.y0+box.y1)/2,row_names[ri],ha="right",va="center",fontsize=10)
        manifest.append(dict(panel=f"{ri+1}.{ci+1}",record_id=row.record_id,body_id=row.body_id,
                             volume_nm3=row.size,elongation=row.elongation,surface_complexity=row.surface_complexity,
                             volume_bin=row.vbin,shape_bin=row.ebin,em_z_local=z,largest_component_fraction=purity,
                             em_path=row.em_path,mask_path=row.mask_path))
    for ext in ("pdf","png"):
        fig.savefig(args.out/f"FISH2_mitochondria_overview.{ext}",dpi=320)
    plt.close(fig)
    pd.DataFrame(manifest).to_csv(args.out/"selected_instances.csv",index=False)
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        dataset=args.dataset,shape_axis=feature,inputs={str(p):sha(p) for p in (feat,index)},candidate_instances=len(rows),
        selection="Three volume quantile bins by four shape-axis quantile bins. Closest to joint bin median in log features, distinct neurons, largest mask component >=99%.",
        mesh="Orthographic common scale, smoothed isosurface, PCA orientation.",
        em="Original XY slice with largest mask area; per-tile 2–98% contrast and local scale bar."))


if __name__=="__main__":
    main()
