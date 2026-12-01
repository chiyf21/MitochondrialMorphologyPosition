"""Export a local FISH2 mesh and EM candidate review dashboard."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, load

GRID = 8
BINS = tuple(range(1, GRID+1))
PER_GROUP = 4


def export_mesh(directory, verts, faces):
    fig = plt.figure(figsize=(7.2,2.55),facecolor="#f2f6f8",layout="constrained")
    domain = abs(verts).max()*1.12
    for j,(elev,azim,label) in enumerate(((22,-72,"Oblique"),(8,-90,"Side"),(12,0,"End"))):
        ax = fig.add_subplot(1,3,j+1,projection="3d",proj_type="ortho",facecolor="#f2f6f8")
        ax.view_init(elev=elev,azim=azim)
        poly = Poly3DCollection(verts[faces],facecolors="#77b4be",shade=True)
        poly.set_edgecolor("none")
        ax.add_collection3d(poly)
        ax.set(xlim=(-domain,domain),ylim=(-domain,domain),zlim=(-domain,domain))
        ax.set_box_aspect((1,1,1),zoom=1.55)
        ax.set_axis_off()
        ax.set_title(label,fontsize=10,color="#405466",pad=0)
    fig.savefig(directory/"mesh.webp",dpi=115)
    plt.close(fig)


def export_slices(directory,row):
    em = np.load(row.em_path,mmap_mode="r")
    mask = np.load(row.mask_path,mmap_mode="r")
    h,w = em.shape[1:]
    factor = min(1,480/max(h,w))
    width,height = max(1,round(w*factor)),max(1,round(h*factor))
    low,high = np.percentile(em[::max(1,len(em)//30),::4,::4],[2,98])
    if high<=low:
        raise ValueError("No grayscale range")
    for z,(plane,seg) in enumerate(zip(em,mask)):
        image = Image.fromarray(np.clip((plane.astype(float)-low)*255/(high-low),0,255).astype("uint8"))
        image.resize((width,height),Image.Resampling.LANCZOS).save(directory/f"e{z}.webp",quality=84)
        pixels = np.asarray(Image.fromarray(seg>0).resize((width,height),Image.Resampling.NEAREST))
        edge = pixels & ~ndi.binary_erosion(pixels,border_value=0)
        rgba = np.zeros((height,width,4),dtype="uint8")
        rgba[edge] = [74,237,222,255]
        Image.fromarray(rgba).save(directory/f"m{z}.png",optimize=True)
    return width, height, len(em), w*8/width


def measure_mesh(record):
    row = SimpleNamespace(**record)
    try:
        asset=load(row,smooth_mesh=True)
    except (OSError,ValueError):
        return None
    if asset is None:
        return None
    verts,faces=asset[:2]
    a,b,c=verts[faces].transpose(1,0,2).astype(np.float64)
    area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()
    volume=abs(np.einsum("ij,ij->",a,np.cross(b,c)))/6
    if not np.isfinite(area+volume) or volume<=0:
        return None
    ratio=area/np.cbrt(36*np.pi*volume**2)
    if ratio<1-1e-5:
        raise ValueError(f"Invalid mesh area/volume ratio for {row.record_id}: {ratio}")
    return row.record_id,volume*1e9,ratio


def complexity_pool(rows, workers):
    rows=rows.copy()
    rows["rough_complexity"]=rows["mito SA"]/np.cbrt(36*np.pi*rows["size"]**2)
    rows=rows.loc[np.isfinite(rows.rough_complexity)&rows.rough_complexity.gt(0)]
    rows["volume_bin"]=pd.qcut(rows["size"],GRID,labels=BINS)
    rows["shape_bin"]=pd.qcut(rows.rough_complexity,GRID,labels=BINS)
    rng=np.random.default_rng(20261129)
    groups=[]
    for _,group in rows.groupby(["volume_bin","shape_bin"],observed=True):
        ix=rng.choice(group.index,size=min(24,len(group)),replace=False)
        groups.append(group.loc[ix])
    audit=pd.concat(groups,ignore_index=True)
    cols=["record_id","em_path","mask_path"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured=list(pool.map(measure_mesh,audit[cols].to_dict("records"),chunksize=3))
    metrics=pd.DataFrame([x for x in measured if x is not None],
                         columns=["record_id","display_volume_nm3","surface_complexity"])
    result=audit.merge(metrics,on="record_id",validate="one_to_one")
    print(f"Recomputed area and volume on {len(result)} / {len(audit)} sampled masks",flush=True)
    return result,len(audit)


def extra_rows(args, rows, feat, index):
    previous = table(args.extra_rows)
    rows = rows.loc[~rows.record_id.isin(previous.record_id)].copy()
    rows["native_um3"] = rows.voxel_count * 8 * 8 * 30 / 1e9
    items = []
    bands = [(2, .0197, .0254), (9, .112, .1455), (11, .202, .285)]
    rng = np.random.default_rng(20261129)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("fish2_mito_overview_review.html"), args.out/"index.html")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for display_row, low, high in bands:
            band = rows.loc[rows.native_um3.between(low, high)].copy()
            band["rough"] = band["mito SA"]/np.cbrt(36*np.pi*band["size"]**2)
            band = band.loc[np.isfinite(band.rough) & band.rough.gt(0)].sort_values("rough")
            # Cover the full range of plausible shapes without measuring every mask.
            parts = [band.iloc[ix] for ix in np.array_split(np.arange(len(band)), GRID) if len(ix)]
            audit = pd.concat([part.sample(min(24,len(part)),random_state=rng) for part in parts])
            measured = list(pool.map(measure_mesh, audit.to_dict("records"), chunksize=3))
            metrics = pd.DataFrame([m for m in measured if m is not None],
                                   columns=["record_id","volume_nm3","surface_complexity"])
            group = audit.merge(metrics,on="record_id",validate="one_to_one")
            group["shape_bin"] = pd.qcut(group.surface_complexity, GRID, labels=BINS)
            for col, candidates in group.groupby("shape_bin",observed=True):
                scores = np.log(candidates[["native_um3","surface_complexity"]])
                distance = ((scores-scores.median())/scores.std()).pow(2).sum(axis=1)
                used = set()
                for row in candidates.assign(distance=distance).sort_values(["distance","record_id"]).itertuples():
                    if row.body_id in used:
                        continue
                    try:
                        asset = load(row,smooth_mesh=True)
                        if asset is None:
                            continue
                        key = f"X{len(items)+1:03d}"
                        directory = args.out/"assets"/key
                        directory.mkdir(parents=True,exist_ok=True)
                        width,height,sections,nm_per_px = export_slices(directory,row)
                        export_mesh(directory,*asset[:2])
                    except (OSError,ValueError):
                        continue
                    used.add(row.body_id)
                    items.append(dict(key=key,record_id=row.record_id,body_id=row.body_id,
                        cell_type=row.cell_type,volume_bin=display_row,shape_bin=int(col),
                        grid_row=display_row,grid_col=int(col),volume_nm3=row.volume_nm3,
                        mask_volume_nm3=row.native_um3*1e9,surface_complexity=row.surface_complexity,
                        elongation=row.elongation,largest_component=asset[-1],within_bin_rank=len(used),
                        center_z=asset[-2],sections=sections,width=width,height=height,nm_per_px=nm_per_px))
                    if len(used)==PER_GROUP:
                        break
                if len(used)!=PER_GROUP:
                    raise ValueError(f"Insufficient candidates for row {display_row}, column {col}")
            print(f"Exported row {display_row} with {len(group)} measured masks",flush=True)
    assert len(items)==len(bands)*GRID*PER_GROUP
    assert len({item["record_id"] for item in items})==len(items)
    pd.DataFrame(items).to_csv(args.out/"candidates.csv",index=False)
    (args.out/"data.js").write_text("window.EXTRA_ROWS = true;\nwindow.CANDIDATES = "
                                    +json.dumps(items,ensure_ascii=True)+";\n")
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),bands_um3=bands,seed=20261129,selection_count=len(items),
        input_hashes={str(p):sha(p) for p in (feat,index,args.extra_rows)},
        shape_order="Surface area divided by equal-volume sphere area, octiles within each added row."))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--mesh-only",type=Path,help="Re-render the mesh assets for an existing candidates.csv")
    parser.add_argument("--surface-complexity",action="store_true")
    parser.add_argument("--extend-candidates",type=Path,
                        help="Existing complexity dashboard directory; add six candidates to columns 6–8")
    parser.add_argument("--extra-rows",type=Path,help="Previous plotted selections CSV to exclude when adding rows")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.extend_candidates and (not args.surface_complexity or args.mesh_only):
        parser.error("--extend-candidates requires --surface-complexity")
    if args.extra_rows and (args.mesh_only or args.extend_candidates):
        parser.error("--extra-rows cannot be combined with other extension modes")
    feat=args.dataset/"handcrafted_features22.csv"
    index=args.dataset/"instance_map.csv"
    if args.mesh_only:
        candidates=table(args.mesh_only)
        index_rows=table(index)[KEYS+["mask_path","em_path"]]
        chosen=candidates.merge(index_rows,on=KEYS,how="left",validate="one_to_one")
        if chosen.key.duplicated().any() or chosen[["em_path","mask_path"]].isna().any().any():
            raise ValueError("Candidate IDs and source paths do not align")
        args.out.mkdir(parents=True,exist_ok=False)
        for row in chosen.itertuples():
            asset=load(row,smooth_mesh=True)
            if asset is None:
                raise ValueError(f"Invalid candidate {row.key}")
            directory=args.out/"assets"/row.key
            directory.mkdir(parents=True)
            export_mesh(directory,*asset[:2])
        dump(args.out/"mesh_run.json",dict(
            commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            arguments=vars(args), candidate_sha256=sha(args.mesh_only), meshes=len(chosen),
            rendering="12 nm target sampling, Gaussian sigma 30 nm along Z and 18 nm along XY, volume-matched isovalue."))
        return
    lengths=["PC1 Length","PC3 Length"]
    rows=table(feat)[KEYS+["size","mito SA",*lengths]].merge(
        table(index)[KEYS+["em_path","mask_path","array_axis_order","voxel_size_xyz_nm","cell_type","voxel_count"]],
        on=KEYS,validate="one_to_one")
    rows=rows.loc[rows.array_axis_order.eq("ZYX") & rows.voxel_size_xyz_nm.eq("8,8,30")
                  & rows[["size",*lengths]].gt(0).all(axis=1)].copy()
    rows["elongation"]=rows[lengths[0]]/rows[lengths[1]]
    if args.extra_rows:
        extra_rows(args,rows,feat,index)
        return
    shape="surface_complexity" if args.surface_complexity else "elongation"
    volume="display_volume_nm3" if args.surface_complexity else "size"
    sampled=len(rows)
    if args.surface_complexity:
        rows,sampled=complexity_pool(rows,args.workers)
    rows["volume_bin"]=pd.qcut(rows[volume],GRID,labels=BINS)
    rows["shape_bin"]=pd.qcut(rows[shape],GRID,labels=BINS)
    group_neurons=rows.groupby(["volume_bin","shape_bin"],observed=True).body_id.nunique()
    if len(group_neurons)!=GRID**2 or group_neurons.min()<PER_GROUP:
        raise ValueError(f"Too few candidate neurons for some grid cells: {group_neurons.to_dict()}")
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("fish2_mito_overview_review.html"),args.out/"index.html")
    group_neurons.rename("candidate_neurons").to_csv(args.out/"grid_coverage.csv")
    if args.extend_candidates:
        frozen = table(args.extend_candidates/"candidates.csv")
        text = (args.extend_candidates/"data.js").read_text().strip()
        if not text.startswith("window.CANDIDATES = "):
            raise ValueError("Unexpected existing dashboard data format")
        items = json.loads(text.removeprefix("window.CANDIDATES = ").removesuffix(";"))
        if len(items)!=len(frozen) or [item["key"] for item in items]!=frozen.key.tolist():
            raise ValueError("Existing data and candidate manifest differ")
        joined = frozen.merge(rows[KEYS+["volume_bin","shape_bin"]],on=KEYS,how="left",
                              suffixes=("_old","_current"),validate="one_to_one")
        if any(not joined[f"{name}_old"].eq(joined[f"{name}_current"]).all()
               for name in ("volume_bin","shape_bin")):
            raise ValueError("The remeasured grid differs from the existing dashboard")
        old_count=len(items)
        cols=(6,7,8)
        target=6
    else:
        frozen=pd.DataFrame(columns=["volume_bin","shape_bin","body_id"])
        items=[]
        old_count=0
        cols=BINS
        target=PER_GROUP
    for v in BINS[::-1]:
        for e in cols:
            existing=frozen.loc[frozen.volume_bin.eq(v)&frozen.shape_bin.eq(e)]
            used=set(existing.body_id)
            group=rows.loc[rows.volume_bin.eq(v)&rows.shape_bin.eq(e)].copy()
            measures=np.log(group[[volume,shape]])
            distance=((measures-measures.median())/measures.std()).pow(2).sum(axis=1)
            candidates=group.assign(distance=distance).sort_values(["distance","record_id"])
            cell_items=[]
            for row in candidates.itertuples():
                if row.body_id in used:
                    continue
                try:
                    asset=load(row,smooth_mesh=True)
                except (OSError,ValueError):
                    continue
                if asset is None:
                    continue
                verts,faces,_,_,z,purity=asset
                key=f"M{len(items)+1:03d}"
                directory=args.out/"assets"/key
                directory.mkdir(parents=True)
                export_mesh(directory,verts,faces)
                width,height,sections,nm_per_px=export_slices(directory,row)
                item=dict(key=key,record_id=row.record_id,body_id=row.body_id,cell_type=row.cell_type,
                          volume_bin=v,shape_bin=e,grid_row=GRID+1-v,grid_col=e,volume_nm3=float(getattr(row,volume)),mask_volume_nm3=float(row.size),
                          surface_complexity=getattr(row,"surface_complexity",None),elongation=float(row.elongation),
                          largest_component=float(purity),within_bin_rank=len(existing)+len(cell_items)+1,
                          center_z=z,sections=sections,width=width,height=height,nm_per_px=nm_per_px)
                items.append(item)
                cell_items.append(item)
                used.add(row.body_id)
                if len(cell_items)==target:
                    break
            if len(cell_items)!=target:
                raise ValueError(f"Insufficient candidates for {v}, {e}")
            print(v,e,len(cell_items),flush=True)
    assert len(items)==old_count+GRID*len(cols)*target and len({item["record_id"] for item in items})==len(items)
    pd.DataFrame(items).to_csv(args.out/"candidates.csv",index=False)
    (args.out/"data.js").write_text("window.CANDIDATES = "+json.dumps(items,ensure_ascii=True)+";\n")
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),selections=len(items), added=len(items)-old_count, sampled_pool=sampled, eligible_pool=len(rows),
        volume_axis=volume,shape_axis=shape,input_hashes={str(p):sha(p) for p in (feat,index)},
        selection="Four per volume and shape octile, closest to bin log-feature center, neurons distinct within each cell, largest mask component at least 99%. Complexity mode remeasures a stratified candidate sample using the same closed mesh for area and volume.",
        em="Original axial stack, one intensity window per instance. Surface previews are autoscaled."))


if __name__=="__main__":
    main()
