"""Export a separate review set covering the upper FISH2 mask volume tail."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from fish2_downstream.common import dump, sha, table
from .fish2_mito_overview import KEYS, SCALE
from .fish2_mito_overview_review import export_mesh, export_slices

BANDS=(.95,.99,.999,1.0)
LABELS=("P95–P99","P99–P99.9","P99.9+")
COLS=8
PER_CELL=2


def geometry(row):
    raw=np.load(row.mask_path,mmap_mode="r")
    if raw.shape!=np.load(row.em_path,mmap_mode="r").shape or raw.ndim!=3:
        raise ValueError(f"Unaligned EM and mask for {row.record_id}")
    native=np.asarray(SCALE)
    sample=max(12,float(np.max(np.array(raw.shape)*native))/270)
    coarse=ndi.zoom(raw,native/sample,order=0,prefilter=False,grid_mode=True,mode="grid-constant")>0
    if not coarse.any():
        return None
    spacing=np.asarray(raw.shape)*native/np.asarray(coarse.shape)
    labels,n=ndi.label(coarse)
    counts=np.bincount(labels.ravel())[1:]
    purity=counts.max()/counts.sum()
    if not n or purity<.97:
        return None
    main=(labels==counts.argmax()+1)
    field=ndi.gaussian_filter(np.pad(main,4).astype(np.float32),.75)
    verts,faces,_,_=marching_cubes(field,.43,spacing=spacing/1000,allow_degenerate=False)
    verts=verts.astype(np.float64)
    verts-=verts.mean(axis=0)
    _,basis=np.linalg.eigh(np.cov(verts.T))
    basis=basis[:,::-1]
    if np.linalg.det(basis)<0:
        basis[:,2]*=-1
    verts=verts@basis
    a,b,c=verts[faces].transpose(1,0,2)
    area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()
    volume=abs(np.einsum("ij,ij->",a,np.cross(b,c)))/6
    ratio=area/np.cbrt(36*np.pi*volume**2)
    if not np.isfinite(ratio) or ratio<1-1e-5:
        return None
    return verts,faces,ratio,purity,sample


def metric(record):
    row=SimpleNamespace(**record)
    try:
        result=geometry(row)
    except (OSError,ValueError):
        return None
    if result is None:
        return None
    return row.record_id,*result[2:]


def export_candidate(task):
    record, key, directory, reuse = task
    row=SimpleNamespace(**record)
    if reuse:
        old_dir, old_item = reuse
        shutil.copytree(old_dir,directory,copy_function=os.link)
        width,height,sections,nm,z=(old_item[name] for name in
                                      ("width","height","sections","nm_per_px","center_z"))
    else:
        directory.mkdir(parents=True)
        verts,faces,*_=geometry(row)
        export_mesh(directory,verts,faces)
        width,height,sections,nm=export_slices(directory,row)
        raw=np.load(row.mask_path,mmap_mode="r")
        z=max(range(len(raw)),key=lambda i:np.count_nonzero(raw[i]))
    return dict(key=key,record_id=row.record_id,body_id=row.body_id,cell_type=row.cell_type,
                compartment=row.compartment,grid_row=int(row.grid_row),grid_col=int(row.grid_col),
                volume_nm3=int(row.volume_nm3),mask_volume_nm3=int(row.volume_nm3),
                volume_band=row.volume_band,surface_complexity=row.surface_complexity,
                within_bin_rank=int(row.within_bin_rank),center_z=int(z),
                sections=int(sections),width=int(width),height=int(height),nm_per_px=float(nm))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--reuse",type=Path,help="Reuse unchanged previews from a previous export")
    args=parser.parse_args()
    index=args.dataset/"instance_map.csv"
    meta=args.dataset/"metadata/instances.csv"
    rows=table(index)
    rows=rows.loc[rows.voxel_size_xyz_nm.eq("8,8,30")&rows.array_axis_order.eq("ZYX")].copy()
    rows["volume_nm3"]=rows.voxel_count*np.prod(SCALE)
    annot=table(meta)[KEYS+["compartment"]]
    rows=rows.merge(annot,on=KEYS,how="left",validate="one_to_one")
    rows["compartment"]=rows.compartment.fillna("未标注")
    limits=rows.volume_nm3.quantile(BANDS).to_numpy()
    rng=np.random.default_rng(20261129)
    sample=[]
    for k,label in enumerate(LABELS):
        hi=lambda x: x.le(limits[k+1]) if k==len(LABELS)-1 else x.lt(limits[k+1])
        band=rows.loc[rows.volume_nm3.ge(limits[k])&hi(rows.volume_nm3)].copy()
        top=band.nlargest(18,"volume_nm3")
        pool=band.loc[~band.record_id.isin(top.record_id)]
        band=pd.concat([top,pool.sample(n=min(18,len(pool)),random_state=rng)])
        sample.append(band.assign(volume_band=label,grid_row=len(LABELS)-k))
    candidates=pd.concat(sample,ignore_index=True)
    keys=["record_id","em_path","mask_path"]
    with ProcessPoolExecutor(max_workers=4) as executor:
        measured=list(executor.map(metric,candidates[keys].to_dict("records")))
    scores=pd.DataFrame([x for x in measured if x is not None],
                        columns=["record_id","surface_complexity","largest_component","mesh_sample_nm"])
    pool=candidates.merge(scores,on="record_id",validate="one_to_one")
    pool["grid_col"]=pool.groupby("grid_row").surface_complexity.transform(
        lambda x:pd.qcut(x,COLS,labels=False)+1)
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("fish2_mito_overview_review.html"),args.out/"index.html")
    cached={}
    if args.reuse:
        old=table(args.reuse/"candidates.csv")
        cached={rec["record_id"]:rec for rec in old.to_dict("records")}
    tasks=[]
    for (r,c),group in pool.groupby(["grid_row","grid_col"],sort=True):
        ranked=group.sort_values(["volume_nm3","record_id"],ascending=[False,True]).drop_duplicates("body_id")
        for rank,record in enumerate(ranked.head(PER_CELL).to_dict("records"),1):
            key=f"L{len(tasks)+1:03d}"
            directory=args.out/"assets"/key
            previous=cached.get(record["record_id"])
            reuse=(args.reuse/"assets"/previous["key"],previous) if previous else None
            tasks.append((dict(record,within_bin_rank=rank),key,directory,reuse))
    print(f"{len(tasks)} candidates across {len(LABELS)*COLS} cells; {sum(bool(t[3]) for t in tasks)} reused previews",flush=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        items=list(executor.map(export_candidate,tasks))
    assert len({(row["grid_row"],row["grid_col"]) for row in items})==len(LABELS)*COLS
    pd.DataFrame(items).to_csv(args.out/"candidates.csv",index=False)
    config=dict(key="fish2-mito-overview-upper-tail-grid3x8-20261129",columns=COLS,
                subtitle="大体积补选 · 完整前三行（3 × 8）",
                axisHint="从上到下为前 0.1%、P99–P99.9、P95–P99。每行从 1 到 8 列，外形复杂度依次增加。",
                filename="fish2_large_mito_3x8_selected.csv")
    (args.out/"data.js").write_text("window.REVIEW_CONFIG = "+json.dumps(config)+";\n"
                                   +"window.CANDIDATES = "+json.dumps(items)+";\n")
    dump(args.out/"run.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        arguments=vars(args),inputs={str(p):sha(p) for p in (index,meta)},population=len(rows),
        volume_quantiles=BANDS,volume_limits_nm3=limits.tolist(),sampled=len(candidates),
        retained_after_coarse_component_screen=len(pool),selected=len(items),
        note="Sizing uses native mask voxel counts. Complexity uses an adaptive-resolution visual surface to sort within volume band only."))
    print(pd.DataFrame(items).groupby("volume_band").volume_nm3.agg(["size","min","max"]).to_string())


if __name__=="__main__":
    main()
