"""Export native wide-field FISH2 sections and registered outlines for offline review."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from threading import local

from cloudvolume import CloudVolume
import numpy as np
from PIL import Image,ImageDraw
import pandas as pd

from fish2_downstream.common import dump,sha,table
from .e02_export_em_context import outline
from .fish2_mito_overview import KEYS

CACHE=local()


def export(job):
    output,source,row=job
    if not hasattr(CACHE,"volume"):
        CACHE.volume=CloudVolume(source,mip=0,parallel=1,progress=False,fill_missing=False)
        if tuple(CACHE.volume.resolution)!=(8,8,30):
            raise ValueError("Unexpected native EM resolution")
    mask=np.load(row.mask_path,mmap_mode="r")!=0
    old=np.load(row.em_path,mmap_mode="r")
    x0,y0,z0,x1,y1,z1=json.loads(row.bbox_xyz)
    if mask.shape!=old.shape or mask.shape!=(z1-z0,y1-y0,x1-x0):
        raise ValueError(f"BBox shape mismatch for {row.key}")
    area=mask.sum(axis=(1,2))
    peak=int(area.argmax())
    start=max(0,peak-4)
    stop=min(len(mask),peak+5)
    # Frame the union of the nearby visible masks, with contextual padding.
    ys,xs=np.nonzero(mask[start:stop].any(axis=0))
    span=int(max(np.ptp(xs),np.ptp(ys)))+1
    field=min(max(512,max(x1-x0,y1-y0)+192),max(160,int(np.ceil(1.65*span+55))))
    x=x0+(int(xs.min()+xs.max())+1-field)//2
    y=y0+(int(ys.min()+ys.max())+1-field)//2
    scale_nm=250 if field<220 else 500 if field<460 else 1000
    data=np.asarray(CACHE.volume[x:x+field,y:y+field,z0+start:z0+stop])[...,0].transpose(2,1,0)
    if data.shape!=(stop-start,field,field):
        raise ValueError(f"Incomplete native view for {row.key}: {data.shape}")
    frames=[]
    for i,plane in enumerate(data,start):
        seg=mask[i]
        if not seg.any() or np.all(plane==1):
            continue
        py,px=np.nonzero(seg)
        fy,fx=py+y0-y,px+x0-x
        if fy.min()<0 or fx.min()<0 or fy.max()>=field or fx.max()>=field:
            raise ValueError(f"Adaptive crop clipped the mask for {row.key}")
        if not np.array_equal(plane[fy,fx],old[i][py,px]):
            raise ValueError(f"Raw data does not align with instance {row.key}, global Z {z0+i}")
        frames.append(i)
    if not frames:
        raise ValueError(f"No usable planes for {row.key}")
    low,high=np.quantile(data[::2,::4,::4],[.01,.99])
    folder=output/"assets"/row.key
    folder.mkdir(parents=True,exist_ok=True)
    for i in frames:
        plane=data[i-start]
        gray=np.rint(np.clip((plane.astype(float)-low)/max(1,high-low),0,1)*255).astype("uint8")
        Image.fromarray(gray).save(folder/f"z{z0+i}.webp",quality=93)
        contours=Image.new("RGBA",(field,field))
        draw=ImageDraw.Draw(contours)
        for path in outline(mask[i]):
            draw.line([(u+x0-x,v+y0-y) for u,v in path], fill="#5CE1D2",width=2)
        contours.save(folder/f"m{z0+i}.png",optimize=True)
    best=max(frames,key=lambda i:area[i])
    return dict(key=row.key,record_id=row.record_id,segment=row.segment,display_step=row.display_step,
        volume_um3=row.volume_um3,width=field,x0=x,y0=y,scale_nm=scale_nm,reference_z=z0+best,
        frames=[z0+i for i in frames],matched_inside_mask=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("selection","dataset","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--source",required=True)
    args=parser.parse_args()
    idx=args.dataset/"instance_map.csv"
    picks=table(args.selection)
    rows=picks.merge(table(idx)[["record_id","bbox_xyz","em_path","mask_path","array_axis_order","voxel_size_xyz_nm"]],
                    on="record_id",validate="one_to_one")
    if (len(rows)!=len(picks) or not rows.key.is_unique or not rows.array_axis_order.eq("ZYX").all()
            or not rows.voxel_size_xyz_nm.eq("8,8,30").all()):
        raise ValueError("Selection and native geometry do not align")
    args.output.mkdir(parents=True,exist_ok=False)
    jobs=[(args.output,args.source,row) for row in rows.itertuples(index=False)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        results=list(pool.map(export,jobs))
    shutil.copyfile(Path(__file__).with_suffix(".html"),args.output/"index.html")
    (args.output/"data.js").write_text("window.SECTIONS = "+json.dumps(results,ensure_ascii=True)+";\n")
    pd.DataFrame(results).to_csv(args.output/"sections.csv",index=False)
    dump(args.output/"run.json",dict(arguments=vars(args),instances=len(results),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         input_hashes={str(p):sha(p) for p in (args.selection,idx)},voxel_size_nm=[8,8,30]))
    print(f"Exported {len(results)} registered wide-field views.",flush=True)


if __name__=="__main__":
    main()
