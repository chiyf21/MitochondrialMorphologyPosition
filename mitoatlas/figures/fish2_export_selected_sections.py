"""Draw consistent figure panels for the slices picked in the FISH2 review page."""
import argparse
import ast
from pathlib import Path
import subprocess

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion
from PIL import Image, ImageDraw, ImageFont

from fish2_downstream.common import dump, sha, table

SCALE_NM=250
TILE=640
FONT=ImageFont.truetype(str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans-Bold.ttf"),44)


def panel(root,row):
    folder=root/"assets"/row.key
    with Image.open(folder/f"z{row.global_z}.webp") as em, Image.open(folder/f"m{row.global_z}.png") as mask:
        if em.size!=mask.size or em.size!=(row.width,row.width):
            raise ValueError(f"Wrong source image dimensions for {row.key}")
        alpha=mask.getchannel("A")
        bounds=alpha.getbbox()
        if bounds is None:
            raise ValueError(f"Missing outline for {row.key}")
        x0,y0,x1,y1=bounds
        window=row.width
        if window<=200:
            # Tighten small views while keeping the entire contour and surrounding tissue.
            window=min(window,max(128,round(.84*window),max(x1-x0,y1-y0)+36))
        x=max(0,min(row.width-window,(x0+x1-window)//2)) if window<row.width else 0
        y=max(0,min(row.width-window,(y0+y1-window)//2)) if window<row.width else 0
        box=(x,y,x+window,y+window)
        if not (x<=x0<x1<=x+window and y<=y0<y1<=y+window):
            raise ValueError(f"The crop would cut the contour for {row.key}")
        out=em.crop(box).convert("RGBA").resize((TILE,TILE),Image.Resampling.BICUBIC)
        alpha=alpha.crop(box).resize((TILE,TILE),Image.Resampling.LANCZOS)
        # Normalize the outline width in output pixels across the adaptive fields.
        opacity=np.asarray(alpha)
        filled=opacity>95
        thin=binary_erosion(filled,iterations=max(1,round(TILE/window)-1))
        if not thin.any():
            thin=filled
        stroke=Image.fromarray((binary_dilation(thin,iterations=3)*255).astype("uint8"))
        color=Image.new("RGBA",(TILE,TILE),"#5CE1D2")
        color.putalpha(stroke)
        out.alpha_composite(color)
    label=f"{SCALE_NM} nm"
    length=SCALE_NM/(8*window)*TILE
    width=max(length,FONT.getlength(label))+30
    x1,y1=TILE-12,TILE-12
    draw=ImageDraw.Draw(out)
    draw.rectangle((x1-width,y1-85,x1,y1),fill=(0,0,0,255))
    draw.text((x1-width/2,y1-79),label,anchor="mt",font=FONT,fill="white")
    draw.line((x1-(width+length)/2,y1-13,x1-(width-length)/2,y1-13),fill="white",width=10)
    return out.convert("RGB"),window


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("selected","review","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    source=args.review/"sections.csv"
    chosen=table(args.selected)
    metadata=table(source)
    identity=["key","record_id","segment","display_step","volume_um3","x0","y0","width"]
    rows=chosen[identity+["global_z"]].merge(metadata[identity+["frames"]],on=identity,validate="one_to_one")
    if len(rows)!=len(chosen) or rows.empty or not rows.key.is_unique:
        raise ValueError("Some chosen slices do not match the review data")
    if not all(r.global_z in ast.literal_eval(r.frames) for r in rows.itertuples(index=False)):
        raise ValueError("A selected section is outside its available native planes")
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"panels").mkdir()
    columns=5
    nrows=(len(rows)+columns-1)//columns
    fig,axes=plt.subplots(nrows,columns,figsize=(10.5,2.13*nrows),squeeze=False)
    fig.subplots_adjust(left=.04,right=.96,bottom=.028,top=.974,wspace=.12,hspace=.29)
    for ax in axes.ravel():
        ax.set_axis_off()
    exports=[]
    for ax,row in zip(axes.ravel(),rows.itertuples(index=False)):
        path=f"panels/{row.key}_Z{row.global_z}.png"
        rendered,window=panel(args.review,row)
        rendered.save(args.out/path)
        ax.imshow(rendered)
        ax.set_title(f"{row.key}  ·  Z {row.global_z}",fontsize=8,pad=4)
        exports.append(dict(key=row.key,record_id=row.record_id,segment=row.segment,display_step=row.display_step,
                            global_z=row.global_z,field_width_um=window*.008,scale_nm=SCALE_NM,image=path))
    plt.rcParams["pdf.fonttype"]=42
    fig.savefig(args.out/"FISH2_selected_EM_sections.pdf",dpi=300)
    fig.savefig(args.out/"FISH2_selected_EM_sections.png",dpi=220)
    plt.close(fig)
    pd.DataFrame(exports).to_csv(args.out/"exported_sections.csv",index=False)
    dump(args.out/"run.json",dict(arguments=vars(args),source_hashes={str(p):sha(p) for p in (args.selected,source)},
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),panels=len(exports),
        scale_bar_nm=SCALE_NM,display="Same panel dimensions and intensity window, with adaptive crop for small fields."))


if __name__=="__main__":
    main()
