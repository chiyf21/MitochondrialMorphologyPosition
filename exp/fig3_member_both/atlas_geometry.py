"""Make a geometry-only skeleton group for each center in the original Fig3 atlas."""
import sys, json
from pathlib import Path
from io import StringIO
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import center_of_mass

data, out = map(Path, sys.argv[1:])
qc = data / 'exports/full326_vicreg25_25_1_e043_embeddings_20261119_01/full326_QC_noC1'
arc = Path(json.loads((data/'gc34_r1_cap6_skeleton_random_20261203_v2/manifest.json').read_text())['archive'])
sys.path.insert(0,str(arc/'code'))
from path_geometry import project_and_dist

frame = pd.read_csv(qc/'instance_map.csv').sort_values('embedding_row').reset_index(drop=True)
index = pd.read_csv(qc/'neuron_index.csv').set_index('body_id')
assert frame.record_id.is_unique and np.array_equal(frame.embedding_row,np.arange(len(frame)))

def one(body):
    rows = frame[frame.body_id==body]
    cache = out/'geometry'/f'{body}.npz'
    if cache.exists(): return
    centers=[]
    for r in rows.itertuples():
        mask=np.load(r.mask_path,mmap_mode='r')
        local=np.asarray(center_of_mass(mask!=0))[::-1]
        centers.append((local+np.array(json.loads(r.bbox_xyz)[:3])+.5)*[8,8,30])
    swc=np.loadtxt(index.loc[body,'skeleton_path'])
    scales=np.array([[1,1,1],[16,16,15]])
    errs=[np.median(cKDTree(swc[:,2:5]*s).query(centers)[0]) for s in scales]
    swc[:,2:5]*=scales[np.argmin(errs)]
    buf=StringIO(); np.savetxt(buf,swc); buf.seek(0)
    dist,error,*_=project_and_dist(np.array(centers),buf)
    assert np.isfinite(error).all()
    members=np.full((len(rows),6),-1)
    for i in range(len(rows)):
        sel=[i]
        for j in np.argsort(dist[i],kind='stable'):
            if len(sel)==6 or dist[i,j]>=80000:break
            if j!=i and np.all(dist[j,sel]<80000): sel.append(j)
        members[i,:len(sel)]=rows.index.to_numpy()[sel]
    np.savez(cache,rows=rows.index,members=members,error_nm=error,scale=scales[np.argmin(errs)])

if __name__=='__main__':
    (out/'geometry').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(12) as pool: list(pool.map(one,frame.body_id.unique()))
    members=np.full((len(frame),6),-1)
    for body in frame.body_id.unique():
        z=np.load(out/'geometry'/f'{body}.npz')
        members[z['rows']]=z['members']
    np.testing.assert_array_equal(members[:,0],frame.embedding_row)
    np.save(out/'members.npy',members)
