"""Plot exact frozen task groups in neurons shared with the Full326 Fig3 cohort."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from umap import UMAP
from final import group_operators

data, output = map(Path, sys.argv[1:])
base = data/"gc34_k6_mean_lr_baseline_20261203"
f = pd.read_csv(base/"cohort.csv")
x = np.load(base/"instance_features.npy",mmap_mode="r")
old = pd.read_csv(data/"exports/full326_vicreg25_25_1_e043_embeddings_20261119_01/full326_QC_noC1/instance_map.csv")
rows = np.flatnonzero(f.body_id.isin(old.body_id))
eligible_ids=set(old.record_id)
assert len(old)==27108 and old.body_id.nunique()==326
plt.rcParams["pdf.fonttype"]=42
palette=[*plt.get_cmap("tab20").colors,*plt.get_cmap("tab20b").colors]
def save(fig,name):
    for ext in ("pdf","png"):fig.savefig(folder/f"{name}.{ext}",bbox_inches="tight",dpi=180)
    plt.close(fig)
def panel(key):
    fig,ax=plt.subplots(figsize=(6.2,6))
    levels=sorted(tab[key].unique())
    points=tab.iloc[first].sample(frac=1,random_state=173)
    colors=dict(zip(levels,palette))
    ax.scatter(points.x,points.y,c=[colors[v] for v in points[key]],s=3,lw=0,alpha=.75,rasterized=True)
    ax.set_aspect("equal");ax.axis("off");save(fig,key)
    fig=plt.figure(figsize=(3,3))
    handles=[Line2D([],[],marker="o",ls="",color=colors[v],label=str(v)) for v in levels]
    fig.legend(handles=handles,ncol=2,frameon=False,loc="center")
    fig.savefig(folder/f"{key}_legend.pdf",bbox_inches="tight");plt.close(fig)
def facets(key):
    pool=tab[tab.scored_neuron]
    top=pool.sort_values([key,"record_id"],ascending=[False,True]).drop_duplicates(["cell_type","body_id"]).groupby("cell_type").head(10)
    top.to_csv(folder/f"top_{key}.csv",index=False)
    fig,axs=plt.subplots(2,5,figsize=(14,6),layout="constrained")
    for name,ax in zip(sorted(tab.cell_type.unique()),axs.flat):
        pts=tab.iloc[first];ax.scatter(pts.x,pts.y,c="#d2d6d8",s=2,lw=0,rasterized=True)
        q=pool[pool.cell_type==name].drop_duplicates("membership_set")
        ax.scatter(q.x,q.y,c="#247c81",s=4,lw=0,rasterized=True)
        t=top[top.cell_type==name];ax.scatter(t.x,t.y,c="#d04a21",s=33,edgecolor="white",lw=.5)
        ax.axis("off");ax.set_aspect("equal");ax.set_title(f"{name}  ({len(t)})")
    save(fig,"top_"+key)
for task in ["R1","R2"]:
    folder=output/task;folder.mkdir(parents=True,exist_ok=True)
    if task=="R1": m=np.load(base/"groups.npz")["rows"]
    else:m=np.load(data/"gc34_joint_task_k6_weights_20261203_01/members.npy")
    w,_,_=group_operators(m,f)
    features=np.asarray(w@x,dtype=np.float32)
    if task=="R1":
        valid=m>=0;idx=m.clip(min=0)
        freq=np.bincount(m[valid],minlength=len(f))[idx].astype(float)
        weights=valid*freq**-.5;weights/=weights.sum(axis=1,keepdims=True)
        for a in range(0,len(m),128):
            sl=slice(a,a+128);features[sl]=(x[idx[sl]]*weights[sl,:,None]).sum(1)
    members=m[rows]
    _,first,inv=np.unique(np.sort(members,axis=1),axis=0,return_index=True,return_inverse=True)
    np.testing.assert_allclose(features[rows],features[rows[first]][inv],atol=1e-6)
    g=features[rows[first]]
    z=normalize(PCA(50,svd_solver="randomized",random_state=20261125).fit_transform(g))
    xy=UMAP(n_neighbors=30,min_dist=.1,metric="cosine",random_state=20261120,n_jobs=1).fit_transform(z)
    ds,ix=NearestNeighbors(n_neighbors=31).fit(z).kneighbors(z)
    take=np.array([np.flatnonzero(r!=i)[:30] for i,r in enumerate(ix)])
    ds=np.take_along_axis(ds,take,axis=1);ix=np.take_along_axis(ix,take,axis=1)
    sigma=np.maximum(ds[:,6],1e-8)
    aff=csr_matrix((np.exp(-ds**2/(sigma[:,None]*sigma[ix])).ravel(),(np.repeat(np.arange(len(g)),30),ix.ravel())),shape=(len(g),len(g)))
    aff=aff.maximum(aff.T);norm=diags(np.asarray(aff.sum(1)).ravel()**-.5)
    val,vec=eigsh(norm@aff@norm,k=24,which="LA",tol=1e-6,v0=np.random.default_rng(25).normal(size=len(g)))
    labels=KMeans(24,n_init=20,random_state=20261125).fit_predict(normalize(vec[:,np.argsort(val)[::-1]]))+1
    tab=f.iloc[rows][["record_id","cell_type","body_id","compartment","fold"]].copy().reset_index(drop=True)
    tab["center_in_original_qc"]=tab.record_id.isin(eligible_ids)
    tab["member_ids"]=["|".join(f.record_id.values[r[r>=0]]) for r in members]
    tab["cluster"]=labels[inv];tab["membership_set"]=inv;tab["x"],tab["y"]=xy[inv].T
    if task=="R1":
        scores=pd.read_csv(data/"fig3_full326_group_mean_atlas_20261203/frozen_group_scores.csv.gz").set_index("record_id").loc[tab.record_id]
        assert np.array_equal(tab.fold,scores.fold) and np.array_equal(tab.body_id,scores.body_id)
        for key in ["scored_neuron","true_probability","contribution"]:tab[key]=scores[key].values
        facets("true_probability");facets("contribution")
    else:
        scores=pd.read_csv(data/"gc34_fig3_member_both_k6_final_20261203_01/compartment_mito_oof.csv").set_index("record_id").loc[tab.record_id]
        assert np.array_equal(tab.fold,scores.fold) and np.array_equal(tab.compartment,scores.truth)
        tab["coverage_vote_prediction"]=scores.prediction.values
    for key in ("cluster","cell_type","compartment"):panel(key)
    tab.to_csv(folder/"atlas.csv.gz",index=False)
    print(task,len(tab),tab.body_id.nunique(),len(g),tab.center_in_original_qc.sum(),flush=True)
