"""Compare UMAP layouts at the distinct membership-set level using the existing atlas."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist
from umap import UMAP

atlas, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
df = pd.read_csv(atlas / "atlas.csv")
m = np.sort(np.load(atlas / "members.npy"),axis=1)
_, first, inv, count = np.unique(m,axis=0,return_index=True,return_inverse=True,return_counts=True)
g = np.load(atlas / "group_mean.npy")
assert np.array_equal(g,g[first][inv])
old = df[["x","y"]].to_numpy()
spreads = [pdist(old[ii]).max() for ii in pd.Series(np.arange(len(df))).groupby(inv).indices.values() if len(ii)>1]
def pcs(x): return PCA(50,svd_solver="randomized",random_state=20261125).fit_transform(x)
# Freeze the original PCA basis to isolate the change in UMAP sampling.
umap_input = pcs(normalize(g))[first]
spectral_input = normalize(pcs(g))[first]
ref = NearestNeighbors(n_neighbors=16,metric="euclidean").fit(spectral_input).kneighbors(spectral_input,return_distance=False)
def recall(y):
    near=NearestNeighbors(n_neighbors=16).fit(y).kneighbors(y,return_distance=False)
    return np.mean([len((set(a)-{i}) & (set(b)-{i}))/15 for i,(a,b) in enumerate(zip(ref,near))])
layouts={"Original":old}
metrics={"Original":recall(old[first])}
for name,x in [("Unique groups",umap_input),("Unique groups · spectral PCs",spectral_input)]:
    xy=UMAP(n_neighbors=30,min_dist=.1,metric="cosine",random_state=20261120,n_jobs=1).fit_transform(x)
    layouts[name]=xy[inv]
    metrics[name]=recall(xy)
winner=max(list(layouts)[1:],key=metrics.get)
print('original duplicate-set max spread median/p90',np.percentile(spreads,[50,90]),flush=True)
print(metrics,winner,flush=True)
pd.Series(metrics,name="mean_spectral_15NN_recall").to_csv(out/"neighbor_recall.csv")
colors=[*plt.get_cmap("tab20").colors,*plt.get_cmap("tab20b").colors,*plt.get_cmap("tab20c").colors]
palette=np.array(colors)
plt.rcParams["pdf.fonttype"]=42
def scatter(ax,xy,index,colors,size=1):
    ax.scatter(*xy[index].T,c=colors,s=size,alpha=.65,lw=0,rasterized=True)
    ax.set_aspect("equal");ax.axis("off")
def save(fig,name):
    for ext in ["pdf","png"]: fig.savefig(out/f"{name}.{ext}",bbox_inches="tight",dpi=180)
    plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,(name,pts) in zip(axes,layouts.items()):
    scatter(ax,pts,first,palette[df.cluster.to_numpy()[first]-1],1.2)
    ax.set_title(name,fontsize=12)
save(fig,"layouts")
xy=layouts[winner]
df["x"],df["y"]=xy.T;df["distinct_group"]=inv;df.to_csv(out/"atlas.csv",index=False)
rng=np.random.default_rng(173);idx=rng.permutation(first)
types=["unlabeled",*sorted(set(df.cell_type)-{"unlabeled"})]
col=dict(zip(types,["#ccd0d2",*colors]))
for name,cc in [("cluster",palette[df.cluster.values[idx]-1]),("cell_type",[col[t] for t in df.cell_type.values[idx]])]:
    fig,ax=plt.subplots(figsize=(6,6));scatter(ax,xy,idx,cc,1.8);save(fig,name)
eligible=pd.read_csv(atlas/"atlas_oof_groups.csv.gz")
for name in ["top_contribution","top_true_probability"]:
    top=pd.read_csv(atlas/f"{name}.csv").drop(columns=["x","y"]).merge(df[["record_id","x","y"]],on="record_id",validate="one_to_one")
    top.to_csv(out/f"{name}.csv",index=False)
    fig,axes=plt.subplots(2,5,figsize=(14,6),layout="constrained")
    for t,ax in zip(sorted(top.cell_type.unique()),axes.flat):
        scatter(ax,xy,idx,"#d8dbdc",1)
        q=df[df.record_id.isin(eligible.loc[eligible.cell_type==t,"record_id"])]
        ax.scatter(q.x,q.y,s=2,color="#2d8487",lw=0,rasterized=True,alpha=.7)
        sel=top[top.cell_type==t];ax.scatter(sel.x,sel.y,s=36,color="#c24c28",edgecolor="white",lw=.5)
        ax.set_title(t)
    save(fig,name)
