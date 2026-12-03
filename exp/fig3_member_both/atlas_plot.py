"""UMAP and fixed-K spectral clustering of arithmetic group means; all original Fig3 centers."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import eigsh
from umap import UMAP
from threadpoolctl import threadpool_limits

data,out=map(Path,sys.argv[1:])
base=data/'exports/full326_vicreg25_25_1_e043_embeddings_20261119_01/full326_QC_noC1'
f=pd.read_csv(base/'instance_map.csv').sort_values('embedding_row').reset_index(drop=True)
m=np.load(out/'members.npy')
x=np.load(base/'concat.npy',mmap_mode='r')
g=np.empty_like(x)
for start in range(0,len(m),128):
    a=m[start:start+128]; v=a>=0
    g[start:start+len(a)]=(x[a.clip(min=0)]*v[:,:,None]).sum(1,dtype=float)/v.sum(1)[:,None]
np.save(out/'group_mean.npy',g)
with threadpool_limits(4):
    def pc(z): return PCA(50,svd_solver='randomized',random_state=20261125).fit_transform(z)
    z=normalize(pc(g))
    dist,idx=NearestNeighbors(n_neighbors=31).fit(z).kneighbors(z)
    keep=np.array([np.flatnonzero(row!=i)[:30] for i,row in enumerate(idx)])
    dist=np.take_along_axis(dist,keep,axis=1);idx=np.take_along_axis(idx,keep,axis=1)
    sigma=np.maximum(dist[:,6],1e-8)
    adj=csr_matrix((np.exp(-dist**2/(sigma[:,None]*sigma[idx])).ravel(),(np.repeat(np.arange(len(g)),30),idx.ravel())),shape=(len(g),len(g)))
    adj=adj.maximum(adj.T); norm=diags(1/np.sqrt(np.asarray(adj.sum(1)).ravel()))
    vals,vec=eigsh(norm@adj@norm,k=24,which='LA',tol=1e-6,v0=np.random.default_rng(25).normal(size=len(g)))
    labels=KMeans(24,n_init=20,random_state=20261125).fit_predict(normalize(vec[:,np.argsort(vals)[::-1]]))+1
    uv=UMAP(n_neighbors=30,min_dist=.1,metric='cosine',random_state=20261120,n_jobs=1).fit_transform(pc(normalize(g)))
f=f[['record_id','body_id','cell_type','embedding_row']].copy()
f['size']=(m>=0).sum(1);f['cluster']=labels;f['x'],f['y']=uv.T
f.to_csv(out/'atlas.csv',index=False)
pd.crosstab(f.cell_type,f.cluster).to_csv(out/'celltype_cluster_counts.csv')
def panel(col,levels,colors):
    fig,ax=plt.subplots(figsize=(6,6));ax.set_aspect('equal');ax.axis('off')
    handles=[]
    for name,color in zip(levels,colors):
        q=f[f[col]==name]
        ax.scatter(q.x,q.y,color=color,s=2,alpha=.67,lw=0,rasterized=True)
        handles.append(Line2D([],[],marker='o',ls='',color=color,label=str(name),ms=5))
    for ext in ('png','pdf'):fig.savefig(out/f'{col}.{ext}',bbox_inches='tight',dpi=200)
    plt.close(fig)
    fig=plt.figure(figsize=(5,6))
    fig.legend(handles=handles,loc='center',ncol=3,frameon=False)
    fig.savefig(out/f'{col}_legend.pdf',bbox_inches='tight');plt.close(fig)
plt.rcParams['pdf.fonttype']=42
colors=[*plt.get_cmap('tab20').colors,*plt.get_cmap('tab20b').colors,*plt.get_cmap('tab20c').colors]
panel('cluster',range(1,25),colors)
types=['unlabeled',*sorted(set(f.cell_type)-{'unlabeled'})]
panel('cell_type',types,['#cbced1',*colors])
