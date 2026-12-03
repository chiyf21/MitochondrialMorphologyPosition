"""Trace true-class probability and additive OOF margin contribution onto exact atlas groups."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(data/'gc34_factor_replay_20261203_01'))
import study as s
ref=pd.read_csv(data/'gc34_k6_train_weights_20261203_01/neuron_predictions.csv').set_index('body_id')
m=s.m; ids=m.clip(min=0);freq=np.bincount(m[m>=0],minlength=s.n)[ids]
w=(m>=0)*freq.astype(float)**-.5;w/=w.sum(1,keepdims=True)
features=np.empty_like(s.U)
for j in range(0,s.n,128):
    sl=slice(j,j+128)
    features[sl]=(s.X[ids[sl]]*w[sl,:,None]).sum(1)
raw=np.full((s.n,len(s.classes)),np.nan)
for fold in range(5):
    for side in s.scopes:
        train,_,test=s.split(fold,side)
        raw[test]=s.score(s.fit(features,train),s.X,test)
score,nov=s.memberscore(raw,m,-.5)
body=s.bodies(np.arange(s.n),score,np.sqrt(nov))
np.testing.assert_array_equal(s.classes[body.loc[ref.index].values.argmax(1)],ref.member_both)
# Contrast the true class with the strongest alternative in the neuron's final prediction.
rival=body.loc[s.body].to_numpy().copy(); rival[np.arange(s.n),s.y]=-np.inf
other=rival.argmax(1)
q=pd.Series(np.sqrt(nov))
mass=q/q.groupby([s.body,s.comp]).transform('mean')/q.groupby(s.body).transform('size')
result=s.df[['record_id','body_id','cell_type','compartment','fold']].copy()
result['true_probability']=softmax(score,axis=1)[np.arange(s.n),s.y]
result['rival']=s.classes[other]
result['contribution']=mass*(score[np.arange(s.n),s.y]-score[np.arange(s.n),other])
expected=(body.loc[s.body].values[np.arange(s.n),s.y]-body.loc[s.body].values[np.arange(s.n),other])
np.testing.assert_allclose(result.groupby('body_id').contribution.transform('sum'),expected,atol=1e-8)
atlas=pd.read_csv(out/'atlas.csv')
a=np.load(out/'members.npy')
lookup=pd.Series(atlas.index,index=atlas.record_id)
rows=lookup.reindex(result.record_id).fillna(-1).to_numpy(dtype=int)
mapped=np.full_like(m,-1);mapped[m>=0]=rows[m[m>=0]]
matches=(rows>=0)&np.all(np.sort(mapped,axis=1)==np.sort(a[rows.clip(min=0)],axis=1),axis=1)&np.all((m<0)|(mapped>=0),axis=1)
result['center_in_atlas']=rows>=0
result['exact_membership']=matches
result['scored_neuron']=result.body_id.isin(ref.index)
result.to_csv(out/'frozen_group_scores.csv.gz',index=False)
eligible=result[matches & result.scored_neuron].merge(atlas[['record_id','cluster','x','y']],on='record_id',validate='one_to_one')
eligible.to_csv(out/'atlas_oof_groups.csv.gz',index=False)
for key in ['true_probability','contribution']:
    selected=(eligible.sort_values([key,'record_id'],ascending=[False,True])
              .drop_duplicates(['cell_type','body_id']).groupby('cell_type',sort=False).head(10))
    selected.to_csv(out/f'top_{key}.csv',index=False)
    fig,axes=plt.subplots(2,5,figsize=(14,6),layout='constrained')
    for ax,t in zip(axes.flat,s.classes):
        tt=eligible[eligible.cell_type==t];top=selected[selected.cell_type==t]
        ax.scatter(atlas.x,atlas.y,color='#d4d8d9',s=.8,rasterized=True,lw=0)
        ax.scatter(tt.x,tt.y,color='#40828d',s=2,rasterized=True,lw=0,alpha=.65)
        ax.scatter(top.x,top.y,color='#cb491f',edgecolor='white',lw=.45,s=31)
        ax.set_title(f'{t}  ·  {len(top)}');ax.axis('off');ax.set_aspect('equal')
    fig.suptitle(('Highest held-out true-class probability' if key=='true_probability' else 'Largest contribution to neuron classification margin')+'   |   One group per neuron',fontsize=15)
    for ext in ['pdf','png']:fig.savefig(out/f'top_{key}.{ext}',dpi=180)
    plt.close(fig)
print('eligible',len(eligible),eligible.body_id.nunique(),eligible.groupby('cell_type').size().to_dict())
