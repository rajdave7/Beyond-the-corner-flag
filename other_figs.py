
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.model_selection import GroupShuffleSplit

p=argparse.ArgumentParser()
p.add_argument('csv')
p.add_argument('--out',type=Path,default=Path('figures'))
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(a.csv).dropna(subset=['x0','y0','x1','y1']).copy()
y=np.where(d.y0>40,80-d.y1,d.y1)
short=np.hypot(d.x1-d.x0,d.y1-d.y0)<15
d['zone']=np.where(short,'Short',np.select([d.x1<=102,d.x1<=114],['edge','mid'],'6yd').astype(object)+'-'+np.select([y<=30,y<=50],['near','central'],'far').astype(object))
d['delivery']=np.where(short,'Short',d.technique.fillna('Unspecified'))
d['shot']=d.n_shots.gt(0)
rng=np.random.default_rng(72)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.labelcolor':'#273741','text.color':'#223640','axes.titlelocation':'left'})
teal='#08796f'; blue='#364f84'
records=[]
def difference(frame,mask1,mask2,col,label):
    g=[]
    for mask in [mask1,mask2]:
        part=frame[mask].groupby('match_id')[col].agg(['sum','size'])
        g.append(part)
    both=pd.concat(g,axis=1).fillna(0).to_numpy()
    sums=both.sum(axis=0)
    obs=100*(sums[0]/sums[1]-sums[2]/sums[3])
    bs=[]
    for _ in range(30):
        total=both[rng.integers(len(both),size=(100,len(both)))].sum(axis=1)
        ok=(total[:,1]>0)&(total[:,3]>0)
        t=total[ok];bs.extend(100*(t[:,0]/t[:,1]-t[:,2]/t[:,3]))
    lo,hi=np.quantile(bs,[.025,.975])
    records.append(dict(contrast=label,outcome=col,n1=int(sums[1]),events1=int(sums[0]),n2=int(sums[3]),events2=int(sums[2]),difference_pp=obs,lo=lo,hi=hi))
    return obs,lo,hi
def finish(fig,name):
    for ext in ['pdf','png']:fig.savefig(a.out/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def dot(ax,i,v,color):
    est,lo,hi=v;ax.errorbar(est,i,xerr=[[est-lo],[hi-est]],fmt='o',color=color,ms=6,capsize=3,lw=1.7)
def guide(ax):
    ax.axvline(0,color='#68777c',lw=1,ls='--');ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
mid=d.zone.eq('mid-central'); inner=d.zone.eq('6yd-central')
fig,(pitch,ax)=plt.subplots(1,2,figsize=(8.4,3.1),gridspec_kw={'width_ratios':[1,1.55]},layout='constrained')
pitch.add_patch(Rectangle((98,16),22,48,facecolor='#f5f6f3',edgecolor='none'))
for x,w,col,name in [(102,12,'#b5ded8','Deeper'),(114,6,'#c6d2e8','Inner')]:
    pitch.add_patch(Rectangle((x,30),w,20,facecolor=col));pitch.text(x+w/2,40,name,rotation=90,ha='center',va='center',weight='bold')
for x,y0,w,h in [(102,18,18,44),(114,30,6,20),(120,36,1.6,8)]:pitch.add_patch(Rectangle((x,y0),w,h,fill=False,ec='#45545b'))
pitch.set(xlim=(98,123),ylim=(14,66),aspect='equal');pitch.axis('off');pitch.set_title('A   Central endpoint zones',fontsize=11,weight='bold')
for i,col in [(1,'shot'),(0,'goal')]:
    v=difference(d,mid,inner,col,'All competitions');dot(ax,i,v,teal);ax.text(v[0],i+.19,f'{v[0]:+.1f} pp',ha='center',weight='bold')
guide(ax);ax.set(yticks=[0,1],yticklabels=['Goal','Any shot'],ylim=(-.55,1.6),xlim=(-4,27),xlabel='Deeper minus inner rate (percentage points)');ax.set_title('B   Outcome difference per corner',fontsize=11,weight='bold')
finish(fig,'01_central_zones')
fig,axes=plt.subplots(1,2,figsize=(9,4.3),sharey=True,layout='constrained')
for ax,col,ttl,color in zip(axes,['shot','goal'],['Any shot','Goal'],[teal,blue]):
    for i,(comp,g) in enumerate(d.groupby('competition',sort=True)):
        v=difference(g,g.zone.eq('mid-central'),g.zone.eq('6yd-central'),col,comp);dot(ax,i,v,color)
    guide(ax);ax.set_title(ttl,weight='bold');ax.set_xlabel('Deeper minus inner (pp)');ax.set_yticks(range(d.competition.nunique()),sorted(d.competition.unique()))
finish(fig,'02_across_competitions')
train,test=next(GroupShuffleSplit(n_splits=1,test_size=.35,random_state=42).split(d,groups=d.match_id))
tr,te=d.iloc[train],d.iloc[test]
g=tr.groupby(['delivery','zone']).agg(n=('goal','size'),goals=('goal','sum'),matches=('match_id','nunique'),xg=('xg','mean')).reset_index()
g=g[(g.n>=50)&(g.matches>=10)&(g.goals>=3)&(g.delivery!='Unspecified')].copy()
g['score']=(g.goals+100*tr.goal.mean())/(g.n+100)
best=g.sort_values(['score','xg'],ascending=False).iloc[0]
fig,ax=plt.subplots(figsize=(6.5,2.8),layout='constrained')
for i,(label,f) in enumerate([('Held-out matches',te),('Selection matches',tr)]):
    mask=f.zone.eq(best.zone)&f.delivery.eq(best.delivery)
    v=difference(f,mask,~mask,'goal',label);dot(ax,i,v,blue)
    ax.text(v[0],i+.18,f'{v[0]:+.2f} pp',ha='center')
guide(ax);ax.set(ylim=(-.45,1.57),yticks=[0,1],yticklabels=['Held-out matches','Selection matches'],xlabel='Goal-rate difference versus other corners (pp)')
ax.set_title(f'{best.delivery} delivery to the {best.zone} zone',weight='bold',fontsize=12)
finish(fig,'03_heldout_routine')
pd.DataFrame(records).to_csv(a.out/'figure_data.csv',index=False)
