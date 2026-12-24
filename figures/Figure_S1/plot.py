"""Figure S1. Recovery over the 27 combinations in Table S7."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
P=Path(__file__).resolve().parent
s=pd.read_csv(P/'S7_settings.csv').sort_values(['fit_n','density_mult','noise_mult']).reset_index(drop=True)
f=pd.read_csv(P/'S7_factors.csv')
t=f.loc[f.factor.eq('fit_n')].set_index('level')
sizes=[60,120,240]
assert s.groupby('fit_n').size().tolist()==[9,9,9] and (s.networks==500).all() and (s.score_n==48).all()
assert (s.vs_ppr_holm_p.lt(.05)==s.fit_n.eq(240)).all() and s.vs_symmetric_holm_p.ge(.05).all()
for k in ['available_mean','possible_hits_mean','idop_rank_200','degree_in_pool_200','pagerank_200','outside_hits_200']:
    np.testing.assert_allclose(t[k],s.groupby('fit_n')[k].mean(),atol=1e-6)
blue='#2268A6';navy='#173B66';plum='#7553A5';gray='#5C6C82';ink='#162437';orange='#CF4B1F'
sky='#94BEE5'; pale='#E5EDF7'; axis='#8A9DB4';white='white'
W,H=178,118
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
'font.size':6.6,'axes.labelsize':6.8,'axes.labelpad':1.5,'axes.linewidth':.5,'pdf.fonttype':42,
'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':axis,
'xtick.labelsize':6.4,'ytick.labelsize':6.4,'xtick.major.size':2.,'ytick.major.size':2.,
'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.pad':2.,'ytick.major.pad':2.,
'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor=white)
def ax(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,t,size=6.6,ha='center',b=False,c=ink):
    fig.text(x/W,1-y/H,t,size=size,ha=ha,va='center',weight='bold' if b else 'normal',color=c)
def panel(l,x,y,mid,title):
    text(x+.7,y,l,8.8,'left',True)
    text(mid,y,title,7.35,b=True)
def swatch(x,y,label,c):
    a=ax(x,y-1,2,2);a.set_axis_off()
    a.add_patch(Rectangle((0,0),1,1,fc=c,lw=0))
    text(x+3.1,y,label,6.4,'left')
panel('a',0,2.6,58,'iDOP-Rank hits per 200 places')
cmap=LinearSegmentedColormap.from_list('blues',['#EBF3FC','#9EC6EE','#427EBA','#163F70'])
norm=Normalize(24,57)
for i,n in enumerate(sizes):
    x=13.5+33.7*i
    text(x+16.2,8.3,str(n)+' specimens',6.8,b=True,c=navy)
    a=ax(x,11.45,32.4,23.1)
    a.set(xlim=(0,3),ylim=(3,0));a.axis('off')
    for j,r in enumerate(s.loc[s.fit_n==n].itertuples()):
        y,xx=divmod(j,3)
        v=r.idop_rank_200
        a.add_patch(Rectangle((xx+.012,y+.015),.976,.97,fc=cmap(norm(v)),lw=0))
        a.text(xx+.5,y+.5,f'{v:.1f}',size=6.9,color=white if v>=44 else ink,ha='center',va='center')
    for j,v in enumerate(['0.5×','1×','2×']):
        text(x+(j+.5)*10.8,37.05,v)
        if i==0:text(12.35,11.45+(j+.5)*7.7,v,6.5,'right')
fig.text(2.55/W,1-23/H,'Density',size=6.8,rotation=90,va='center',ha='center')
text(63.4,41.25,'Measurement noise')
panel('b',116.4,2.6,148.7,'True low-degree hits')
swatch(123.0,8.25,'Eligible',blue)
swatch(145.25,8.25,'Outside pool','#CCDAEF')
a=ax(128.3,10.95,48.9,23.6)
a.set(xlim=(-.6,2.6),ylim=(0,4.15),xticks=range(3),xticklabels=sizes,yticks=[0,1,2,3,4])
a.set_ylabel('Hits per network')
a.set_xlabel('Inference specimens')
for j,n in enumerate(sizes):
    row=t.loc[n];v=row.available_mean
    a.bar(j,v,width=.64,color=blue,lw=0)
    a.bar(j,row.possible_hits_mean-v,bottom=v,width=.64,color='#CCDAEF',lw=0)
    a.text(j,v/2,f'{v:.2f}',ha='center',va='center',color=white,size=6.85,weight='bold')
panel('c',0,47,39,'Recovery by inference sample size')
panel('d',80,47,130,'Paired difference per 200 places')
colors=[blue,sky,plum,gray]
labels=['iDOP-Rank','Outside both','Degree','PageRank']
keys=['idop_rank','outside_hits','degree_in_pool','pagerank']
for x,tag,col in zip([1.1,20.8,42.5,58.3],labels,colors):
    swatch(x,52.55,tag,col)
a=ax(11.5,56.2,65.8,53.55)
a.set(xlim=(0,58),ylim=(27,0),yticks=[4.5,13.5,22.5],yticklabels=sizes,xticks=np.arange(0,51,10))
a.spines['left'].set_visible(False)
a.set_ylabel('Inference specimens')
a.set_xlabel('Hits per 200 places')
a.tick_params(axis='y',length=0,pad=3.8)
for x in np.arange(0,51,10):
    a.axvline(x,lw=.45,color=pale,zorder=0)
for j,n in enumerate(sizes):
    row=t.loc[n]
    if j>0:a.axhline(9*j,color='#C9D5E7',lw=.55)
    for i,(key,c) in enumerate(zip(keys,colors)):
        yy=1.5+9*j+2*i
        lo,mid,hi=[row[key+'_'+k] for k in ['lo','200','hi']]
        a.barh(yy,mid,height=1.55,color=c,lw=0,zorder=2)
        a.hlines(yy,lo,hi,color=ink,lw=.7,zorder=3)
        a.vlines([lo,hi],yy-.29,yy+.29,color=ink,lw=.65,zorder=3)
        a.text(hi+1.15,yy,f'{mid:.1f}',ha='left',va='center',size=6.45,color=ink,weight='bold' if i==0 else 'normal')
for i,(key,label,low,high,ticks) in enumerate([('ppr','iDOP-Rank − PPR',-10,25,[-10,0,10,20]),('symmetric','iDOP-Rank − RL',-5,5,[-4,-2,0,2,4])]):
    x=92.2+45.15*i;w=40.1
    text(x+w/2,52.55,label,6.65,b=True,c=navy)
    a=ax(x,56.2,w,53.55)
    a.set(xlim=(low,high),ylim=(27,0),yticks=[4.5,13.5,22.5],yticklabels=sizes if i==0 else ['', '', ''],xticks=ticks)
    a.tick_params(axis='y',length=0,pad=3.4)
    a.spines['left'].set_visible(False)
    if i==0:a.set_ylabel('Inference specimens')
    a.axvline(0,color=ink,lw=.66,ls=(0,(2,1.6)),zorder=1)
    for k in range(9):
        if k%3==1:a.axhspan(3*k,3*k+3,color='#EEF3FA',lw=0,zorder=0)
        if k in [3,6]:a.axhline(k*3,color='#C9D5E7',lw=.6)
    for j,r in s.iterrows():
        lo,mid,hi,pval=[r['vs_'+key+'_'+z] for z in ['sim_lo','200','sim_hi','holm_p']]
        c=orange if pval<.05 else (blue if i==0 else plum)
        y=j+.5
        a.hlines(y,lo,hi,lw=.73,color=c)
        a.scatter(mid,y,s=10 if pval<.05 else 8.2,marker='D' if pval<.05 else 'o',fc=c,ec=white,lw=.28,zorder=4)
diamond=ax(120.25,114.9,2.2,2.2)
diamond.set_axis_off()
diamond.scatter(.5,.5,s=11,marker='D',fc=orange,ec='none')
text(135.3,116,'Holm-adjusted P < 0.05',6.5,c=orange)
fig.savefig(P/'preview.png',dpi=200)
fig.savefig(P/'Figure_S1.pdf',metadata={'Title':'Robustness of low-degree recovery across 27 settings'})
fig.savefig(P/'Figure_S1.png',dpi=600)

