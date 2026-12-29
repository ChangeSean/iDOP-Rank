"""Rebuild Figure 4 using the adjacent data files. All coordinates in mm."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
P=Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(P/(name+'.csv'),float_precision='round_trip')
info=read('examples').set_index('gene')
blue='#2268A6'; pale='#E3EFF9'; sky='#96BCE0'; plum='#7553A5'; lilac='#B69EDA'
ink='#162437'; gray='#5C6C82'; axis='#8A9DB4'; line='#D7E1ED'; orange='#CF4B1F'; apricot='#FBE6DA'
W,H=178,123
cw=W/3
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
 'font.size':7,'axes.labelsize':6.7,'axes.linewidth':.5,'pdf.fonttype':42,'pdf.compression':8,
 'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':axis,
 'xtick.labelsize':6.4,'ytick.labelsize':6.4,'xtick.major.size':2.2,'ytick.major.size':2.2,
 'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.pad':2.,'ytick.major.pad':2.,
 'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,'savefig.facecolor':'white'})
fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor='white')
def ax(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def field(x,y,w,h):
    a=ax(x,y,w,h)
    a.set(xlim=(0,w),ylim=(h,0))
    a.axis('off')
    return a
def text(x,y,t,size=6.75,ha='center',b=False,c=ink,**kw):
    return fig.text(x/W,1-y/H,t,size=size,ha=ha,va='center',weight='bold' if b else 'normal',color=c,**kw)
def panel(l,x,y,title):
    text(x+.85,y,l,8.75,'left',True,'#101925')
    text(x+cw/2+1,y,title,7.3,b=True)
def mark(a,x,y,m='o',c=blue,s=17):
    a.scatter(x,y,s=s,marker=m,c=c,linewidths=.5,edgecolors='white',zorder=4,clip_on=False)
def simple(a):
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0,pad=3)
def num(value,places=3):return f'{value:.{places}f}'.replace('-','−')
def band(a,ticks):
    a.axvspan(1,93,fc=apricot,zorder=-1)
    a.axvline(93,c=orange,lw=.68,ls=(0,(2,2)),zorder=0)
    a.set_xticks(ticks,labels=ticks)
    for t,l in zip(ticks,a.get_xticklabels()):
        if t==93:
            l.set_color(orange);l.set_weight('bold')
def ranks(i,x,gene):
    t=info.loc[gene]
    t=t.copy()
    for k in ['nRL','DADA']:t[k]=read('comparison').set_index('gene').at[gene,k]
    label=t['context'].replace('Head and Neck','Head and neck')
    panel('abc'[i],x,2.55,gene+'  ·  '+label)
    key=['idop_rank_position','relative_input_rank','degree_best','pagerank_best','ppr_rank','symmetric_rank','nRL','DADA']
    labels=['iDOP-Rank','Input alone','Degree','PageRank','PPR','RL','nRL','DADA']
    rows=len(labels)
    assert rows==len(key)==8
    top,h=5.8,26.5
    a=ax(x+17.7,top,33.6,h)
    a.set_xscale('log')
    a.set(xlim=(1,927),ylim=(rows-.5,-.5))
    simple(a)
    a.set_yticks(range(rows),labels,fontsize=6.18)
    a.get_yticklabels()[0].set_weight('bold')
    band(a,[1,10,93,927]);a.xaxis.set_minor_locator(NullLocator())
    for j,k in enumerate(key):
        v=int(t[k])
        c=blue if j==0 else plum if j==1 else gray
        a.hlines(j,1,927,lw=.53,color=line)
        a.hlines(j,1,v,lw=1.12,color=c)
        mark(a,v,j,'s' if j in [2,3] else 'o',c,15 if j==0 else 11)
        text(x+55.9,top+(j+.5)*h/rows,str(v),6.30,b=v<=93,c=c)
    a.set_xlabel('Rank among 927 proteins',labelpad=1.45)
def distribution(i,x,gene):
    r=info.loc[gene]
    if r.q < .001:
        mantissa, exponent = f'{r.q:.2e}'.split('e')
        q_text = mantissa+' × 10$^{'+str(int(exponent))+'}$'
    else:
        q_text = f'{r.q:.2f}' if r.q >= .995 else f'{r.q:.4f}'
    panel('def'[i],x,42.95,gene+r'  ·  adjusted $\mathbfit{P}$ = '+q_text)
    # Keep a common y scale. Each density has its own maximum width.
    pad=12 if i==0 else 8.4
    x0=x+pad
    width=58-pad
    a=ax(x0,49.4,width,27.65)
    a.set(xlim=(-.47,1.43),ylim=(-3.35,.21))
    a.axhline(-.5,color=orange,linestyle=(0,(3,2)),linewidth=.75,zorder=0)
    effects=read('effects')
    groups=[effects[(effects.gene==gene)&(effects.focal==flag)].effect.to_numpy() for flag in (True,False)]
    np.testing.assert_allclose([np.median(group) for group in groups],[r.median_ko,r.median_other])
    np.testing.assert_allclose([len(group) for group in groups],[r.n_ko,r.n_other])
    np.testing.assert_allclose(mannwhitneyu(*groups,alternative='less').pvalue,r.p)
    rng=np.random.default_rng(3229)
    for j,(z,c) in enumerate(zip(groups,[blue,plum])):
        assert z.min()>-3.35 and z.max()<.21
        kde=gaussian_kde(z)
        y=np.linspace(z.min(),z.max(),250);fx=kde(y)
        a.fill_betweenx(y,j+.045,j+.045+.32*fx/fx.max(),fc=c,alpha=.24,ec='none',zorder=1)
        a.plot(j+.045+.32*fx/fx.max(),y,c=c,lw=.78,zorder=2)
        a.vlines(j+.045,y.min(),y.max(),color=c,lw=.6)
        a.scatter(j-.035-rng.random(len(z))*.36,z,s=7.7 if not j else 4.2,alpha=.75 if not j else .35,
                  color=c,linewidths=0,zorder=3)
        q1,mid,q3=np.quantile(z,[.25,.5,.75])
        a.vlines(j+.045,q1,q3,color=c,lw=2.65,zorder=3)
        a.hlines(mid,j-.41,j+.045,color='white',lw=2.15,zorder=4)
        a.hlines(mid,j-.41,j+.045,color=ink,lw=.9,zorder=5)
        a.scatter(j+.045,mid,marker='o',c='white',edgecolor=c,s=13,linewidths=.85,zorder=6)
        text(x0+width*(j+.47)/1.90,46.6,'Median '+num(mid),6.5,c=c)
    group=r['context'].replace('Head and Neck','Head & neck')
    a.set_xticks([0,1],[f'{group} ({len(groups[0])})',f'Others ({len(groups[1])})'],fontsize=6.45)
    a.tick_params(axis='x',length=0,pad=3.1)
    a.set_yticks(np.arange(-3.,.1,.5))
    if i==0:a.set_ylabel('Chronos gene effect',labelpad=1.25)
def transfers(letter,x):
    r=info.loc['CRKL']
    panel(letter,x,85.15,'CRKL  ·  Net '+num(r.net*1000.,2)+' × 10$^{-3}$')
    t=read('crkl_transfers').sort_values(['side','flow'],ascending=[True,False])
    np.testing.assert_allclose(t.groupby('side').flow.sum().to_numpy(),[r.received,r.sent])
    np.testing.assert_allclose(r.p_relative+r.received-r.sent,r.idop_score)
    inflow=t.side.eq('received').to_numpy()
    tags=np.where(inflow,t.source,t.target)
    amount=np.where(inflow,1.,-1.)*t.flow.to_numpy()*1000.
    top,h=88.4,26.15
    a=ax(x+14.2,top,33.65,h)
    a.set(xlim=(-20.7,6),ylim=(6.5,-.5))
    a.axvline(0,color=gray,lw=.65)
    simple(a)
    a.set_yticks(range(7),tags,fontsize=6.35)
    a.set_xticks([-20,-10,0,5])
    for j,z in enumerate(amount):
        c=blue if z>0 else plum
        a.barh(j,z,color=c,height=.55,lw=0)
        text(x+58,top+(j+.5)*h/7,f'{z:+.2f}'.replace('-','−'),6.35,c=c,ha='right')
    a.set_xlabel('Transfer (×10$^{-3}$)',labelpad=1.45)
def draws(letter,x):
    panel(letter,x,85.15,'CAD  ·  Bootstrap selection')
    t=read('resampling').iloc[0]
    both=int(t.relative_selected_of_500-t.entered_of_500)
    nrel,nlog=int(t.entered_of_500),int(t.log_selected_of_500-both)
    counts=[nrel,both,nlog,500-nrel-both-nlog]
    assert min(counts)>=0 and sum(counts)==500
    colors=[blue,plum,orange,'#C9D3E2']
    tags=['Relative only','Both','Log$_2$ only','Neither']
    a=field(x+.4,88.4,58.8,34.5)
    step=1.29;size=2.85*step
    j=np.arange(500)
    a.scatter(1.2+(j%25)*step,1.15+(j//25)*step,c=np.repeat(colors,counts),lw=0,s=(size*.85)**2)
    for row,(lab,c,count) in enumerate(zip(tags,colors,counts)):
        y=4.05+5.85*row
        a.scatter(34.75,y,marker='s',s=22,fc=c,lw=0)
        a.text(36.6,y,lab,fontsize=6.35,va='center',ha='left')
        a.text(57.6,y,str(count),fontsize=6.55,va='center',ha='right')
    a.text(29.2,30.95,f'{int(t.relative_selected_of_500)}/500 selections with relative change',fontsize=6.55,ha='center',va='center',color=blue,weight='bold')
def edge_check(letter,x):
    panel(letter,x,85.15,'TSG101  ·  Edge removal')
    t=read('removed').set_index('removed_sources')
    order=['none','ANXA5','MAPK1','ANXA5|MAPK1']
    a=ax(x+17.7,92.35,33.6,22.2)
    a.set(xlim=(1,140),ylim=(3.5,-.5))
    simple(a);a.set_yticks(range(4),['None','ANXA5','MAPK1','Both'])
    band(a,[1,50,93,140])
    text(x+10,89.35,'Removed',6.45)
    text(x+34.5,89.35,'Rank',6.45)
    for j,k in enumerate(order):
        r=int(t.loc[k,'rank'])
        c=blue if r<=93 else gray
        a.hlines(j,1,140,color=line,lw=.6)
        a.hlines(j,1,r,color=c,lw=1.22)
        mark(a,r,j,'o',c,17)
        text(x+55.9,92.35+(j+.5)*22.2/4,str(r),6.8,b=r<=93,c=c)
    a.set_xlabel('Rank after edge removal',labelpad=1.45)
columns=[('TSG101',edge_check),('CRKL',transfers),('CAD',draws)]
for i,(gene,detail) in enumerate(columns):
    ranks(i,i*cw,gene)
    distribution(i,i*cw,gene)
    detail('ghi'[i],i*cw)
fig.savefig(P/'preview.png',dpi=200)
fig.savefig(P/'Figure_4.pdf',metadata={'Title':'Low-degree cancer nominations and lineage-specific fitness effects'})
fig.savefig(P/'Figure_4.png',dpi=600)
plt.close(fig)
