"""Plot Figure 4 from nodes.csv and edges.csv. Sizes in millimetres and points."""
from pathlib import Path
import math,sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle,Circle,FancyArrowPatch
from matplotlib.path import Path as PlotPath
from matplotlib.colors import Normalize,LinearSegmentedColormap
from matplotlib.patches import Polygon

OUT=Path(__file__).resolve().parent
n=pd.read_csv(OUT/'nodes.csv',index_col='gene',float_precision='round_trip')
e=pd.read_csv(OUT/'edges.csv',float_precision='round_trip')
xy=n[['x','y']].to_numpy()
deg=n.degree.to_numpy()
labels=n.symbol.to_numpy()
comm=n.community.to_numpy()
src,tgt=n.index.get_indexer(e.source),n.index.get_indexer(e.target)

assert len(n)==1576 and len(e)==46316 and min(src.min(),tgt.min())>=0
assert np.array_equal(np.bincount(src,minlength=len(n))+np.bincount(tgt,minlength=len(n)),deg)

assert np.median(deg)==58 and (deg<=58).sum()==789
assert (n.low&n.evaluable).sum()==461
assert ((n.relative_input_rank<=47)&(n.idop_rank_position<=47)).sum()==41

W,H=178,124
INK,BLUE,SKY,VIOLET,PLUM,ORANGE,GOLD,SLATE,PALE,LIGHT='#20232E','#2467A5','#78BAE2','#7654A5','#A43E76','#D95328','#ECA530','#64758D','#DFE6EF','#BBC7D7'
HUES=np.array([BLUE,ORANGE,VIOLET,GOLD,PLUM,'#448AC2','#D27695','#334676','#B26135'])
PT=72/25.4
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':7,
 'axes.linewidth':.55,'axes.labelsize':7.2,'axes.edgecolor':SLATE,'xtick.color':INK,'ytick.color':INK,'text.color':INK,
 'axes.labelcolor':INK,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','pdf.compression':7,
 'xtick.labelsize':6.7,'ytick.labelsize':6.7,'axes.spines.top':False,'axes.spines.right':False,
 'axes.labelpad':1.6,'svg.fonttype':'none'})
fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=160)

def box(x,y,w,h):
    return [x/W,1-(y+h)/H,w/W,h/H]
def mark(code,x,y):
    fig.text(x/W,1-y/H,code,weight='bold',size=9,va='top',ha='left')
def axis(x,y,w,h):
    a=fig.add_axes(box(x,y,w,h))
    a.tick_params(axis='both',length=1.85,width=.55,pad=1.65,color=SLATE)
    return a
def blank(x,y,w,h):
    a=fig.add_axes(box(x,y,w,h),xlim=(0,w),ylim=(h,0))
    a.set_axis_off()
    return a
def protein(name):
    return np.flatnonzero(labels==name).item()

def network():
    mark('a',.75,.5)
    a=fig.add_axes(box(.15,.3,61.9,53.5))
    a.axis('off')
    co=HUES[comm]
    same=comm[src]==comm[tgt]
    seg=np.stack([xy[src],xy[tgt]],axis=1)
    a.add_collection(LineCollection(seg[~same],colors='#A6B3CA',linewidths=.095,alpha=.027))
    a.add_collection(LineCollection(seg[same],colors=co[src[same]],linewidths=.18,alpha=.108))
    def nodesize(d): return .35+.054*d
    a.scatter(*xy.T,s=nodesize(deg),c=co,lw=.16,ec='white',zorder=3)
    a.autoscale()
    a.margins(x=.031,y=.031)
    for name,offset in [('GCN3',(-17,22)),('RFS1',(-4,21))]:
        p=xy[protein(name)]
        a.scatter(*p,s=21,fc='white',ec=INK,lw=.8,zorder=4)
        a.annotate(name,p,xytext=offset,textcoords='offset points',size=7,weight='bold',
                   ha='center',va='center',zorder=6,bbox=dict(boxstyle='round,pad=.14',fc='white',ec='none'),
                   arrowprops=dict(arrowstyle='-',lw=.64,color=INK,shrinkB=3.1))
    key=[Line2D([],[],ls='none',marker='o',ms=nodesize(i)**.5,mew=0,c=INK,label=str(i)) for i in [20,60,100]]
    fig.legend(handles=[Line2D([],[],ls='none',label='Total degree')]+key,loc='center',bbox_to_anchor=(29/W,1-56.7/H),
               ncol=4,borderpad=0,borderaxespad=0,frameon=False,fontsize=7,handlelength=.82,handletextpad=.35,columnspacing=.86)

def degree():
    mark('b',62,.5)
    a=axis(73.6,2.1,38.5,20.0)
    freq,edges=np.histogram(deg,bins=np.arange(8.5,130,5))
    assert sum(freq)==1576 and sum(freq[edges[1:]<=58.5])==789
    a.bar(edges[:-1]+2.5,freq,width=4.76,color=np.where(edges[1:]<=58.5,VIOLET,LIGHT),lw=0)
    a.axvline(58.5,c=INK,ls=(0,(3,2)),lw=.65)
    a.text(67,218,'Median 58',va='top',fontsize=6.9)
    a.set(xlim=(8,129),ylim=(0,225),xticks=[20,40,60,80,100,120],yticks=[0,100,200])
    a.set_xlabel('Total degree (in + out)')
    a.set_ylabel('Proteins')

def coverage():
    mark('c',62,32.2)
    a=blank(65.4,32.6,50.0,25.7)
    low=n[n.low]
    num=int(low.evaluable.sum())
    count=len(low)
    cols=33
    step=.96
    z=np.arange(count)
    hues=np.where(z<num,BLUE,'#C9D3E2')
    a.scatter(.75+(z%cols)*step,1.4+(z//cols)*step,s=(step*.86*PT)**2,c=hues,lw=0)
    for y,v,c,title in [(6.1,num,BLUE,'Evaluable'),(18.0,count-num,'#C9D3E2','Not evaluable')]:
        a.scatter(34.3,y,s=21,fc=c,lw=0)
        a.text(36.5,y,str(v),va='center',ha='left',fontsize=8.6,weight='bold')
        a.text(33.05,y+3.6,title,va='center',ha='left',fontsize=7)

def entrants():
    mark('d',114.65,.5)
    x,y,w,h=131.6,8,44.9,41
    a=axis(x,y,w,h)
    a.set(xlim=(21,68.2),ylim=(5.55,-.55))
    a.set_yticks(np.arange(6),gene_names)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0,pad=2.4)
    a.axvspan(21,47,fc='#E6F0FA',zorder=-1)
    a.axvline(47,ls=(0,(2.3,2)),lw=.62,color=BLUE)
    a.set_xticks([25,35,47,55,65])
    for x1 in a.get_xticklabels():
        if x1.get_text()=='47':x1.set_color(BLUE);x1.set_weight('bold')
    for j,name in enumerate(gene_names):
        row=entr.loc[name]
        before,after=row.relative_input_rank,row.idop_rank_position
        a.hlines(j,after,before,color=SLATE,lw=1.03,zorder=2)
        for x1,m,c,v in [(after,'o',BLUE,-1),(before,'D',ORANGE,1)]:
            a.scatter(x1,j,marker=m,s=18,c=c,ec='white',lw=.52,zorder=4)
            a.annotate(str(int(x1)),(x1,j),xytext=(v*4.7,0),textcoords='offset points',ha='right' if v<0 else 'left',va='center',size=6.6,weight='bold',c=c)
    a.set_xlabel('Rank among 461 proteins')
    items=[Line2D([],[],ls='none',marker=m,ms=4,mew=0,c=c,label=l) for m,l,c in [('D','Input',ORANGE),('o','iDOP-Rank',BLUE)]]
    a.legend(handles=items,loc='lower center',bbox_to_anchor=(.4,1.06),ncol=2,frameon=False,fontsize=6.9,borderpad=0,borderaxespad=0,columnspacing=1.35,handletextpad=.35,handlelength=.87)
def label(x,y,s,sz=7,c=INK,b=True,ha='center'):
    fig.text(x/W,1-y/H,s,ha=ha,va='center',fontsize=sz,weight='bold' if b else 'normal',color=c)
def flow():
    mark('e',.75,61)
    f=pd.read_csv(OUT/'rfs1_edges.csv')
    x,y,w,h=1.4,66.2,57.9,26.8
    a=blank(x,y,w,h)
    cx,cy=w/2,h/2
    R=5.18
    for side,color,field,who in [(-1,BLUE,'received','source_symbol'),(1,PLUM,'sent','target_symbol')]:
        totals=f[f.side==field].sort_values('flow',ascending=False)
        np.testing.assert_allclose(totals.flow.sum(),entr.loc['RFS1',field])
        sel=totals.head(3)
        sideX=14.25 if side<0 else w-14.25
        Yspan=9.6
        for i,((_,r),dy) in enumerate(zip(sel.iterrows(),np.linspace(-Yspan,Yspan,3))):
            gene=r[who]
            linewidth=.23+2.23*(r.flow/.00515)
            a.text(sideX+side*1.74,cy+dy-.43,gene,ha='right' if side<0 else 'left',va='center',size=6.65)
            a.scatter(sideX,cy+dy,s=13.6,fc='white',ec=color,lw=.9,zorder=4)
            theta=(dy/Yspan)*.65
            xx=cx+side*(R+1.03)*math.cos(theta)
            yy=cy+(R+1.03)*math.sin(theta)
            endX=sideX-side*1.27
            dx=endX-xx
            path=[(xx,yy),(xx+.36*dx,yy+.14*(dy+cy-yy)),(endX-.32*dx,cy+dy),(endX,cy+dy)]
            if side<0:path=path[::-1]
            arr=FancyArrowPatch(path=PlotPath(path,[1,4,4,4]),color=color,arrowstyle='-|>,head_length=.42,head_width=.26',
                    mutation_scale=5.9+linewidth,lw=linewidth,capstyle='round',joinstyle='round')
            a.add_patch(arr)
            a.text(sideX+side*1.9,cy+dy+2.41,f'{100*r.flow/totals.flow.sum():.1f}%',size=6.38,color=color,ha='right' if side<0 else 'left',va='center')
    a.add_patch(Circle((cx,cy),R,fc='#FDE7BC',ec=GOLD,lw=1.1,zorder=4))
    a.text(cx,cy,'RFS1',ha='center',va='center',fontsize=7.1,weight='bold',zorder=5)
    label(10.8,62.9,'Inflow',7,BLUE)
    label(50.5,62.9,'Outflow',7,PLUM)
def balance():
    mark('f',62,61)
    label(91.5,62.9,'RFS1',7.25)
    a=axis(73.3,66.45,38.8,26.7)
    a.set(xlim=(-.57,3.57),ylim=(0,120),yticks=[0,30,60,90,120])
    a.set_ylabel('Score (×10$^{-3}$)',labelpad=1.15)
    a.set_xticks([0,1,2,3],['Input','In','Out','Final'])
    a.tick_params(axis='x',length=0,pad=2.9)
    row=entr.loc['RFS1']
    p,inc,out,final=1000*row[['p_relative','received','sent','idop_score']].to_numpy(dtype=float)
    a.bar(np.arange(4),[p,inc,-out,final],bottom=[0,p,p+inc,0],color=[ORANGE,BLUE,PLUM,BLUE],width=.66,lw=0)
    for i,v in enumerate([p,p+inc,final]):a.hlines(v,i+.33,i+.67,lw=.69,color=SLATE)
    for i,v,lab in [(0,p+8,f'{p:.1f}'),(1,p+inc+8,f'+{inc:.1f}'),(2,final-9,f'−{out:.1f}'),(3,final+8,f'{final:.1f}')]:
        a.text(i,v,lab,fontsize=6.7,va='center',ha='center',weight='bold' if i in (0,3) else 'normal')
def removal():
    mark('g',.75,100.2)
    label(12.2,101.8,'RFS1',7.1)
    rm=pd.read_csv(OUT/'rfs1_removal.csv')
    assert rm['rank'].tolist()==[45,47,47] and abs(rm.share_of_baseline_inflow.iat[2]-.69417)<.00001
    a=axis(27,102.5,84.9,13.15)
    a.set(xlim=(.058,.0662),ylim=(2.43,-.43),yticks=range(3))
    a.set_yticklabels(['Intact','−GAD1','−GAD1, −OM45'])
    a.tick_params(axis='y',length=0,pad=3)
    a.spines['left'].set_visible(False)
    a.set_xticks([.058,.060,.062,.064,.066],labels=[58,60,62,64,66])
    a.set_xlabel('Score after edge removal (×10$^{-3}$)',labelpad=1.15)
    for j,r in rm.iterrows():
        a.hlines(j,.058,.0662,color=PALE,lw=.75)
        a.hlines(j,.058,r.score,color=BLUE,lw=1.3)
        a.scatter(r.score,j,s=16,c=BLUE,zorder=2)
        a.annotate('Rank '+str(int(r['rank'])),(r.score,j),xytext=(4.5,0),textcoords='offset points',ha='left',va='center',size=6.5,weight='bold')
def matrix():
    mark('h',114.65,61)
    label(153,62.9,'Disomic chromosome',7.15)
    a=axis(130.1,70.1,46.45,44.7)
    scale=LinearSegmentedColormap.from_list('effects',[(0,'#393476'),(.35,'#5483C2'),(.3/.4,'#F4F6FA'),(1,'#F4B965')],N=512)
    norm=Normalize(-.3,.1)
    row=gene_names+['TSA2','EMI2','SSA1']
    d=pd.read_csv(OUT/'disomes.csv').set_index(['symbol','disome'])
    assert not d.loc[gene_names].negative.any()
    for i,g in enumerate(row):
        yy=i+(.31 if i>=6 else 0)
        for j,c in enumerate([1,5,9,12,16]):
            if (g,c) in d.index:
                z=d.loc[(g,c)]
                flag=bool(z.negative)
                fill=scale(norm(z.mean_score))
                col='white' if z.mean_score<-.155 else INK
                s=f'{z.mean_score:.3f}'.replace('-','−')
            else:
                assert (g,c)==('SSA1',1)
                s='×';col=INK;fill='#E2E6ED';flag=False
            a.add_patch(Rectangle((j-.492,yy-.481),.984,.962,fc=fill,lw=0))
            a.text(j,yy,s,fontsize=6.4,ha='center',va='center',weight='bold' if flag else 'normal',color=col)
            if flag:a.add_patch(Polygon([(j-.492,yy-.48),(j-.345,yy-.48),(j-.492,yy-.1)],fc=col,lw=0))
    a.set(xlim=(-.5,4.5),ylim=(8.81,-.5))
    a.spines[:].set_visible(False)
    a.set_xticks(range(5),['I','V','IX','XII','XVI'])
    a.xaxis.tick_top()
    a.set_yticks([i+(.31 if i>=6 else 0) for i in range(9)],row)
    a.tick_params(length=0,pad=2.7)
    bar=axis(140.5,117,35.5,1.85)
    for v in np.linspace(-.3,.1,192,endpoint=False):
        bar.add_patch(Rectangle((v,0),.4/192+.0001,1,fc=scale(norm(v)),lw=0))
    bar.set(xlim=(-.3,.1),ylim=(0,1))
    bar.set(xticks=[-.3,-.2,-.1,0,.1],yticks=[])
    bar.tick_params(length=1.25,width=.4,labelsize=6.2,pad=1.15)
    bar.spines[:].set_visible(False)
    label(137.5,118.1,'Interaction score',6.7,INK,False,'right')

network()
degree()
coverage()
entr=n[(n.relative_input_rank>47)&(n.idop_rank_position<=47)].sort_values('idop_rank_position').set_index('symbol')
gene_names=entr.index.to_list()
assert gene_names==['GCN3','YJR096W','AIM41','URA10','RFS1','UGA1']
np.testing.assert_allclose(entr.idop_score,entr.p_relative+entr.received-entr.sent)
entrants()
flow()
balance()
removal()
matrix()
fig.savefig(OUT/'preview.png',dpi=224)
fig.savefig(OUT/'Figure_4.pdf',metadata={'Title':'Transfer and deletion phenotypes among low-degree yeast proteins'})
plt.close(fig)
