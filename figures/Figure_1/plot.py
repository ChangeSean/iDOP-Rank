"""Figure 1. Full-graph scoring shown for seven yeast proteins."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle, Polygon, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
import numpy as np
import pandas as pd
import sys, json, os
A=Path(__file__).resolve().parent
out=A
out.mkdir(exist_ok=True)
data=A
G=['ENO2','RPS21A','FBA1','RPP1B','RPP2B','PSP1','PRI1']
q=pd.read_csv(data/'S0_abundance.csv',index_col='sample')
matrix=np.log2(q[G].to_numpy().T)
assert q.q.is_monotonic_increasing
centred=matrix-np.median(matrix,axis=1)[:,None]
edges=pd.read_csv(data/'S0_edges.csv')
assert centred.shape==(7,24) and abs(centred).max()<2.4
bal=pd.read_csv(data/'S0_nodes.csv',index_col='protein').loc[G]
flow=edges
totals=pd.read_csv(data/'S0_totals.csv').iloc[0]
amount={(row.source,row.target):row.transfer for row in flow.itertuples()}
assert set(amount)==set(map(tuple,edges[['source','target']].values))
assert np.allclose(bal.prior+bal.inflow-bal.outflow,bal.idop_rank_score,atol=1e-9)
assert np.isclose(totals.prior,totals.idop_rank_score)
for (u,v),x in amount.items():
    assert abs(x-.1*max(bal.idop_rank_score[u]-bal.idop_rank_score[v],0))<1e-9
mpl.rcParams.update({'font.family':'Arial','font.size':7.1,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','pdf.compression':8,'savefig.facecolor':'white'})
ink='#172437';mid='#52657E';slate='#8194AF';soft='#DDE5F0';faint='#EDF2F8';navy='#244271'
blue='#2365AA';sky='#9BC6E9';pale='#D6E7F6';violet='#7650A8';lilac='#E5DCF2';gold='#E9A033';coral='#D74D26';peach='#FCE0CF';plum='#AE396F';white='#FFFFFF'
W,H=183,98
fig=plt.figure(figsize=(178/25.4,178*H/W/25.4),facecolor=white)
ax=fig.add_axes((0,0,1,1),xlim=(0,W),ylim=(H,0))
ax.axis('off')
def tx(x,y,s,sz=7,c=ink,b=False,ha='center',**kw):
    ax.text(x,y,s,fontsize=sz,color=c,weight='bold' if b else 'normal',ha=ha,va='center',zorder=12,**kw)
def line(x,y,X,Y,c=mid,w=.6,z=3,**kw):
    ax.plot([x,X],[y,Y],color=c,lw=w,solid_capstyle='round',zorder=z,**kw)
def rect(x,y,w,h,fill,ec='none',lw=0,z=1):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=ec,lw=lw,zorder=z))
def circ(x,y,r,fc,ec=white,lw=.65,z=7):
    ax.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=lw,zorder=z))
def arrow(p,t,xrad=0,yrad=0,hue=mid,lw=.8,bend=0,size=7):
    ax.add_patch(FancyArrowPatch(p,t,arrowstyle='-|>',color=hue,mutation_scale=size,linewidth=lw,shrinkA=xrad*72/25.4,shrinkB=yrad*72/25.4,connectionstyle=f'arc3,rad={bend}',zorder=3))
def head(x,y,l,s):
    tx(x,y-.15,l,9.0,ink,True,'left')
    tx(x+5.2,y,s,7.2,ink,True,'left')
head(.9,2.9,'a','Measured abundance')
head(61.4,2.9,'b','Relative to euploid mean')
head(.9,52.0,'c','Inferred iDOP edges')
head(61.4,52.0,'d','Positive transfers (×10$^{-3}$)')
head(120.75,2.9,'e','Full-network scores (×10$^{-3}$)')
cmap=LinearSegmentedColormap.from_list('response',['#22346E','#377DB8','#99C2E6','#F7F6F2','#F9CA80','#EC7341','#AC2A54'])
# The measured subset is sorted by total abundance.
pitch=4.50;top=7.2
for i,(g,v) in enumerate(zip(G,centred)):
    y=top+(i+.5)*pitch
    tx(11.2,y,g,6.4,navy if g=='PSP1' else ink,g=='PSP1','right')
    for j,a in enumerate(v):rect(12.55+j*1.882,y-pitch*.485,1.84,pitch*.97,cmap(.5+a/4.8))
for i in range(128):rect(12.55+i*22/128,41.4,22/128+.012,1.85,cmap(i/127))
for x,val in [(12.55,'−2.4'),(23.55,'0'),(34.55,'2.4')]:tx(x,45.6,val,6.1)
tx(46.7,43.3,'Centred log$_{2}$ level',6.5)
colors={'ENO2':'#2356A1','RPS21A':'#7447A7','FBA1':'#C84A25','RPP1B':'#A53670',
        'RPP2B':'#935E16','PSP1':'#16293F','PRI1':'#327DB2'}
# Display the ratio of adjusted group means minus one, signed in percent.
change=100*(bal.aneuploid_mean/bal.euploid_mean-1)
assert np.allclose(abs(change)/100,bal.prior,rtol=1.e-9)
def mapx(z):return 89.7+1.505*z
tx(111.1,2.9,'|Change|',6.6,mid,True)
for r0 in [-10,-5,0,5]:
    x=mapx(r0)
    line(x,top,x,top+pitch*7,mid if r0==0 else soft,.72 if r0==0 else .48,1)
    line(x,top+pitch*7,x,top+pitch*7+.7,mid,.48,1)
    tx(x,top+pitch*7+2.8,str(r0).replace('-','−'),6.22)
line(mapx(-12),top+pitch*7,mapx(7.5),top+pitch*7,mid,.55)
for i,g in enumerate(G):
    y=top+(i+.5)*pitch
    tx(69.86,y,g,6.4,colors[g],g=='PSP1','right')
    x=mapx(change[g])
    line(mapx(0),y,x,y,colors[g],2.0 if g=='PSP1' else 1.45)
    circ(x,y,1.15 if g=='PSP1' else .99,colors[g],white,.35)
    tx(116.25,y,f'{abs(change[g]):.2f}%',6.38,colors[g],g=='PSP1','right')
tx(86.0,45.6,'Change in mean abundance (%)',6.42)
# c and d have the same geometry. Only positive transfers appear in d.
pos={'FBA1':(10.05,56.65),'ENO2':(6.80,72.35),'RPS21A':(18.30,82.45),
     'RPP1B':(22.75,67.25),'RPP2B':(36.10,56.75),'PSP1':(46.35,69.70),'PRI1':(37.35,82.45)}
labels={'FBA1':(16.75,56.65),'ENO2':(6.80,77.35),'RPS21A':(18.30,87.25),
        'RPP1B':(20.0,61.95),'RPP2B':(44.30,56.75),'PSP1':(54.60,69.70),'PRI1':(37.35,87.25)}
radii={g:2.48 for g in G}
radii['PSP1']=3.36
real=set(map(tuple,edges[['source','target']].values))
assert len(real)==len(edges)==11
assert set(pos)==set(G)==set(edges.source)|set(edges.target)
where={('ENO2','FBA1'):(4.45,63.3),('ENO2','RPP1B'):(15.1,73.45),
       ('RPS21A','RPP1B'):(25.32,75.3),('RPP1B','RPP2B'):(32.36,65.02),
       ('PRI1','PSP1'):(46.90,78.62)}
assert {pair for pair,x in amount.items() if x>0}==set(where)
def subgraph(dx,transfers):
    def loc(g):return (pos[g][0]+dx,pos[g][1]+4.5)
    for u,v in sorted(where if transfers else real):
        if transfers:
            value=amount[u,v]*1000
            x,y=where[u,v]
            arrow(loc(u),loc(v),radii[u]+.39,radii[v]+.43,colors[u],.62+value*.44,0,8.5)
            tx(x+dx,y+4.5,f'{value:.2f}',6.45,colors[u],True)
        else:
            arrow(loc(u),loc(v),radii[u]+.44,radii[v]+.44,mid,.84,.195 if (v,u) in real else 0,7.45)
    for g in G:
        circ(*loc(g),radii[g],colors[g],white,.55)
        x,y=labels[g]
        tx(x+dx,y+4.5,g,6.5,navy if g=='PSP1' else ink,g=='PSP1')
subgraph(0,False)
subgraph(60.5,True)
# e. Each column orders the seven proteins from the highest to the lowest score.
x1,x2=134.15,168.2
tx(120.75,9.15,'Relative change',7.15,mid,True,'left')
tx(181.7,9.15,'iDOP-Rank',7.15,mid,True,'right')
order1=list(bal.prior.sort_values(ascending=False).index)
order2=list(bal.idop_rank_score.sort_values(ascending=False).index)
def link(x,y,X,Y,c,w,z):
    path=MPath([(x,y),(x+.44*(X-x),y),(X-.44*(X-x),Y),(X,Y)],[1,4,4,4])
    ax.add_patch(PathPatch(path,fc='none',ec=white,lw=w+1.85,capstyle='round',zorder=z))
    ax.add_patch(PathPatch(path,fc='none',ec=c,lw=w,capstyle='round',zorder=z+.1))
for g in G:
    y1=16.25+10.99*order1.index(g)
    y2=16.25+10.99*order2.index(g)
    c=colors[g]
    b=g=='PSP1'
    link(x1,y1,x2,y2,c,4.4 if b else 3.1,6 if b else 4)
    for x,y,offset,align,score in [(x1,y1,-2.6,'right',bal.prior[g]),(x2,y2,2.6,'left',bal.idop_rank_score[g])]:
        if x==x2 and bal.degree[g]<=58:circ(x,y,2.02,white,blue,.75,7.8)
        circ(x,y,1.35 if b else 1.11,c,white,.48,8)
        tx(x+offset,y-1.55,g,7.05,c,True,align)
        tx(x+offset,y+1.67,f'{1000*score:.2f}',6.85,ink,b,align)
circ(135.2,92.7,1.64,white,blue,.75)
circ(135.2,92.7,.90,mid,white,.0,8)
tx(138.7,92.7,'Degree ≤ 58',6.55,ink,False,'left')
fig.savefig(out/'Figure_1.pdf',dpi=600,metadata={'Title':'iDOP-Rank from measured abundance to full-network protein scores'})
fig.savefig(out/'Figure_1.png',dpi=600,facecolor='white')
fig.savefig(out/'preview.png',dpi=175,facecolor='white')
plt.close(fig)


