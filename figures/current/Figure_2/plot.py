"""Edge dependence for 248 entrants. All panel positions are in mm."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,PathPatch
from matplotlib.path import Path as Pth
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
n=pd.read_csv(P/'S11_entrants.csv')
z=pd.read_csv(P/'S11_edges.csv')
e=pd.read_csv(P/'S11_margins.csv')
assert len(n)==248 and len(z)==len(e)==1167
assert n.any_single_out.eq(n.top_out).all() and not (n.top_out&~n.all_out).any()
assert not (e.certified_retained&e.out).any()
assert (z.loc[z.flow_rank==1,'is_max_drop']).all()
W,H=178,49
dark='#142338';blue='#155B9E';pale='#DFECFA';gold='#DA5823';purple='#7751A1'
lc='#D3DCE8';grey='#65788F';plum='#A63F76'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
 'font.size':6.4,'text.color':dark,'axes.labelcolor':dark,'axes.edgecolor':grey,
 'xtick.color':dark,'ytick.color':dark,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.5,'axes.labelsize':6.35,'axes.labelpad':1.5,'xtick.major.size':2,'ytick.major.size':2,
 'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.pad':1.45,'ytick.major.pad':1.45,
 'xtick.labelsize':6.05,'ytick.labelsize':6.05,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(W/25.4,H/25.4))
def ax(x,y,w,h):return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def tx(x,y,t,s=6.35,b=False,c=dark,ha='center',**kw):
    fig.text(x/W,1-y/H,t,va='center',ha=ha,fontsize=s,fontweight='bold' if b else 'normal',color=c,**kw)
def header(x,mid,k,t):
    tx(x,2.6,k,9,True,ha='left')
    tx(mid,2.65,t,6.8,True)
def key(x,c,t):
    fig.add_artist(Line2D([x/W],[1-7.3/H],transform=fig.transFigure,marker='o',ms=3.1,c=c,ls=''))
    tx(x+1.5,7.3,t,6.08,False,c,'left')
def ticks(a):
    a.grid(axis='y',lw=.44,color=lc,zorder=-1)
    a.set_axisbelow(True)
header(.3,23.3,'a','Score and rank')
a=ax(9.9,10.1,30.5,29.8)
a.set_yscale('log');a.set_ylim(1.48,526);a.set_yticks([2,10,50,200,400],['2','10','50','200','400']);a.minorticks_off()
ticks(a)
a.set_xlim(-.125,.37);a.set_xticks([-.1,0,.15,.3],['−0.1','0','0.15','0.3'])
a.axvline(0,color=grey,ls=(0,(2,2)),lw=.5)
for neg,c in [(True,blue),(False,gold)]:
    q=n[(n.net<0)==neg]
    a.scatter(q.net,q.gain,fc=c,ec='white',lw=.17,s=7.45,alpha=.75)
a.set_ylabel('Places gained');a.set_xlabel('Net score change')
key(6.5,blue,'Loss  190');key(24.35,gold,'Gain  58')
header(42,66.5,'b','Single-edge removal')
a=ax(53,10.1,31.1,29.8)
a.set_xlim(-7,-.05);a.set_ylim(-7.3,.0);ticks(a)
a.plot([-7,0],[-7,0],ls=(0,(3,2)),lw=.75,c=grey)
a.scatter(np.log10(e.flow),np.log10(e.score_drop),s=4.2,alpha=.5,fc=blue,ec='none')
a.set_yticks([-7,-5,-3,-1]);a.set_xticks([-7,-5,-3,-1])
a.set_ylabel('log$_{10}$ score drop');a.set_xlabel('log$_{10}$ transfer')
a.text(-3.48,-2.28,'1:1',ha='center',va='center',c=grey,fontsize=6.2,rotation=43)
tx(67.6,7.3,'1,167 incoming edges',6.15,c=grey)
header(86,109,'c','Retention bound')
a=ax(95.4,10.1,33.6,29.8)
r=np.log2(e.baseline_margin/e.twice_transfer)
assert (r>0).sum()==e.certified_retained.sum()==629 and e.out.sum()==173
a.axvspan(0,14.5,fc=pale,zorder=-2)
edges=np.arange(-9.,15.,.75)
counts,bins,_=a.hist([r[e.out],r[~e.out]],bins=edges,stacked=True,color=[gold,blue],edgecolor='white',lw=.25)
a.axvline(0,ls=(0,(2,2)),lw=.62,c=grey)
a.set_xlim(-9.,14.3);a.set_xticks([-8,-4,0,4,8,12])
a.set_ylim(0,counts.max()*1.13)
a.set_ylabel('Edges');a.set_xlabel('log$_2$ (margin / twice transfer)')
key(92.2,gold,'Exit');key(104.2,blue,'Retained')
a.text(7.95,.84*a.get_ylim()[1],'629',ha='center',color=blue,fontweight='bold',fontsize=7.1)
header(131,155.6,'d','Shortlist dependence')
a=ax(132,6.05,45.8,40.9);a.set_xlim(0,1);a.set_ylim(1,0);a.axis('off')
def flow(x,y,x1,y1,h,c):
    v=[(x,y),(.49,y),(.5,y1),(x1,y1),(x1,y1+h),(.5,y1+h),(.49,y+h),(x,y+h),(x,y)]
    a.add_patch(PathPatch(Pth(v,[1,4,4,4,2,4,4,4,79]),fc=c,alpha=.38,ec='none'))
def txt(x,y,t,ha='center',b=False,c=dark,s=6.05):
    a.text(x,y,t,fontsize=s,ha=ha,va='center',weight='bold' if b else 'normal',color=c,linespacing=1.12)
q=np.array([[((n.net<0)==neg)[test].sum() for test in [~n.all_out,n.all_out&~n.top_out,n.top_out]] for neg in [True,False]])
assert q.tolist()==[[99,50,41],[1,28,29]]
sc=.80/len(n);l=.245;rr=.655
starts=[.115,.115+sc*190+.05];ends=[.09,.09+sc*100+.056,.09+sc*178+.112]
for j,(y0,c) in enumerate(zip(starts,[blue,gold])):
    v=q[j].sum()
    txt(l-.04,y0+sc*v/2,('Loss' if j==0 else 'Gain')+'\n'+str(v),'right',True,c,6.2)
    a.add_patch(Rectangle((l-.018,y0),.018,sc*v,fc=c))
    for k in range(3):
        dy=sc*q[j,k]
        flow(l,y0,rr,ends[k]+sc*q[:j,k].sum(),dy,c)
        y0+=dy
for j,(y,c,t) in enumerate(zip(ends,[blue,purple,plum],['Retained','Joint only','Single'])):
    v=q[:,j].sum()
    a.add_patch(Rectangle((rr,y),.018,sc*v,fc=c))
    txt(rr+.038,y+sc*v/2,t+'\n'+str(v),'left',True,c,6.1)
txt(.175,.027,'Net score',s=6.03)
txt(.79,.027,'Edge removal',s=6.03)
fig.savefig(P/'Figure_2.pdf',metadata={'Title':'Score balance and the effect of deleting incoming edges'})
fig.savefig(P/'Figure_2.png',dpi=600)
fig.savefig(P/'preview.png',dpi=210)
