"""Export the vector robustness figure and a 200 dpi inspection copy."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
G=pd.read_csv(root/'conditions.csv').query("series=='replication' and panel=='fixed'")
H=pd.read_csv(root/'factor_summary.csv').query("series=='replication' and panel=='fixed' and factor=='all'").iloc[0]
C=pd.read_csv(root/'pool_cross.csv').query("series=='replication'").pivot(index='pool_n',columns='scoring_n',values='mean_hits')*200
ink='#182233'; line='#97A4B4'; blue='#255D9D'; purple='#734991'; orange='#C04D27'
mpl.rcParams.update({'font.family':'Arial','font.size':7.1,'text.color':ink,'axes.labelcolor':ink,
'axes.linewidth':.55,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':line,
'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.width':.5,'ytick.major.width':.5,
'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
W,Ht=183,148
fig=plt.figure(figsize=(W/25.4,Ht/25.4))
def text(x,y,t,ha='left',size=7.15,bold=False,col=ink,angle=0):
    return fig.text(x/W,1-y/Ht,t,ha=ha,va='center',rotation=angle,color=col,
                    fontsize=size,fontweight='bold' if bold else 'normal')
def axis(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/Ht,w/W,h/Ht])
def rect(x,y,w,h,fc,ec='none',lw=.5):
    fig.add_artist(Rectangle((x/W,1-(y+h)/Ht),w/W,h/Ht,facecolor=fc,edgecolor=ec,lw=lw,
                  transform=fig.transFigure,zorder=1))
def heading(x,y,letter,txt):
    text(x,y,letter,size=9.9,bold=True)
    text(x+5.8,y,txt,size=8,bold=True)
def shade(z,palette):
    return LinearSegmentedColormap.from_list('cells',palette)(np.clip(z,0.,1.))
def pair(y,letter,title,field,palette):
    heading(1,y,letter,title)
    text(1.9,y+21,'Graph samples',ha='center',angle=90)
    for j,n in enumerate((60,120,240)):
        text(14.3,y+13.8+7.55*j,str(n),ha='right')
    for k,density in enumerate((.5,1.,2.)):
        x=16.4+55.7*k
        label=['Sparse','Reference density','Dense'][k]
        text(x+26.8,y+5.9,label,ha='center',bold=True)
        rect(x,y+8,53.6,.22,'#9AACBF')
        for i,noise in enumerate((.5,1.,2.)):
            xx=x+i*17.95
            text(xx+8.77,y+35.45,['0.5×','1×','2×'][i],ha='center')
            for j,n in enumerate((60,120,240)):
                value=int(G.query('fit_n==@n and density_mult==@density and noise_mult==@noise')[field].iloc[0])
                q=(value-20)/105
                yy=y+10.23+j*7.55
                rect(xx,yy,17.56,7.14,shade(q,palette))
                text(xx+8.78,yy+3.56,str(value),ha='center',size=7.7,bold=True,col='white' if q>.58 else ink)
    text(98.9,y+40.1,'Measurement noise (relative s.d.)',ha='center')
pair(2.5,'a','Low-degree knockout hits per 400 supplementary places','idop_rank_total',['#F1F5FA','#88B7DE','#163F7B'])
pair(47.5,'b','iDOP-Rank hits outside both degree and PageRank lists','outside_hits_total',['#F6F3FA','#B39CCF','#4E267E'])
heading(1,93.5,'c','iDOP-Rank minus comparator')
heading(114.0,93.5,'d','Hits by pool and scoring graph')
items=[('degree_in_pool','Degree in pool'),('pagerank','PageRank'),('expected_random','Random in pool'),
       ('degree_extension','Two more hubs'),('ppr','Personalized PR'),('symmetric','Undirected')]
ax=axis(29.2,100.9,68,34.4)
ax.set_xlim(-7,91); ax.set_ylim(5.6,-.6)
ax.spines[['left','right','top']].set_visible(False)
ax.axvline(0,color='#8E98AB',dashes=[2,2],lw=.68)
ax.set_yticks(range(6),[s for k,s in items]);ax.tick_params(axis='y',length=0,pad=2)
ax.set_xticks([0,20,40,60,80])
ax.grid(axis='x',color='#DFE5EC',lw=.43);ax.set_axisbelow(True)
ax.set_xlabel('Paired difference per 400 places',labelpad=2)
text(104.4,98.8,'Wins',ha='center',bold=True)
for i,(m,label) in enumerate(items):
    key='vs_'+m
    avg,lo,hi=[H[key+t]*200 for t in ('','_lo','_hi')]
    c=blue if i<3 else (purple if i>3 else orange)
    ax.plot([lo,hi],[i,i],color=c,lw=1.25)
    ax.plot(avg,i,'o',ms=4.65,mec='white',mew=.5,color=c)
    text(104.4,100.9+34.4*(i+.6)/6.2,str(int((G[key]>0).sum()))+'/27',ha='center')
text(156.4,99.1,'Scoring graph n',ha='center')
text(116.7,121.8,'Pool graph n',ha='center',angle=90)
for i,n in enumerate(C.index):
    text(129.1,111.5+10.8*i,str(n),ha='right')
    text(139+17.3*i,103.7,str(n),ha='center')
    for j,q in enumerate(C.columns):
        v=C.loc[n,q]
        f=(v-58)/48
        rect(130.62+17.3*j,106.35+10.8*i,16.88,10.3,shade(f,['#EFF4F9','#96B9DC','#214D87']))
        text(139.06+17.3*j,111.5+10.8*i,f'{v:.1f}',ha='center',bold=True,col='white' if f>.56 else ink,size=7.6)
text(156.4,143.8,'Mean hits per 400 places',ha='center')
fig.savefig(root/'robustness.pdf',metadata={'Title':'iDOP-Rank in 27 simulated settings'})
fig.savefig(root/'robustness.png',dpi=200)
plt.close(fig)
