"""Figure 2. Paired low-degree nominations in simulated perturbation networks."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from scipy.stats import zscore
import sys
O=Path(__file__).resolve().parent
D=np.load(O/'recalculated.npz');X=np.load(O/'example.npz')
s=pd.read_csv(O/'S1_summary.csv')
a=s[s.scoring_graph=='inferred'].set_index('method')
b=s[s.scoring_graph=='generating'].set_index('method')
blocks=pd.read_csv(O/'S1_blocks.csv').set_index('block')
dark='#182033'; blue='#2168A7'; purple='#7754AD'; amber='#F5A517';orange='#DD5624';wine='#BC327A'
pale='#E1E7F0';light='#CBD4E1'; muted='#718498'
plt.rcParams.update({'font.family':'Arial' if sys.platform=='win32' else 'Liberation Sans','font.size':6.5,
    'axes.labelsize':6.5,'xtick.labelsize':6.35,'ytick.labelsize':6.35,'axes.spines.right':False,'axes.spines.top':False,
    'axes.linewidth':.53,'axes.edgecolor':dark,'text.color':dark,'xtick.color':dark,'ytick.color':dark,
    'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2,'ytick.major.size':2,
    'xtick.major.pad':1.4,'ytick.major.pad':1.4,'axes.labelpad':1.9,'pdf.fonttype':42,'ps.fonttype':42})
W=178/25.4; ratio=108/178
fig=plt.figure(figsize=(W,W*ratio))
def ax(x,y,w,h):return fig.add_axes([x,y,w,h])
def lab(x,y,t,**kw):fig.text(x,y,t,ha='center',va='center',**kw)
def tag(x,y,t):fig.text(x,y,t,ha='left',va='top',fontsize=9.0,fontweight='bold')
def symbol(x,y,c,marker='s',size=4.1,hollow=False):
    fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker=marker,ms=size,mec=c,markeredgewidth=.64 if hollow else 0,mfc='white' if hollow else c,ls=''))
def legend(x,y,c,txt,m='s',size=4.4):
    symbol(x,y,c,m,size)
    fig.text(x+.009,y,txt,ha='left',va='center',fontsize=6.25)
tag(.003,.994,'a');tag(.506,.994,'b')
for x,l in zip([.003,.299,.515,.747],'cdef'):tag(x,.491,l)
lab(.149,.956,'Generating network',fontweight='bold');lab(.39,.956,'80 nodes × 120 samples',fontweight='bold')
A=X['A'];G=nx.from_numpy_array(A.T,create_using=nx.DiGraph)
pos=nx.spring_layout(G.to_undirected(),seed=145,iterations=130)
w=ax(.018,.578,.256,.35);w.axis('off')
eidx=np.array(list(G.edges()))
p=np.array([pos[v] for v in range(80)])
w.set_xlim(p[:,0].min()-.07,p[:,0].max()+.07);w.set_ylim(p[:,1].min()-.07,p[:,1].max()+.07)
delta=p[eidx[:,1]]-p[eidx[:,0]]
w.quiver(*p[eidx[:,0]].T,*delta.T,angles='xy',scale_units='xy',scale=1,width=.00265,color='#98ACC8',alpha=.6,headlength=5.4,headwidth=4.0,headaxislength=5.4)
for ids,c,marker,size in [(~np.isin(np.arange(80),X['reporters'])&~D['truth'][0],blue,'o',9),(X['reporters'],purple,'s',23),(D['truth'][0],orange,'D',24)]:
    w.scatter(*p[ids].T,c=c,marker=marker,s=size,edgecolors='white',lw=.45,zorder=4)
H=X['x'];z=X['z'];order=np.argsort(z,kind='stable')
mat=zscore(np.log2(H),axis=0)[order].T
cmap=LinearSegmentedColormap.from_list('matrix',['#20488A','#4189C0','#F9F7F1','#FDB05B','#B9344C'])
w=ax(.292,.601,.195,.313);w.imshow(mat,aspect='auto',cmap=cmap,vmin=-2.5,vmax=2.5,interpolation='nearest')
w.axvline(59.5,color='white',lw=1);w.axis('off')
lab(.339,.581,'Control');lab(.438,.581,'Exposed')
legend(.027,.536,blue,'Target','o');legend(.092,.536,purple,'Reporter');legend(.171,.536,orange,'Low-degree hit','D',4.5)
w=ax(.326,.528,.127,.016);w.imshow(np.arange(256)[None,:],cmap=cmap,aspect='auto');w.axis('off')
lab(.307,.536,'−2.5',fontsize=6.0);lab(.468,.536,'2.5',fontsize=6.0)
summary=pd.read_csv(O/'S1_transfer_summary.csv').set_index('status')
change=pd.read_csv(O/'S1_transfer_blocks.csv').set_index('block')
a=a.copy()
for col in ['true_low_hits','other_hits','misses']:
    a.loc['input',col]=summary.loc['initial',col]
a.loc['input','idop_only']=summary.loc['added','true_low_hits']
a.loc['input','other_only']=summary.loc['lost','true_low_hits']
a.loc['input','shared_with_idop']=summary.loc['retained','true_low_hits']
blocks['inferred_input_hits']=change['initial']
order=['degree_extension','degree_in_pool','pagerank','ppr','symmetric','input','idop_rank']
names=['Two more hubs','Degree in pool','PageRank','PPR','RL','Input alone','iDOP-Rank']
ys=np.arange(7)[::-1]
w=ax(.643,.610,.288,.316)
cm=LinearSegmentedColormap.from_list('counts',['#EBEFF7','#90C2E5','#276DB6','#153064'])
mx=int(np.ceil(blocks.max().max()/4)*4)
for y,m in zip(ys,order):
    data=blocks['inferred_'+m+'_hits'].values
    assert data.sum()==a.at[m,'true_low_hits']
    w.imshow(data[None,:],vmin=0,vmax=mx,cmap=cm,extent=(.5,80.5,y-.422,y+.422),aspect='auto',interpolation='nearest')
    w.text(86,y,format(int(a.loc[m,'true_low_hits']),','),va='center',ha='center',weight='bold' if m=='idop_rank' else 'normal')
w.set_ylim(-.5,6.5);w.set_xlim(.5,80.5)
w.set_yticks(ys,names);w.set_xticks([1,20,40,60,80]);w.set_xlabel('Block of 100 networks')
w.get_yticklabels()[-1].set_fontweight('bold')
w.spines['left'].set_visible(False);w.tick_params(axis='y',length=0,pad=3)
lab(.970,.956,'Total',fontweight='bold')
lab(.685,.956,'Low-degree hits per block',fontsize=6.55,fontweight='bold')
w=ax(.799,.948,.108,.016);w.imshow(np.arange(mx)[None,:],cmap=cm,aspect='auto');w.axis('off')
lab(.789,.956,'0',fontsize=6.15);lab(.921,.956,f'{mx}',fontsize=6.15)
# Outcome composition and paired overlaps. Panels c and d share the method labels.
w=ax(.109,.115,.177,.295)
for y,m in zip(ys,order):
    row=a.loc[m];left=0
    for l,c in zip(['true_low_hits','other_hits','misses'],[amber,purple,pale]):
        w.barh(y,row[l],height=.68,left=left,color=c)
        left+=row[l]
    assert left==16000
w.set_ylim(-.5,6.5);w.set_yticks(ys,names);w.tick_params(axis='y',length=0,pad=3)
w.get_yticklabels()[-1].set_fontweight('bold')
w.spines['left'].set_visible(False)
w.set_xlim(0,16000);w.set_xticks([0,4000,8000,12000,16000],['0','4k','8k','12k','16k']);w.set_xlabel('Supplementary places')
legend(.044,.465,amber,'True low-degree hit');legend(.172,.465,purple,'Other hit');legend(.244,.465,pale,'Miss')
lab(.411,.465,'Low-degree hits',fontweight='bold')
w=ax(.31,.115,.19,.295)
for y,m in zip(ys[:-1],order):
    row=a.loc[m]
    w.axhline(y-.5,c=pale,lw=.45)
    if m=='input':w.axhspan(y-.5,y+.5,color='#EBF2FA',zorder=-1)
    for j,(key,c) in enumerate(zip(['idop_only','shared_with_idop','other_only'],[blue,purple,orange])):
        v=row[key]
        if v>0:w.scatter(j,y,s=3+v/55,c=c,edgecolors='none')
        w.text(j+.18,y,f'{v:,.0f}',va='center',ha='left',weight='bold' if m=='input' else 'normal',fontsize=6.30)
w.set_ylim(-.5,6.5);w.set_xlim(-.21,2.82);w.axis('off')
for xx,txt in zip([.338,.404,.466],['iDOP-Rank\nonly','Shared','Other\nonly']):
    lab(xx,.100,txt,linespacing=1,fontsize=6.15)
# Panel e. Each paired unit is an entire network with both low-degree slots.
paired=pd.read_csv(O/'S1_complementary_pairs.csv').set_index('comparator').loc[['Input','PPR','RL']]
assert paired.idop_hits.eq(summary.loc['final','outside_both_hits']).all()
np.testing.assert_array_equal(paired.comparator_hits,[summary.loc['initial','outside_both_hits'],
                                     a.at['ppr','outside_both'],a.at['symmetric','outside_both']])
np.testing.assert_allclose(paired.per_200,(paired.idop_hits-paired.comparator_hits)/80)
assert paired.at['Input','difference']==summary.loc['added','outside_both_hits']-summary.loc['lost','outside_both_hits']
lab(.640,.465,'Complementary hits',fontsize=6.5,fontweight='bold')
lab(.875,.465,'All low-degree hits',fontsize=6.5,fontweight='bold')
w=ax(.577,.115,.164,.287)
w.set_ylim(-.49,2.8);w.set_xlim(-.54,2.79)
w.set_xticks([0,1,2]);w.set_yticks([2,1,0],['Input','PPR','RL'])
w.spines['left'].set_visible(False);w.tick_params(axis='y',length=0,pad=2)
w.axvline(0,color=muted,ls=(0,(2,2)),lw=.70,zorder=2)
for y,r in zip([2,1,0],paired.itertuples()):
    if y==2: w.axhspan(1.58,2.66,color='#EBF2FA',zorder=0)
    v,l,h=r.per_200,r.lo_95_pointwise,r.hi_95_pointwise
    w.errorbar(v,y,xerr=[[v-l],[h-v]],marker='o',ms=4.6,mfc=blue,mec=blue,mew=.90,c=blue,lw=1.18,capsize=2.6,zorder=4)
    txt=Decimal(str(v)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
    w.text(v,y+.31,f'{txt:+.2f}',ha='center',va='center',fontweight='bold',fontsize=6.35,color=blue)
lab(.648,.042,'Gain per 200 places',fontsize=6.3)
# Panel f. All low-degree hits, including those already on a topology list.
w=ax(.784,.115,.202,.254)
w.axvline(0,color=muted,ls=(0,(2,2)),lw=.7)
for y,m in zip([2.33,.90],['ppr','symmetric']):
    for z0,dy,c,mk in [(a,.19,blue,'o'),(b,-.19,wine,'s')]:
        r=z0.loc[m]
        w.errorbar(r.diff_per_two*100,y+dy,xerr=[[(r.diff_per_two-r.lo)*100],[(r.hi-r.diff_per_two)*100]],marker=mk,ms=3.9,mfc=c if z0 is a else 'white',mec=c,mew=.78,c=c,lw=.92,capsize=1.85)
        rounded=(Decimal(str(r.diff_per_two))*100).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
        plusminus=f'{rounded:+.2f}'.replace('-','−')
        w.text(19.7 if r.diff_per_two>.10 else r.diff_per_two*100+1.62,y+dy,plusminus,ha='right' if r.diff_per_two>.10 else 'left',va='center',color=c,fontsize=6.15)
    w.text(10.5,y+.52,'PPR' if m=='ppr' else 'RL',va='center',ha='center',fontsize=6.48,fontweight='bold')
w.set_ylim(.21,3.15);w.set_yticks([]);w.set_xlim(-5.6,26.4);w.spines['left'].set_visible(False)
w.set_xticks([-5,0,10,20],['−5','0','10','20']);w.xaxis.set_tick_params(labelsize=6.2)
lab(.880,.042,'Gain per 200 places',fontsize=6.3)
legend(.788,.409,blue,'Inferred','o',4.1)
symbol(.865,.409,wine,'s',3.8,True);fig.text(.875,.409,'Generating graph',fontsize=6.15,va='center')
fig.savefig(O/'Figure_2.png',dpi=600)
fig.savefig(O/'Figure_2.pdf',dpi=600,metadata={'Title':'Low-degree knockout recovery in 8,000 independent simulations'})
fig.savefig(O/'preview.png',dpi=175)
plt.close(fig)

