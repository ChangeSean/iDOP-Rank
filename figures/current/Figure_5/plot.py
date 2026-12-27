"""Figure 5. Recreate the modular benchmark from the adjacent data files."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as Poly
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import zscore
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import leaves_list,linkage
import networkx as nx
P=Path(__file__).resolve().parent
O=P
x=np.load(P/'example.npz')
g=np.load(P/'S10_modular_picks.npz')
s=pd.read_csv(P/'S10_modular.csv')
p=s[s.panel.eq('Modular_inferred')]
t=p[p.endpoint.eq('all')].set_index('method')
u=p[p.endpoint.eq('complementary')].set_index('method')
base='iDOP-Rank'
ms=['Input','PPR','RL','nRL','NP','RWR','DADA-C',base]
top=['Two more hubs','Degree in pool','PageRank']
allm=top+ms
old=pd.read_csv(P/'S1_blocks.csv')
cnt={}; tot={}; h={}
for m,k in zip(top,['degree_extension','degree_in_pool','pagerank']):
    cnt[m]=old['inferred_'+k+'_hits'].to_numpy()
    tot[m]=cnt[m].sum()
    controls=pd.read_csv(P/'S1_summary.csv')
    assert tot[m]==controls[(controls.method==k)&(controls.scoring_graph=='inferred')].true_low_hits.iloc[0]
for m in ms:
    ids=g['inferred_ids'][:,list(g['methods']).index(m)]
    assert len(ids)==8000 and (ids[:,0]!=ids[:,1]).all()
    sel=np.zeros((8000,80),bool)
    np.put_along_axis(sel,ids,True,axis=1)
    h[m]=sel & g['truth']
    cnt[m]=h[m].reshape(80,-1).sum(1)
    tot[m]=cnt[m].sum()
    assert tot[m]==t.at[m,'hits']
    assert (h[m]&g['outside_both']).sum()==u.at[m,'hits']
    for d in t,u:
        r=d.loc[m]
        assert abs((d.at[base,'hits']-r.hits)/80-r.gain_per_200)<1e-8
s1=pd.read_csv(P/'S1_transfer_summary.csv').set_index('status')
flow={'added':h[base]&~h['Input'],'retained':h[base]&h['Input'],'lost':h['Input']&~h[base]}
for k,v in flow.items():
    assert v.sum()==s1.at[k,'true_low_hits']
    assert (v&g['outside_both']).sum()==s1.at[k,'outside_both_hits']
groups=np.random.default_rng(np.random.SeedSequence([71943,int(g['seed'][0])]).spawn(4)[0])
cl=groups.permutation(np.repeat(np.arange(4),20))
adj=groups.random((80,80))<np.where(cl[None,:]==cl[:,None],.075,.015)
np.fill_diagonal(adj,False)
seq=groups.permutation(80)
adj[np.roll(seq,-1),seq]=True
assert np.array_equal(adj,x['A'])
ink='#182538';slate='#526783';light='#DCE4EE';shade='#F0F4FA'
blue='#2064AB';navy='#113C73';sky='#83B5DF';orange='#D75024';amber='#EE9E24'
purple='#7048A1';pink='#A34278';lilac='#B09ACF';white='#FFFFFF'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
 'font.size':6.45,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':slate,
 'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.5,'axes.labelsize':6.45,'axes.labelpad':1.5,'xtick.major.size':2,'ytick.major.size':2,
 'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.pad':1.5,'ytick.major.pad':1.5,
 'xtick.labelsize':6.15,'ytick.labelsize':6.15,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
W,H=178,108
def ax(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def tx(x,y,v,fs=6.45,wt=False,c=ink,ha='center',**kw):
    return fig.text(x/W,1-y/H,v,fontsize=fs,fontweight='bold' if wt else 'normal',color=c,ha=ha,va='center',**kw)
def tag(x,y,v):tx(x+.35,y+2.45,v,9.1,True,ink,'left')
def title(x,y,v):tx(x,y+2.6,v,6.95,True)
def symbol(x,y,c,txt,marker='o',size=3.6,fs=6.15):
    pt=Line2D([x/W],[1-y/H],ls='',transform=fig.transFigure,marker=marker,mfc=c,mec=c,ms=size,mew=.32)
    fig.add_artist(pt)
    tx(x+1.57,y,txt,fs,False,ink,'left')
def col(m):
    if m==base:return blue
    if m.startswith('DADA'):return purple
    if m in top:return orange
    if m=='Input':return '#3C526C'
    return '#6489B3'
def normaxes(a):
    a.set_xlim(0,1);a.set_ylim(1,0);a.axis('off')
def net(xx,yy,ww,hh):
    a=ax(xx,yy,ww,hh);normaxes(a)
    N=nx.from_numpy_array(adj.T,create_using=nx.DiGraph)
    centers=np.array([[.24,.245],[.762,.237],[.246,.763],[.76,.757]])
    xy=np.zeros((80,2))
    for j,center in enumerate(centers):
        ids=np.flatnonzero(cl==j)
        A=N.subgraph(ids).to_undirected()
        pos=nx.spring_layout(A,seed=13+j,k=.63,iterations=100)
        unit=np.array([pos[i] for i in ids])
        unit-=unit.mean(0)
        # Spread neighbouring nodes within a module while keeping intermodule links visible.
        unit/=np.linalg.norm(unit,axis=1).max()
        r=np.linalg.norm(unit,axis=1)[:,None]
        unit=unit/np.maximum(r,1e-6)*(r**.65)
        for n in range(85):
            dv=unit[:,None,:]-unit[None,:,:]
            r=np.maximum(np.linalg.norm(dv,axis=2),1.e-9)
            unit+=.24*((np.maximum(.258-r,0)/r)[:,:,None]*dv).sum(axis=1)
            unit/=np.maximum(np.linalg.norm(unit,axis=1)[:,None],1)
        xy[ids]=center+.216*unit
    for j,center in enumerate(centers):
        a.add_artist(plt.Circle(center,.246,fc=['#EDF4FC','#F3F3FA','#F4F3FA','#EDF4FC'][j],ec='none',zorder=-3))
    ed=np.array(list(N.edges()))
    for same,color,alpha,width in [(False,'#758BA6',.42,.00185),(True,'#506F92',.80,.00255)]:
        pairs=ed[(cl[ed[:,0]]==cl[ed[:,1]])==same]
        f=xy[pairs[:,0]]
        d=xy[pairs[:,1]]-f
        unit=d/np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-9)
        vec=d-.024*unit
        a.quiver(*(f+.006*unit).T,*vec.T,angles='xy',scale_units='xy',scale=1,width=width,headwidth=5.9,headlength=7.2,headaxislength=6.1,color=color,alpha=alpha,zorder=-1)
    rep=np.isin(np.arange(80),x['reporters']);hit=g['truth'][0]
    for mask,c,m,size in [(~rep&~hit,blue,'o',11.5),(rep,purple,'s',21),(hit,orange,'D',25)]:
        a.scatter(*xy[mask].T,marker=m,s=size,c=c,lw=.4,edgecolors='white',zorder=4)
    symbol(xx-.4,yy+hh+2.55,blue,'Node')
    symbol(xx+9.4,yy+hh+2.55,purple,'Reporter','s')
    symbol(xx+22.8,yy+hh+2.55,orange,'Low-degree hit','D')
def matrix(xx,yy,w,hh):
    mat=zscore(np.log2(x['x']),axis=0).T
    ids=np.hstack([np.flatnonzero(cl==j)[leaves_list(linkage(pdist(mat[cl==j]),'average',optimal_ordering=True))] for j in range(4)])
    js=np.hstack([np.flatnonzero(x['z']==j)[leaves_list(linkage(pdist(mat[:,x['z']==j].T),'average',optimal_ordering=True))] for j in [False,True]])
    cmap=LinearSegmentedColormap.from_list('abundance',['#133F82','#5794CD','#FAF9F5','#FBA66B','#AD274B'])
    a=ax(xx,yy,w,hh);a.imshow(mat[ids][:,js],vmin=-2.5,vmax=2.5,aspect='auto',interpolation='nearest',cmap=cmap)
    a.axvline(59.5,lw=1,c='white')
    for j in [19.5,39.5,59.5]:a.axhline(j,c='white',lw=.67)
    a.axis('off')
    for j,(label,color) in enumerate([('Control',navy),('Exposed',orange)]):
        tx(xx+(.25+.5*j)*w,yy+hh+2.17,label,6.2,True,color)
    a=ax(xx+7.5,yy+hh+4.8,w-15,1.38)
    a.imshow(np.arange(256)[None,:],aspect='auto',cmap=cmap);a.axis('off')
    tx(xx+5.,yy+hh+5.45,'−2.5',6.0);tx(xx+w-5.,yy+hh+5.45,'2.5',6.0)
def top_left():
    tag(0,0,'a');title(22,0,'Generating network')
    net(2.5,5.55,39.1,38.65)
    tag(44.1,0,'b');title(64.5,0,'80 nodes × 120 samples')
    matrix(45.5,6.0,35.3,35.2)
def ridge():
    tag(84,0,'c');title(131.4,0,'True low-degree hits per block')
    a=ax(104.2,5.1,61.1,38.7)
    tx(171.4,2.6,'Total',6.45,True)
    a.set_xlim(-.8,69);a.set_ylim(10.7,-.75)
    a.set_yticks([]);a.spines['left'].set_visible(False)
    for val in [0,20,40,60]:a.axvline(val,lw=.4,color=light,zorder=-1)
    a.set_xticks([0,10,20,30,40,50,60])
    for j,m in enumerate(allm):
        co=col(m)
        baseline=j+.39
        b=np.bincount(cnt[m],minlength=70)
        y=gaussian_filter1d(b.astype(float),1.25,mode='reflect')
        xx=np.arange(len(y))
        v=baseline-.88*y/y.max()
        ok=(xx>=cnt[m].min()-3)&(xx<=cnt[m].max()+3)
        a.fill_between(xx[ok],v[ok],baseline,fc=co,alpha=.82 if m==base else .39)
        a.plot(xx[ok],v[ok],c=co,lw=.75)
        a.plot([np.median(cnt[m])]*2,[baseline-.78,baseline],lw=1.06,c=co if m!=base else navy)
        a.text(-3,j+.04,m,ha='right',va='center',fontsize=6.18,weight='bold' if m==base else 'normal',color=co if m in top+[base] else ink)
        a.text(76.1,j+.04,f'{tot[m]:,}',ha='center',va='center',fontsize=6.22,weight='bold' if m==base else 'normal',color=co if m in top+[base] else ink)
def scatter(xx,yy,w,hh):
    a=ax(xx,yy,w,hh)
    a.set_xlim(3896,3974);a.set_ylim(3590,3817)
    a.set_xticks([3900,3920,3940,3960]);a.set_yticks([3600,3650,3700,3750,3800])
    a.grid(c=light,lw=.42);a.set_axisbelow(True)
    a.set_xlabel('True low-degree hits');a.set_ylabel('Complementary hits')
    coords={'PPR':(9,6),'DADA-C':(0,10),'RL':(-1,-10),'nRL':(12,-5),
            'Input':(-11,7),'RWR':(3,-10),'NP':(-10,4),base:(0,0)}
    for m in ms:
        x0=t.at[m,'hits'];y0=u.at[m,'hits']
        c=col(m)
        if m==base:c=blue
        if m=='Input':c=navy
        marker='D' if m==base else 's' if m.startswith('DADA') else 'o'
        a.scatter(x0,y0,c=c,s=31 if m==base else 30 if m=='Input' else 7 if m=='nRL' else 19,edgecolors=white,lw=.55,zorder=4,marker=marker)
        if m==base:
            a.annotate(m,(x0,y0),xytext=(3972,3802),textcoords='data',va='center',ha='right',color=c,fontsize=6.3,weight='bold',arrowprops={'arrowstyle':'-','lw':.52,'color':c,'shrinkB':3})
        else:
            dx,dy=coords[m]
            a.annotate(m,(x0,y0),xytext=(dx,dy),textcoords='offset points',va='center',ha='center',fontsize=6.1,
              color=purple if m.startswith('DADA') else ink,arrowprops={'arrowstyle':'-','lw':.48,'color':c,'shrinkB':2.35,'shrinkA':.6})
def overlaps():
    tag(58.6,51,'e');title(86.7,51,'Overlap of true hits')
    names=[base,'RL','Input','nRL','NP','RWR','PPR','DADA-C']
    m=np.stack([h[k].ravel() for k in names]).astype(int)
    shared=m@m.T;un=shared.diagonal()[:,None]+shared.diagonal()[None,:]-shared
    J=shared/un
    assert (shared[0]==np.array([3966,3893,3641,3653,3635,3480,3362,3559])).all()
    check=pd.read_csv(O/'Hit_overlap.csv',index_col=0)
    assert list(check.index)==list(check.columns)==names
    np.testing.assert_allclose(J,check.to_numpy(),atol=5.1e-9,rtol=0)
    cm=LinearSegmentedColormap.from_list('jac',['#F3F1F7','#CDC4E7','#9D8CCD','#6658A2','#3A3282'])
    a=ax(62.3,57.1,40.5,40.5);a.set_xlim(-.5,7.5);a.set_ylim(7.5,-.5);a.axis('off')
    for i in range(8):
        for j in range(i):
            v=J[i,j];color=cm((v-.60)/.40)
            a.add_patch(Rectangle((j-.48,i-.48),.96,.96,fc=color,lw=0))
            a.text(j,i,f'{100*v:.0f}',ha='center',va='center',color=white if v>.825 else ink,fontsize=6.02)
        a.text(i-.36,i,names[i],ha='left',va='center',color=blue if i==0 else ink,weight='bold' if i==0 else 'normal',fontsize=6.05)
    tx(97.5,60,'Jaccard (%)',6.15)
    a=ax(90,63.1,15,1.55);a.imshow(np.arange(256)[None,:],cmap=cm,aspect='auto');a.axis('off')
    for x0,l in zip([90,97.5,105],['60','80','100']):tx(x0,66.6,l,6)
    tx(81.3,101.25,'Shared / union',6.2,c=slate)
def intervals(xx,yy,w,hh):
    a=ax(xx,yy,w,hh)
    a.set_xlim(-1,2.7);a.set_ylim(6.58,-.55);a.set_xticks([-1,0,1,2])
    a.set_yticks(range(7),ms[:-1],fontsize=6.1)
    a.tick_params(axis='y',length=0);a.spines['left'].set_visible(False)
    for j in [1,3,5]:a.axhspan(j-.5,j+.5,color='#F0F4FA',zorder=-1)
    a.axvline(0,color=slate,lw=.75,ls=(0,(2,2)),zorder=1)
    for i,m in enumerate(ms[:-1]):
        for src,c,marker,dy in [(t,blue,'o',-.153),(u,purple,'s',.153)]:
            r=src.loc[m];v=r.gain_per_200
            a.errorbar(v,i+dy,xerr=[[v-r.pointwise_lo],[r.pointwise_hi-v]],fmt=marker,ms=3.1,mfc=c,mec='white',mew=.3,ecolor=c,lw=.84,zorder=4)
    a.set_xlabel('Gain per 200 places')
def finish():
    fig.savefig(O/'Figure_5.pdf',dpi=600,metadata={'Title':'Recovery of true low-degree hits in modular networks'})
    fig.savefig(O/'Figure_5.png',dpi=600)
    fig.savefig(O/'preview.png',dpi=177)
    plt.close(fig)
def draw():
    global fig
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    top_left();ridge()
    tag(0,51,'d');title(29,51,'Recovery across methods')
    scatter(12.55,58.1,43.15,40.3)
    overlaps()
    tag(114.9,51,'f');title(147.65,51,'Paired differences')
    symbol(129.7,57.75,blue,'True low-degree');symbol(154.15,57.75,purple,'Complementary','s')
    intervals(130,60.75,46.1,37.85)
    finish()


if __name__=='__main__':
    draw()
