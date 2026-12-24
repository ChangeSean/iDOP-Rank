"""Figure 3. Network schematics with separate comparisons to PPR and regularized Laplacian smoothing. Render with Python using NumPy, pandas, Matplotlib and Arial."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch,Rectangle,Polygon,Circle
P=Path(__file__).resolve().parent
read=lambda fn: pd.read_csv(P/('S9_'+fn+'.csv'))
sc=read('screen').set_index(['structure','reporters','regime'])
rep=read('repeat').set_index(['structure','reporters','regime'])
cf=read('confirmation_contrasts').set_index('contrast')
rt=read('confirmation').set_index('method')
cases=np.load(P/'examples.npz')
assert sc.networks.eq(240).all() and len(sc)==8 and len(rep)==2 and len(cf)==10 and len(rt)==12 and rep.networks.eq(2000).all()
np.testing.assert_allclose(sc.minimum,sc[['vs_symmetric','vs_ppr']].min(axis=1))
np.testing.assert_allclose(rt.hits/80,rt.per_200)
W,H=178,134.1
b='#1764A3'; v='#7550AB';ink='#172942'; slate='#516882'
org='#DC5221'; wine='#AB3270';gray='#AFBFD2'; light='#E1E9F3'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':6.5,'pdf.fonttype':42,'pdf.compression':9,'axes.unicode_minus':True,'savefig.facecolor':'white'})
fig=plt.figure(figsize=(W/25.4,H/25.4))
a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,W),ylim=(H,0));a.axis('off')
def T(x,y,t,s=6.4,c=ink,k=False,h='center',**kw):
    a.text(x,y,t,ha=h,va='center',fontsize=s,color=c,weight='bold' if k else 'normal',zorder=11,**kw)
def label(x,y,l):T(x,y,l,8.8,ink,True,'left')
def line(x,y,u,w,c=gray,l=.5,z=2,**kw):
    a.plot([x,u],[y,w],c=c,lw=l,solid_capstyle='round',zorder=z,**kw)
def box(x,y,w,h,c,ec='none',lw=.5,z=2):
    a.add_patch(Rectangle((x,y),w,h,fc=c,ec=ec,lw=lw,zorder=z))
def node(x,y,c=b,s=10,ec='white',lw=.33,z=6):
    a.scatter(x,y,c=c,s=s,edgecolors=ec,lw=lw,zorder=z)
def delta(t,sign=True):
    d=Decimal(str(float(t))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
    return (('+' if sign and d>0 else '')+str(d)).replace('-','−')
def arrow(x,y,u,w,c,l=.6,size=4):
    a.add_patch(FancyArrowPatch((x,y),(u,w),arrowstyle='-|>',lw=l,color=c,shrinkA=0,shrinkB=0,mutation_scale=size,zorder=4))
# The screen and the selection rule are unchanged. For each setting,
# plot both signed differences individually on the same centred scale.
ks=['modular','fan_in','fan_out','narrow']
labs=['Modular','Fan-in','Fan-out','Tree']
cols=['supplied','inferred']
# The plotted subset has a single placement for each network family.
settings=[(kind, 'terminal' if kind=='narrow' else 'any') for kind in ks]
shown=sc.loc[[(k,g,z) for k,g in settings for z in cols]]
assert len(shown)==8 and shown.index.is_unique
assert ('narrow','any') not in set(shown.index.droplevel('regime'))
np.testing.assert_allclose(shown.loc[[('narrow','terminal',z) for z in cols],['vs_ppr','vs_symmetric']].values,
                           [[6.25,2.5],[25/6,0.]],atol=1e-7)
assert np.all(cases['narrow_L'][cases['narrow_r']]==3)
# The two winners were chosen in the original exploratory screen.
# Read them from the saved repeat, without selecting again from the displayed rows.
winners=[rep.xs(r, level='regime').index.item() for r in cols]
assert winners==[('narrow','terminal'),('modular','any')]
for comp in ('ppr','symmetric'):
    diff=sc['vs_'+comp]
    np.testing.assert_allclose(diff,sc.idop_rank-sc[comp],atol=1e-6)
    assert np.max(abs(diff))<40
def screen_color(d):
    # A single symmetric asinh scale, with no saturated observations.
    f=np.arcsinh(abs(d)/.8)/np.arcsinh(40/.8)
    base=np.array(to_rgb('#F6F8FB'))
    mid0,mid,tip=('#246FAF','#5596C9','#316C9F') if d>0 else ('#DE7640','#EB9869','#C36240')
    first=base+(np.array(to_rgb(mid0))-base)*(.25/.60)
    rgb=np.array([base,first,to_rgb(mid),to_rgb(tip)])
    return np.array([np.interp(f,[0,.25,.6,1.],rgb[:,k]) for k in range(3)])
def outline(x,y,w,h):
    box(x+.09,y+.09,w-.18,h-.18,'none','white',1.21,5)
    box(x,y,w,h,'none','#14243B',.71,6)
def mini_line(x,y,xx,yy,c=gray,lw=.51,z=2):line(x,y,xx,yy,c,lw,z)

C,L,O,K,M=b,v,org,slate,light
def dot(x,y,rad,col,ec='white',lw=.29):a.add_patch(Circle((x,y),rad,facecolor=col,edgecolor=ec,lw=lw,zorder=5))
def mini_arrow(p1,p2,col='#8299B4',arrow=True,double=False,f=.65,lw=.45,gap=.55):
 v=np.array(p2)-np.array(p1);v=v/np.linalg.norm(v);n=np.array([-v[1],v[0]])
 start=np.asarray(p1)+v*gap;end=np.asarray(p2)-v*gap
 mini_line(*start,*end,c=col,lw=lw)
 for pos,vec,on in [(end,v,arrow),(start,-v,double)]:
  if on:a.add_patch(Polygon([pos,pos-vec*f+n*f*.46,pos-vec*f-n*f*.46],fc=col,ec='none',zorder=3))
def motif(x,y,m):
    # All glyphs illustrate family structure. The graphs in b are actual draws.
    rx=5.95
    ry=5.90
    rad=.74
    if m in ('fan_in','fan_out'):
        angles=np.pi/8.+np.arange(8)*np.pi/4.
        pts=np.c_[x+rx*np.cos(angles),y+ry*np.sin(angles)]
        for p in pts:
            if m=='fan_in':mini_arrow(p,(x,y),C,f=rad*1.55,lw=.57,gap=rad*1.64)
            else:mini_arrow((x,y),p,C,f=rad*1.55,lw=.57,gap=rad*1.16)
        for p in pts:dot(*p,rad,C)
        dot(x,y,rad*1.45,O)
    elif m=='modular':
        # Four communities, with within-community connections and sparse bridges.
        dx=3.82
        dy=3.42
        scale=np.array([.90,1.12])
        cp=[]
        for j,(xx,yy,col) in enumerate([(x-dx,y-dy,C),(x+dx,y-dy,L),(x+dx,y+dy,C),(x-dx,y+dy,O)]):
            pts=np.array([[-2.,-1.49],[2.,-1.49],[2.,1.49],[-2.,1.49]])*scale+[xx,yy]
            cp.append(pts)
            for i in range(4):
                for k in range(i):mini_line(*pts[i],*pts[k],c=col,lw=.47)
            for pt in pts:dot(*pt,rad*.96,col)
        for j,k,m,n in [(0,1,1,0),(1,2,2,1),(2,3,3,2),(3,0,0,3)]:
            mini_line(*cp[j][k],*cp[m][n],c=K,lw=.54)
    else:
        assert m=='narrow'
        # Tree denotes the converging four-layer directed acyclic graph.
        # Show its converging edges, including nodes with more than one parent.
        half=5.88
        last=None
        for j,n in enumerate([6,4,3,2]):
            pts=np.c_[np.full(n,x+half*(2*j/3-1)),np.linspace(-1.,1.,n)*(n-1)*(1.22)+y]
            if j:
                pairs=([ (0,0),(1,0),(1,1),(2,1),(2,2),(3,1),(3,2),(4,2),(4,3),(5,3) ],
                       [ (0,0),(1,0),(1,1),(2,1),(2,2),(3,2) ],
                       [ (0,0),(1,0),(1,1),(2,1) ])[j-1]
                for g,k in pairs:
                    mini_arrow(last[g],pts[k],col='#6085AA',arrow=False,lw=.39,gap=.48)
                    intermediate=last[g]*.32+pts[k]*.68
                    mini_arrow(last[g],intermediate,col='#487AA8',arrow=True,f=.65,lw=.39,gap=.17)
            for pt in pts:dot(*pt,.635,C if j<3 else L)
            last=pts

lefts=[27.95,55.15]
cell=12.535
label(.45,2.41,'a')
T(15.25,2.43,'Network structure',6.82,ink,True)
line(.82,4.47,26.28,4.47,gray,.46)
T(13.72,7.03,'240 networks per setting',6.05,slate)
for j,(li,st) in enumerate(zip(lefts,['vs PPR','vs RL'])):
    T(li+cell,2.48,st,6.97,k=True)
    line(li,4.47,li+cell*2-.12,4.47,gray,.49)
    for z,r in enumerate(cols):
        T(li+cell*(z+.5),7.07,r.capitalize(),6.24,[b,v][z],True)
row=(71.93-9.2)/len(settings)
for j,(key,lab) in enumerate(zip(settings,labs)):
    top=9.2+j*row
    kind,g=key
    y=top+row/2
    motif(6.87,y,kind)
    T(14.45,y,lab,6.47,ink,kind in ['modular','narrow'],'left')
    if j:line(.85,top,26.09,top,'#D2DDEA',.32)
    for u,measure in enumerate(['vs_ppr','vs_symmetric']):
        for z,r in enumerate(cols):
            cx=lefts[u]+cell*(.5+z)
            val=shown.at[(*key,r),measure]
            box(cx-cell/2+.10,top+.115,cell-.20,row-.23,screen_color(val))
            if key==winners[z]:
                outline(cx-cell/2+.10,top+.115,cell-.20,row-.23)
                T(cx,y,delta(val),6.48,'#081D38',True)
            elif val==0:T(cx,y,'0',6.11,'#667993')
T(1,75.72,'Δ hits per 200 places',6.20,slate,True,'left')
bandleft,bandright=26.3,78.65
for u in range(240):
    span=(bandright-bandleft)/240
    z=-1+(u+.5)/120
    val=.8*np.sinh(z*np.arcsinh(50.))
    box(bandleft+span*u,73.06,span+.025,1.87,screen_color(val))
for val in [-40,-10,-2,0,2,10,40]:
    x=bandleft+(bandright-bandleft)*(.5+.5*np.arcsinh(val/.8)/np.arcsinh(50.))
    line(x,74.94,x,75.4,slate,.34)
    T(x,77.03,('+' if val>0 else '')+str(val).replace('-','−'),6.07,ink)
# Real supplied and inferred graphs at the first independent repetition.
label(82.65,2.45,'b')
T(107.0,2.45,'Supplied  ·  Tree',7.1,b,True)
T(154.4,2.45,'Inferred  ·  Modular',7.1,v,True)
for name,col in [('narrow',b),('modular',v)]:
    mat=cases[name+'_A']; layer=cases[name+'_L'];r=cases[name+'_r']
    coords=np.zeros((80,2))
    if name=='narrow':
        for m,x in enumerate([85.4,99.1,112.8,126.5]):
            ix=np.flatnonzero(layer==m)
            if m:ix=ix[np.argsort([coords[mat[j],1].mean() for j in ix])]
            coords[ix,0]=x; coords[ix,1]=20.12+.397*np.linspace(1-len(ix),len(ix)-1,len(ix))
            T(x,6.55,str(len(ix)),6.35,b,True)
            if m:arrow(x-11.09,6.55,x-2.7,6.55,slate,.5,4.8)
        ed,alpha,ls,nsize,rsize='#4D85BB',.43,.28,3.85,7.2
    else:
        for m,(x,y) in enumerate([(141.4,12.7),(164.5,11.9),(145.,26.1),(160.95,26.45)]):
            ids=np.flatnonzero(layer==m)
            q=np.arange(20);rad=np.sqrt((q+.6)/20);angle=q*np.pi*(3-5**.5)
            coords[ids,0]=x+np.sin(angle)*rad*9.3
            coords[ids,1]=y+np.cos(angle)*rad*6.58
        ed,alpha,ls,nsize,rsize='#67479C',.112,.19,11.3,13
    ii,jj=np.nonzero(mat)
    a.add_collection(LineCollection(np.stack([coords[ii],coords[jj]],1),linewidths=ls,color=ed,alpha=alpha,zorder=0))
    mask=np.isin(np.arange(80),r)
    node(*coords[~mask].T,col,nsize,'white',.25)
    node(*coords[mask].T,org,rsize,'white',.28,7)
# Estimates and paired intervals.
for t,(letter,base,heading) in enumerate([('c',82.65,'Repeat  ·  2,000'),('d',131.39,'Tree  ·  8,000')]):
    label(base,35.74,letter);T(base+24.1,35.74,heading,7.05,ink,True)
    for g,nm in enumerate(['Supplied','Inferred']):
        x0=base+7.92+19.88*g
        box(x0,39,2.08,2.08,[b,v][g])
        T(x0+2.93,40.02,nm,6.16,ink,False,'left')
    xl=base+6.68;xr=base+45.62
    lim=5 if not t else 3.2
    yfun=lambda d:45.98+(lim-d)/(lim+1.62)*28.05
    T(base+.97,59.6,'Gain per 200',6.08,slate,False,rotation=90)
    for tick in ([-1,0,1,2,3,4,5] if t==0 else [-1,0,1,2,3]):
        y=yfun(tick)
        line(xl,y,xr,y,gray if tick==0 else light,.61 if tick==0 else .34)
        T(xl-1.5,y,str(tick).replace('-','−'),6.18,ink,False,'right')
    for j,(met,lab) in enumerate([('ppr','PPR'),('symmetric','RL'),('input','Input')]):
        x=xl+(j+.5)*(xr-xl)/3
        T(x,76.65,lab,6.05)
        for r,source in enumerate(['supplied','inferred']):
            if not t:
                d=rep.loc[(*winners[r],source)]
                center=d['vs_'+met]
                u=met+('_family_' if j<2 else '_')
                lo,hi=d[u+'lo'],d[u+'hi']
            else:
                regime=('sup_sup','inf_inf')[r];d=cf.loc[regime+'_vs_'+met]
                center=d.difference;lo,hi=(d.family_lo,d.family_hi) if j<2 else (d.lo,d.hi)
                assert abs(center-(rt.at[regime+'_idop_rank','per_200']-rt.at[regime+'_'+met,'per_200']))<1e-6
            xx=x+(-3.03 if r==0 else 3.03)
            co=[b,v][r]
            box(xx-2.16,min(yfun(0),yfun(center)),4.32,abs(yfun(center)-yfun(0)),co)
            line(xx,yfun(lo),xx,yfun(hi),ink,.55,5)
            for tk in [lo,hi]:line(xx-1,yfun(tk),xx+1,yfun(tk),ink,.55,5)
            line(xx-2.13,yfun(center),xx+2.13,yfun(center),co,.7,6)
            T(xx,yfun(hi)-1.75,delta(center),6.03,co,True)
# Lower panel. Fixed candidate pool and nested additions of reverse edges.
a=fig.add_axes([0,0,1,55.5/H]);a.set(xlim=(0,W),ylim=(121.5,66.0));a.axis('off')
# Five matched 12-edge motifs. Nested sets of 0, 3, 6, 9, 12 edges gain a return arrow.
label(.4,69.8,'e');T(6.0,69.8,'Tree  ·  adding reverse arrows for scoring',7.1,ink,True,'left')
arrow(133,69.8,140.2,69.8,b,.96,6.2);T(141.6,69.8,'Original',6.45,ink,False,'left')
arrow(166,69.8,158.8,69.8,org,.96,6.2);T(167.4,69.8,'Added',6.45,ink,False,'left')
centers=[24,58.5,93,127.5,162]
for i,cx in enumerate(centers):
    pos=[]
    for k,n in enumerate([4,3,2,1]):
        for y in np.arange(n)-(n-1)/2:pos.append([cx+(k-1.5)*8.3,80.3+4.2*y])
    pos=np.array(pos)
    pairs=[(0,4),(1,4),(1,5),(2,5),(2,6),(3,6),(4,7),(5,7),(5,8),(6,8),(7,9),(8,9)]
    added=[0,8,4,10,3,7,5,1,6,9,2,11][:i*3]
    for m,(p,q) in enumerate(pairs):
        u=pos[q]-pos[p];u=u/np.linalg.norm(u);w=np.array([-u[1],u[0]])
        d=.62 if m in added else 0
        arrow(*(pos[p]+u*1.08+w*d),*(pos[q]-u*1.24+w*d),b,.79,5.3)
        if m in added:arrow(*(pos[q]-u*1.08-w*d),*(pos[p]+u*1.24-w*d),org,.79,5.3)
    node(*pos.T,ink,24,'white',.35)
    T(cx,89.65,str(i*25)+'%',6.9,ink,True)
# Response to changing only the number of reciprocal arrows during scoring.
yfun=lambda d:118.15-d*7.32
for t in range(4):
    y=yfun(t)
    T(10.1,y,str(t),6.15,ink,False,'right')
    line(11.5,y,175.7,y,gray if not t else light,.6 if not t else .4,0)
T(4.6,106.9,'Gain over RL',6.53,ink,False,rotation=90)
series=cf.loc[['sup_sup_vs_symmetric']+['recip_'+str(n)+'_vs_symmetric' for n in (25,50,75,100)]]
for i,row in enumerate(series.itertuples()):
    k='sup_sup_idop_rank' if i==0 else 'recip_'+str(i*25)
    assert np.isclose(rt.at[k,'per_200']-rt.at['sup_sup_symmetric','per_200'],row.difference)
Y=yfun(series.difference.to_numpy())
a.fill_between(centers,Y, yfun(0),fc='#DFECF9',zorder=1)
a.fill_between(centers,yfun(series.lo.to_numpy()),yfun(series.hi.to_numpy()),fc='#AACEEB',zorder=2)
a.plot(centers,Y,c=b,lw=1.3,zorder=4)
for i,(x,d) in enumerate(zip(centers,series.itertuples())):
    y=yfun(d.difference)
    line(x,91.8,x,118.15,gray,.4,2,ls=(0,(3,2)))
    if i<4:
        line(x,yfun(d.hi),x,yfun(d.lo),b,.8,5)
        for z in [d.hi,d.lo]:line(x-1.5,yfun(z),x+1.5,yfun(z),b,.8,5)
    node(x,y,b,23,'white',.55,7)
    T(x+2.4,y-3.16,delta(d.difference,False),7.2,b,True,'left')
fig.savefig(P/'Figure_3.pdf',metadata={'Title':'Figure 3. Four network structures and comparison with PPR and RL'})
fig.savefig(P/'Figure_3.png',dpi=600)
fig.savefig(P/'preview.png',dpi=220)
from matplotlib.transforms import Bbox
fig.savefig(P/'Figure_3a.png',bbox_inches=Bbox.from_extents(0,(H-78.9)/25.4,81.42/25.4,H/25.4),dpi=390)
plt.close(fig)
