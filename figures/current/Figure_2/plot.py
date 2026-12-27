"""Rebuild the six panels from the five adjacent S11 data files. Dimensions in mm."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as Pth
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(P / ('S11_' + name + '.csv'), float_precision='round_trip')

n = read('entrants')
edges = read('edges')
margins = read('margins')
local = read('local')
top = read('top_candidates')
keys = ['study', 'context', 'gene']
ekeys = keys + ['source']
z = edges.merge(local, on=ekeys, validate='one_to_one').merge(
    margins[ekeys + ['baseline_margin', 'certified_retained']], on=ekeys, validate='one_to_one')
assert len(n) == 248 and len(z) == len(edges) == len(margins) == len(local) == 1167
assert n.any_single_out.eq(n.top_out).all() and not (n.top_out & ~n.all_out).any()
assert z.original.equals(z.certified_retained)
np.testing.assert_allclose(z.gap, z.baseline_margin, atol=1e-12, rtol=0)
np.testing.assert_allclose(z.flow0, z.flow, atol=1e-12, rtol=0)
assert (z.flow > 0).all() and (z.score_drop > 0).all()
assert not (z.original & ~z.count_only | z.count_only & ~z.local | z.local & z.out).any()
assert (z.score_drop <= z.drop_bound + 1e-9).all()
assert not (top.flow_only & ~top.residual_bound).any()
multi = z[z.active >= 2]
group = multi.groupby(keys)
picked = []
for measure in ('source_input', 'flow'):
    assert (multi[measure] == group[measure].transform('max')).sum() == len(group)
    picked.append(multi.loc[group[measure].idxmax()])
leading = picked[1].merge(top, on=ekeys, validate='one_to_one')
assert len(leading) == len(top) == len(group) == 213
assert leading.is_max_drop.all() and (leading.active == leading.active_inputs).all()
resolved = np.array([top.flow_only.sum(), top.residual_bound.sum(), len(top)])
largest = np.array([t.is_max_drop.sum() for t in picked])
exits = np.array([t.out.sum() for t in picked])
random_exits = group.out.mean().sum()
kept = np.array([z.original.sum(), z.count_only.sum(), z.local.sum(), (~z.out).sum()])
assert resolved.tolist() == [182, 205, 213]
assert largest.tolist() == [160, 213] and exits.tolist() == [62, 68]
assert kept.tolist() == [629, 880, 979, 994]
assert np.isclose(random_exits, 32.15396825396825)
loss = int((n.net < 0).sum())
gain = int((n.net > 0).sum())
assert loss + gain == len(n)
W, H = 178, 98
dark = '#142338'
blue = '#155B9E'
pale = '#DFECFA'
gold = '#CE5020'
purple = '#7751A1'
lc = '#D3DCE8'
grey = '#556C87'
plum = '#A63F76'
plt.rcParams.update({
    'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'font.size':6.45, 'text.color':dark, 'axes.labelcolor':dark, 'axes.edgecolor':grey,
    'xtick.color':dark, 'ytick.color':dark, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.linewidth':.5, 'axes.labelsize':6.55, 'axes.labelpad':1.55,
    'xtick.major.size':2, 'ytick.major.size':2, 'xtick.major.width':.5, 'ytick.major.width':.5,
    'xtick.major.pad':1.5, 'ytick.major.pad':1.5, 'xtick.labelsize':6.2, 'ytick.labelsize':6.2,
    'pdf.fonttype':42, 'ps.fonttype':42})
fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')

def ax(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def tx(x,y,t,s=6.35,b=False,c=dark,ha='center',**kw):
    fig.text(x/W,1-y/H,t,va='center',ha=ha,fontsize=s,fontweight='bold' if b else 'normal',color=c,**kw)
def header(col,y,k,t):
    tx(W*col/3+.65,y,k,9,True,ha='left')
    tx(W*(col+.5)/3+1,y,t,7.1,True)
def key(x,y,c,t,shape='o'):
    fig.add_artist(Line2D([x/W],[1-y/H],transform=fig.transFigure,marker=shape,ms=3.65,c=c,ls=''))
    tx(x+1.65,y,t,6.22,False,c,'left')
def ticks(a):
    a.grid(axis='y',lw=.44,color=lc,zorder=-1)
    a.set_axisbelow(True)

# a. One point per entrant.
header(0,2.65,'a','Score and rank')
a = ax(10.4,10.1,45.6,29.9)
a.set_yscale('log')
a.set_ylim(1.48,526)
a.set_yticks([2,10,50,200,400],['2','10','50','200','400'])
a.minorticks_off()
ticks(a)
a.set_xlim(-.125,.37)
a.set_xticks([-.1,0,.15,.3],['−0.1','0','0.15','0.3'])
a.axvline(0,color=grey,ls=(0,(2,2)),lw=.5)
for negative,c in [(True,blue),(False,gold)]:
    q = n[(n.net<0)==negative]
    a.scatter(q.net,q.gain,fc=c,ec='white',lw=.19,s=9.1,alpha=.78)
a.set_ylabel('Places gained')
a.set_xlabel('Net score change')
key(14.2,7.05,blue,f'Loss  {loss}')
key(35.8,7.05,gold,f'Gain  {gain}')

# b. Original edge transfer versus the score drop after the full graph is refitted.
header(1,2.65,'b','Single-edge removal')
a = ax(70.0,10.1,45.4,29.9)
a.set_xlim(-7,-.05)
a.set_ylim(-7.3,.0)
ticks(a)
a.plot([-7,0],[-7,0],ls=(0,(3,2)),lw=.75,c=grey)
a.scatter(np.log10(z.flow),np.log10(z.score_drop),s=5.8,alpha=.49,fc=blue,ec='none')
a.set_yticks([-7,-5,-3,-1])
a.set_xticks([-7,-5,-3,-1])
a.set_ylabel('log₁₀ score drop',family='DejaVu Sans',fontsize=6.3)
a.set_xlabel('log₁₀ transfer',family='DejaVu Sans',fontsize=6.3)
a.text(-3.48,-2.48,'1:1',ha='center',va='center',c=grey,fontsize=6.45,rotation=32)
tx(90.1,7.05,f'{len(z):,} incoming edges',6.25,c=grey)

# c. One dot per multi-source entrant, grouped by the first successful test.
header(2,2.65,'c','Identifying the largest drop')
tx(149.45,7.05,f'{len(top)} entrants with multiple inputs',6.25,c=grey)
a = ax(126.3,9.9,46.4,27.1)
a.set(xlim=(-.5,17.5),ylim=(11.5,-.5))
a.axis('off')
for start,stop,col in zip([0,*resolved[:-1]],resolved,[blue,purple,gold]):
    i = np.arange(start,stop)
    a.scatter(i%18,i//18,color=col,s=19.3,ec='none')
for i,(cap,col) in enumerate(zip(['Ratio','Residual','Refit'],[blue,purple,gold])):
    x = 130.25 + i*19.15
    tx(x,40.2,cap,6.4,True,col)
    label = str(resolved[i]) if not i else f'{resolved[i]} (+{resolved[i]-resolved[i-1]})'
    tx(x,44.4,label,6.7,True)
    if i < 2:
        tx(x+9.4,40.0,'→',7.5,False,grey)

# d. One edge selected by each of two rules, within the same 213 entrants.
header(0,51.8,'d','Selecting one incoming edge')
tx(30.65,56.15,f'One edge per entrant  (n = {len(top)})',6.25,c=grey)
a = ax(10.4,59.3,45.6,31.2)
a.set(xlim=(-.31,1.31),ylim=(0,232))
a.set_yticks([0,50,100,150,200])
a.set_xticks([0,1],['Source input','Transfer'])
a.set_ylabel('Entrants')
ticks(a)
for vals,col,tag in [(largest,blue,'Largest drop'),(exits,gold,'Exit')]:
    a.plot([0,1],vals,c=col,lw=1.35,marker='o',ms=4.8,mec='white',mew=.56,zorder=3)
    for i,v in enumerate(vals):
        a.text(i+(-.068 if i==0 else .068),v,str(v),ha='right' if not i else 'left',
               va='center',fontsize=6.8,fontweight='bold',color=col)
    a.text(.5,vals.mean()+26,tag,ha='center',va='center',fontsize=6.4,color=col,fontweight='bold',
           bbox=dict(fc='white',ec='none',pad=.38))
a.axhline(random_exits,ls=(0,(2,2)),color=grey,lw=.65)
a.text(.5,random_exits-15.5,f'Random exits  {random_exits:.2f}',color=grey,fontsize=6.1,ha='center',va='center')

# e. The final row reports observed retention from all single-edge refits.
header(1,51.8,'e','Shortlist retention')
key(64.3,56.15,blue,'Retained','s')
key(83.25,56.15,'#65788F','Unresolved','s')
key(106.8,56.15,gold,'Exit','s')
a = ax(75.45,59.0,40.4,30.0)
a.set(xlim=(0,len(z)),ylim=(3.54,-.54))
a.set_xticks([0,400,800,len(z)],['0','400','800',f'{len(z):,}'])
a.set_yticks(range(4),['2 × flow','Count','Local','Refit'],fontsize=6.4)
a.tick_params(axis='y',length=0,pad=2.8)
a.spines['left'].set_visible(False)
a.set_xlabel('Single-edge deletions')
for i,num in enumerate(kept):
    a.barh(i,num,height=.66,color=blue)
    a.barh(i,len(z)-num,left=num,height=.66,color=gold if i==3 else '#DFE6F0')
    a.text(num-35,i,str(num),ha='right',va='center',fontsize=6.4,color='white',fontweight='bold')
    a.text((num+len(z))/2,i,str(len(z)-num),ha='center',va='center',fontsize=6.05,
           color='white' if i==3 else grey,fontweight='bold' if i==3 else 'normal')

# f. Widths encode entrant counts. Keep the same colours for score change as in a.
header(2,51.8,'f','Shortlist dependence')
a = ax(119.5,55.0,58.1,41.2)
a.set_xlim(0,1)
a.set_ylim(1,0)
a.axis('off')
def flow(x,y,x1,y1,h,c):
    v=[(x,y),(.49,y),(.50,y1),(x1,y1),(x1,y1+h),(.50,y1+h),(.49,y+h),(x,y+h),(x,y)]
    a.add_patch(PathPatch(Pth(v,[1,4,4,4,2,4,4,4,79]),fc=c,alpha=.38,ec='none'))
def txt(x,y,t,ha='center',b=False,c=dark,s=6.2):
    a.text(x,y,t,fontsize=s,ha=ha,va='center',weight='bold' if b else 'normal',color=c,linespacing=1.12)
q = np.array([[((n.net<0)==neg)[test].sum() for test in
               [~n.all_out,n.all_out&~n.top_out,n.top_out]] for neg in [True,False]])
assert q.tolist()==[[99,50,41],[1,28,29]]
sc=.80/len(n)
left,right=.25,.684
starts=[.115,.115+sc*loss+.05]
ends=.09+sc*np.r_[0,np.cumsum(q.sum(0))[:-1]]+.056*np.arange(3)
for j,(y0,c) in enumerate(zip(starts,[blue,gold])):
    v=q[j].sum()
    txt(left-.04,y0+sc*v/2,('Loss' if j==0 else 'Gain')+'\n'+str(v),'right',True,c,6.4)
    a.add_patch(Rectangle((left-.018,y0),.018,sc*v,fc=c))
    for k in range(3):
        dy=sc*q[j,k]
        flow(left,y0,right,ends[k]+sc*q[:j,k].sum(),dy,c)
        y0+=dy
for j,(y,c,t) in enumerate(zip(ends,[blue,purple,plum],['Retained','Joint only','Single'])):
    v=q[:,j].sum()
    a.add_patch(Rectangle((right,y),.018,sc*v,fc=c))
    txt(right+.038,y+sc*v/2,t+'\n'+str(v),'left',True,c,6.32)
txt(.159,.027,'Net score',s=6.25)
txt(.806,.027,'Edge removal',s=6.25)
fig.savefig(P/'Figure_2.pdf',metadata={'Title':'Edge attribution and shortlist retention'})
fig.savefig(P/'Figure_2.png',dpi=600)
fig.savefig(P/'preview.png',dpi=210)
plt.close(fig)
