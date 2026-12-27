"""Check the largest-transfer rule using the original fit, then compare with S11.
Run python -B S11/certify_top.py [--write] from the unpacked data folder.
Only Python, NumPy, SciPy and pandas are needed. No single-edge refit is used to
calculate the bounds. The final check reads the independently refitted drops.
"""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from fractions import Fraction as Q
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
L = .1
KEY = ["study","context","gene"]
def example():
    # Five-node simple DAG. Degrees include inactive arrows.
    # In order T, A, B, C, D. Pool = T,C,D. Quota = ceil(3/10) = 1.
    edges = [(1,0),(2,0),(1,3),(3,2),(4,1),(4,2)]
    deg = np.bincount(np.asarray(edges).ravel())
    pool = np.flatnonzero(deg<=np.median(deg))
    assert list(pool)==[0,3,4]
    p = list(map(Q,["0.79997","2.205","2.10033","0.845","0.3"]))
    r = list(map(Q,["1","2","2.0003","0.95","0.3"]))
    k = Q(1,10)
    def check(x, skip):
        z = [a-b for a,b in zip(x,p)]
        for m,(s,t) in enumerate(edges):
            if m == skip: continue
            f = k*max(x[s]-x[t],0)
            assert (f > 0) == (m < 3)
            z[s] += f
            z[t] -= f
        assert all(a == 0 for a in z)
    check(r, None)
    assert max(pool,key=lambda j:p[j])==3 and max(pool,key=lambda j:r[j])==0
    a,b = k*(r[1]-r[0]), k*(r[2]-r[0])
    da,db = a*Q(11,12), b*Q(131,143)
    check([r[0]-da,r[1]+a*Q(11,12),r[2]-a*Q(1,12),r[3]+a*Q(1,12),r[4]],0)
    check([r[0]-db,r[1]-b*Q(11,143),r[2]+b,r[3]-b*Q(1,143),r[4]],1)
    assert b>a and da>db
    print("Exact counterexample: flows",float(a),float(b),"drops",da,db,float(da),float(db))

def collect(source):
    nodes = pd.read_csv(source/"S2_nodes.csv",float_precision="round_trip",low_memory=False)
    records = []
    for (study,context), frame in nodes.groupby(["study","context"]):
        v = frame.set_index("gene").sort_index()
        kind = "yeast" if study=="Natural isolates" else "human"
        edges = pd.read_csv(source/("S2_edges_"+kind+".csv"))
        s,t = v.index.get_indexer(edges.source),v.index.get_indexer(edges.target)
        assert min(s.min(),t.min())>=0 and not np.any(s==t)
        assert not edges.duplicated(["source","target"]).any()
        n=len(v)
        p,r = v.p_relative.to_numpy(),v.idop_score.to_numpy()
        quota = (int((v.low & v.evaluable).sum())+9)//10
        sel = np.flatnonzero(v.low & v.evaluable & (v.relative_input_rank>quota)
                             & (v.idop_rank_position<=quota))
        def grad(x,skip=None):
            f = L*np.maximum(0,x[s]-x[t])
            if skip is not None: f[skip]=0
            return x-p+np.bincount(s,f,n)-np.bincount(t,f,n)
        eps = max(abs(grad(r)))+1e-12
        assert eps<1e-9
        flow = L*np.maximum(0,r[s]-r[t])
        active = flow>0
        rows = np.arange(active.sum())
        B=sparse.csr_matrix((np.r_[np.ones(len(rows)),-np.ones(len(rows))],
                             (np.r_[rows,rows],np.r_[s[active],t[active]])),
                             shape=(len(rows),n))
        lu = splu((sparse.eye(n)+L*(B.T@B)).tocsc())
        for i in sel:
            # The sign of every incoming gap is resolved at the fit tolerance.
            assert np.min(abs(r[s[t==i]]-r[i]),initial=np.inf)>2*eps
            ids = np.flatnonzero((t==i)&active)
            if len(ids)<2: continue
            ids = ids[np.argsort(-flow[ids],kind="stable")]
            for order,e in enumerate(ids):
                j=s[e]
                b=np.zeros(n)
                b[j],b[i]=1,-1
                u=lu.solve(b)
                denom=1-L*(u[j]-u[i])
                assert denom>0
                z=r+(flow[e]/denom)*u
                q=grad(z,e)
                # Bound z - true refit, including every activation change.
                # eps also covers the uncertainty in the original target.
                records.append((study,context,v.index[i],v.index[j],order+1,flow[e],
                                eps,r[i]-z[i],q.min(),q.max(),
                                r[i]-z[i]+q.min()-eps,r[i]-z[i]+q.max()+eps))
    return pd.DataFrame(records,columns=KEY+["source","order","flow","base_error",
                       "linear_drop","residual_min","residual_max","lower","upper"])

def assess(data):
    out=[]
    for keys, rows in data.groupby(KEY):
        a=rows.sort_values("order")
        f,g = a.flow.iloc[:2]
        threshold=1+L+L**2*(2+L)/(1+len(a)*L)
        err=2*L*a.base_error.max()
        assert f-err > g+err
        rest=a.iloc[1:]
        margin=a.lower.iloc[0]-rest.upper.max()
        out.append((*keys,a.source.iloc[0],len(a),f/g,threshold,
                    f-err>threshold*(g+err),margin,margin>0))
    x=pd.DataFrame(out,columns=KEY+["source","active_inputs","ratio","threshold",
                  "flow_only","interval_gap","residual_bound"])
    print(x.groupby("study")[["flow_only","residual_bound"]].agg(["sum","count"]))
    print("Largest threshold",x.threshold.max(),"Margins",x.interval_gap.min(),
          "Combined",sum(x.flow_only|x.residual_bound),"of",len(x))
    assert x.flow_only.sum()==182 and x.residual_bound.sum()==205
    assert not (x.flow_only & ~x.residual_bound).any()
    return x

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--source",type=Path)
    args=ap.parse_args()
    example()
    source=args.source or next(p for p in [HERE.parent/"Tables/S2-S6",HERE.parent/"S2-S6"]
                               if (p/"S2_nodes.csv").exists())
    df=collect(source)
    x=assess(df)
    # Only here read the refitted results used to check the bounds.
    ref=pd.read_csv(HERE/"S11_edges.csv",float_precision="round_trip")
    ref=ref[ref.n_positive>=2]
    check=df.merge(ref[KEY+["source","score_drop","is_max_drop","flow_rank"]],
                   on=KEY+["source"],validate="one_to_one")
    assert len(x)==213 and len(check)==len(df)==len(ref)
    assert np.array_equal(check.order,check.flow_rank)
    assert ((check.lower-1e-9<=check.score_drop)&(check.score_drop<=check.upper+1e-9)).all()
    assert check.loc[check.order==1,"is_max_drop"].all()
    print(len(check),"intervals checked against the S11 refits.")
    for fname,tab in [("S11_top_edges.csv",df),("S11_top_candidates.csv",x)]:
        path=HERE/fname
        if args.write:
            tab.to_csv(path,index=False)
        elif path.exists():
            pd.testing.assert_frame_equal(tab,pd.read_csv(path),check_exact=False,rtol=1e-7,atol=1e-12)
if __name__=="__main__":
    main()
