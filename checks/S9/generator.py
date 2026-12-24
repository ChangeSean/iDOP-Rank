"""Measurement model, knockout effects and single-window iDOP graph inference."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import warnings
from hashlib import sha256
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

N=80
NAMES=np.array([f'g{n:03d}' for n in range(N)])
HASH=np.array([sha256(g.encode()).hexdigest() for g in NAMES])


def equilibrate(weights, bias, active):
    value = np.full(active.shape, .5) * active
    for _ in range(300):
        nxt = expit(bias + value @ weights.T) * active
        if np.max(np.abs(nxt-value)) < 1e-12:
            return nxt
        value = nxt
    raise RuntimeError("Pre-stress equilibrium failed to converge")


def trajectory(weights, bias, pulse, active, steps):
    baseline = equilibrate(weights, bias, active)
    value = baseline.copy()
    states = []
    for t in range(1, steps+1):
        new = expit(bias + value @ weights.T + (pulse if t <= 10 else 0.))
        value = (.45*value + .55*new) * active
        states.append(value.copy())
    return baseline, np.stack(states, axis=1)


def knockout_truth(weights, bias, pulse, reporters):
    active = np.vstack([np.ones(N), 1.-np.eye(N)])
    base, y = trajectory(weights, bias, pulse, active, 22)
    response = (y - base[:, None])[:, :, reporters].mean(axis=2)
    return np.sqrt(np.mean((response[1:] - response[0])**2, axis=1))


def draw(rng,w,b,pulse,n):
    # Preserve the exact sequence of operations from the archived benchmark.
    exposed=rng.permutation(np.repeat([False,True],n//2))
    shifts=rng.normal(0.,.13,(n,N))
    stim=pulse*np.exp(rng.normal(0.,.22,(n,N)))+rng.normal(0.,.13,(n,N))
    _,states=trajectory(w,b+shifts,stim*exposed[:,None],np.ones((n,N)),6)
    return states[:,-1],rng.normal(0.,.065,(n,N)),exposed

def measured(data,noise):
    state,error,exposed=data
    return state*np.exp2(noise*error),exposed

def infer(x):
    # Single-window iDOP selection. Nonzero support is unchanged by rescaling.
    z=(x-x.mean(axis=0))/x.std(axis=0,ddof=0)
    assert np.isfinite(z).all()
    each=np.arange(N)
    mat=np.zeros((N,N),bool)
    model=Lasso(alpha=.1,fit_intercept=True,max_iter=100000,tol=1e-5,selection='cyclic')
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for i in each:
            other=each[each!=i]
            model.fit(z[:,other],z[:,i])
            mat[i,other]=model.coef_!=0.
    return mat

def degree(mat):
    return mat.sum(axis=0)+mat.sum(axis=1)

