"""Reference data generation and inference functions from robustness/run_grid.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import warnings
import gzip
import sys
import time
from hashlib import sha256
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from ranking import scores

HERE=Path(__file__).resolve().parent
N=80
READOUTS=8
NAMES=np.array([f'g{n:03d}' for n in range(N)])
HASH=np.array([sha256(g.encode()).hexdigest() for g in NAMES])
LEVELS=(.5,1.,2.)
SIZES=(60,120,240)
def join(ix):
    return '|'.join(NAMES[list(ix)])

def system(rng, density_mult):
    module = rng.permutation(np.repeat(np.arange(4), N//4))
    prob = np.where(module[:, None] == module, .075, .015) * density_mult
    edges = rng.random((N, N)) < prob
    np.fill_diagonal(edges, False)
    order = rng.permutation(N)
    edges[np.roll(order, -1), order] = True
    weights = edges * rng.uniform(.35, 1.2, (N, N)) * np.where(rng.random((N, N)) < .3, -1., 1.)
    weights *= 2.8 / np.abs(weights).sum(axis=1, keepdims=True)
    bias = rng.normal(-.65, .45, N)
    reporters = np.sort(rng.choice(N, READOUTS, replace=False))
    eligible = ~np.isin(np.arange(N), reporters)
    drivers = rng.choice(np.flatnonzero(eligible), 10, replace=False)
    pulse = np.zeros(N)
    pulse[drivers] = rng.uniform(1.3, 2.3, len(drivers)) * np.where(rng.random(len(drivers)) < .2, -1., 1.)
    return weights, bias, pulse, reporters, eligible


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

def panels(rng,w,b,pulse,n):
    base=draw(rng,w,b,pulse,n)
    extra=draw(rng,w,b,pulse,n)
    half=np.sort(np.concatenate([np.flatnonzero(base[2]==group)[:n//4] for group in (False,True)]))
    return [tuple(a[half] for a in base),base,tuple(np.concatenate(pair) for pair in zip(base,extra))]

def measured(data,noise):
    state,error,exposed=data
    return state*np.exp2(noise*error),exposed

def prior(data,noise):
    x,flag=measured(data,noise)
    return abs(np.log2(x[flag]).mean(0)-np.log2(x[~flag]).mean(0))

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

