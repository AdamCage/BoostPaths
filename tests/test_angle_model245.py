"""Tiny reference algorithm. All masks, thresholds and child sets use rows."""
from itertools import product
from math import log
import numpy as np
from scipy.special import expit
from sklearn.base import clone
import pytest

from boostpaths.angle_paths import AngleBoost, AnglePath
from boostpaths.angle_paths.model import MODES, SETTINGS


def direct(x,y,raw,opt):
    prob = expit(raw)
    g,h = y-prob,prob*(1-prob)
    beta = opt.l2
    data = {}
    change = np.empty(len(y))
    margin = fees = energy = 0.
    def tree(node,depth,idx,bias):
        nonlocal margin,fees,energy
        mass,grad = h[idx],g[idx]
        def contrast(right):
            if min(right.sum(),len(idx)-right.sum())<opt.min_leaf:
                return None
            p = mass@right/mass.sum()
            z = right-p
            v = mass@np.square(z)
            dot = grad@z
            return z,v,dot/(v+beta),dot*dot/(v+beta)
        def options(j):
            for t in np.unique(x[idx,j]):
                if t<x[:,j].max() and t<x[idx,j].max():
                    yield t,x[idx,j]>t
        if depth==opt.max_depth:
            change[idx] = bias
            return
        best = -np.inf
        anchor = None
        for j in range(x.shape[1]):
            for t,right in options(j):
                z = contrast(right)
                if z is not None and z[3]>best+1.e-10:
                    best,anchor = z[3],(j,t,right,z)
        if anchor is None:
            change[idx] = bias
            return
        i,t,a,(az,av,_,score) = anchor
        chosen = i,t,12,a,0.
        for j in range(x.shape[1]):
            if j==i or opt.mode=="jump":
                continue
            for u,b in options(j):
                for code in (1,2,4,8,6):
                    r = ((code>>(2*a.astype(int)+b))&1).astype(bool)
                    z = contrast(r)
                    if z is None or z[3]<=best+1.e-10:
                        continue
                    bz,bv,_,gain = z
                    ca,cb = av/(av+beta),bv/(bv+beta)
                    corr = mass@(az*bz)/np.sqrt(av*bv)
                    sine = np.sqrt(max(0.,1.-corr*corr))
                    op = np.array([corr,sine])
                    q = cb*np.outer(op,op)-np.diag([ca,0.])
                    if opt.mode=="angle":
                        multiplier = np.linalg.eigvalsh(q)[-1]
                    elif opt.mode=="residual":
                        multiplier = q[1,1]-q[1,0]**2/q[0,0] if q[0,0]<-1.e-12 else 0.
                    else:
                        multiplier = float(opt.mode=="flat")
                    price = 2*log(5*(x.shape[1]-1))*multiplier
                    if gain-price>best+1.e-10:
                        best,chosen = gain-price,(j,u,code,r,price)
        if best<=1.e-10:
            change[idx] = bias
            return
        j,u,code,r,fee = chosen
        data[node] = (i,t,j,u,code)
        margin += best-score
        fees += fee
        energy += best
        z,v,delta,_ = contrast(r)
        for k in (0,1):
            take = r==k
            tree(2*node+1+k,depth+1,idx[take],bias+delta*z[take][0])
    tree(0,0,np.arange(len(y)),g.sum()/(h.sum()+beta))
    return opt.learning_rate*change,data,[margin,fees,energy]


@pytest.mark.parametrize("mode,seed",product(MODES,range(4)))
def test_full_reference_fit(mode,seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0,6,size=(160,4))
    y = (rng.random(len(x))<.17+.63*((x[:,1]>2)^(x[:,2]>2))+.16*(x[:,0]>3)).astype(int)
    opt = AnglePath(mode=mode,n_estimators=5,max_depth=3,l2=(.5,2.,6.,20.)[seed],
                    learning_rate=.13,min_leaf=6).fit(x,y)
    raw = np.full(len(x),opt.intercept_)
    for tree,(rules,counts) in enumerate(zip(opt.rules_,opt.counts_)):
        change,truth,totals = direct(x,y,raw,opt)
        found = {i:(a,opt.thresholds_[a][u],b,opt.thresholds_[b][v],mask)
                 for i,(a,u,b,v,mask) in enumerate(rules) if a>=0}
        assert truth==found
        np.testing.assert_allclose(counts[7:10],totals,atol=2.e-10,rtol=0.)
        raw += change
    np.testing.assert_allclose(raw,opt.decision_function(x),rtol=0,atol=1.e-12)


def test_one_split_balanced_parity_and_consistent_scores():
    x = np.repeat(list(product((0,1),repeat=2)),50,axis=0)
    y = x[:,0]^x[:,1]
    a = AnglePath(n_estimators=1,max_depth=1).fit(x,y)
    assert a.rules_[0,0,4]==6
    np.testing.assert_array_equal(a.predict(x),y)
    np.testing.assert_array_equal(AnglePath(mode="jump",n_estimators=1).fit(x,y).predict_proba(x),.5)
    for z in x[::50]:
        b,f = a.explain(x,reference=z)
        np.testing.assert_allclose(b+f.sum(axis=1),a.decision_function(x),atol=1.e-14)


@pytest.mark.parametrize("mode",MODES)
def test_adaptive_holds_out_and_refits(mode):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500,5))
    y = np.where(x[:,0]+x[:,2]*x[:,1]>0,"yes","no")
    va = np.arange(400,500)
    est = clone(AngleBoost(mode=mode,n_estimators=15)).fit(x,y,validation_indices=va)
    manual = []
    for i,(d,r,l) in enumerate(SETTINGS):
        a = AnglePath(mode=mode,n_estimators=15,max_depth=d,learning_rate=r,l2=l)
        a.fit(x[:400],y[:400],eval_set=(x[va],y[va]))
        np.testing.assert_array_equal(est.validation_curves_[i],a.validation_curve_)
        manual.append((min(a.validation_curve_),i,a.n_estimators_))
    assert min(manual)==(est.validation_loss_,est.choice_,est.n_estimators_)
    fresh = est._candidate(est.choice_,est.n_estimators_).fit(x,y)
    np.testing.assert_array_equal(est.predict_proba(x),fresh.predict_proba(x))
    base,phi,hits = est.audit(x[:2],references=x[40:48],m=4)
    np.testing.assert_allclose(base+phi.sum(axis=1),est.decision_function(x[:2]),atol=1.e-12)
    assert len(hits)==2
