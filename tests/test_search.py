"""Exhaustive and independent checks of the local search algorithm."""
from itertools import permutations

import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from boostpaths.direction_calibration import refine
from boostpaths.search import SearchBoost
from boostpaths.search_kernel import budget, null_term
from boostpaths.symmetric import Profile, prepare, proposals, fit_path


def sample(binary=False):
    x=np.random.default_rng(42).normal(size=(41,6))
    x[:,1]=1.
    y=(x[:,0]+x[:,2]**2>1).astype(int)
    return (x>0).astype(float) if binary else x, y


def test_budget_oracle_and_monotonicity():
    for n in (30,128,512):
        for p in (1,9,300):
            for cells in (1,3,14):
                grid=np.arange(2,17)
                r=min(n,2*cells)
                t=np.log(grid)
                q=1/(1+np.sqrt(p))
                last=0
                for norm in np.linspace(0,np.sqrt(n),40):
                    obj=.25*norm/np.sqrt(cells)*(1-q)**grid+.5*np.sqrt(r+2*np.sqrt(r*t)+2*t)
                    k=budget(norm**2,cells,p,n,.25)
                    assert k==grid[obj.argmin()] and k>=last
                    last=k
    assert budget(12.,2,0,41,.25)==0


def test_exact_permutation():
    for a in [[.3],[1.,0.],[-.4,.7,.5,.5,-.2]]:
        vals=np.array(list(permutations(a)))
        for b in range(len(a)+1):
            ref=np.mean(vals[:,:b].sum(axis=1)**2)/(b+2.)
            assert null_term(len(a),sum(a),np.dot(a,a),b)==pytest.approx(ref,abs=1e-14)
    # Centering the score of one fixed split does not center the maximum.
    assert 2*null_term(4,0.,1.,2)==pytest.approx(1/6)


@pytest.mark.parametrize("binary",[True,False])
def test_control_reproduces_legacy_kernel_on_identical_proposals(binary):
    x,y=sample(binary)
    m=SearchBoost(seed=42,rounds=10,policy="profile",calibrate=False).fit(x,y)
    prep=prepare(x)
    depth=7 if binary else 3
    k=12 if binary else 3
    for j,path in enumerate(m.paths_):
        draw=proposals(prep,Profile(depth,16,1.,10),42 if not j else [42,48307,j])
        old=fit_path(prep,y.astype(float),Profile(depth,k,1.,10),draw[:,:,:k].copy())
        np.testing.assert_array_equal(old.splits,path.splits)
        np.testing.assert_allclose(old.values,path.values,atol=1.e-14)
        np.testing.assert_allclose(old.stats,path.stats,atol=1.e-14)


@pytest.mark.parametrize("center,geometry",[(False,False),(True,False),(False,True),(True,True)])
def test_dense_replay(center,geometry):
    # Rebuild the first few trees via dense matrix multiplication, including
    # null expectations via finite-population second moments and all path states.
    x,y=sample()
    model=SearchBoost(seed=19,rounds=6,center=center,geometry=geometry,calibrate=False).fit(x,y)
    prep=prepare(x)
    n=len(y)
    z=np.full((3,n),np.log((y.sum()+.5)/(n-y.sum()+.5)))
    draws=[proposals(prep,Profile(3,16,1.,6),19 if not j else [19,48307,j]) for j in range(3)]
    for t in range(6):
        prob=expit(z)
        dev=prob-prob.mean(axis=0)
        for j,path in enumerate(model.paths_):
            g=prob[j]-y
            ids=np.zeros(n,dtype=int)
            for d in range(3):
                parents=np.unique(ids)
                k=budget(g@g,len(parents),5,n,.25)
                assert model.attempts_[j,t,d]==k
                best=-np.inf
                winner=None
                second=np.zeros((n,n))
                for u in parents:
                    ix=np.flatnonzero(ids==u)
                    v=g[ix]
                    block=np.eye(len(ix))*np.mean(v**2)
                    if len(ix)>1:
                        block+=(1.-np.eye(len(ix)))*(v.sum()**2-v@v)/(len(ix)*(len(ix)-1))
                    second[np.ix_(ix,ix)]=block
                for col,jump in draws[j][t,d,:k]:
                    cut=prep[2][col,jump*prep[1][col]//(2**30)]
                    cells=ids+(1<<d)*(x[:,col]>cut)
                    if len(np.unique(cells))==len(parents):
                        continue
                    u=np.eye(2<<d)[cells]
                    h=u@np.linalg.solve(u.T@u+2.*np.eye(2<<d),u.T)
                    score=g@h@g
                    if center:
                        score-=np.sum(h*second)
                    if geometry:
                        score-=np.trace(dev@h@dev.T)/3.
                    if score>best+1.e-12:
                        best,winner=score,(col,cut,cells)
                if winner is None:
                    assert path.splits[t,d]==-1
                    break
                assert (path.splits[t,d],path.cuts[t,d])==winner[:2]
                ids=winner[2]
            u=np.eye(8)[ids]
            weights=-np.linalg.solve((u.T*(prob[j]*(1.-prob[j])))@u+np.eye(8),u.T@g)
            z[j]+=.04*u@weights
            np.testing.assert_allclose(path.values[t],.04*weights,atol=1.e-13)
    np.testing.assert_allclose(model.raw_margin(x),z.mean(axis=0),atol=1.e-13)


@pytest.mark.parametrize("policy",["adaptive","flat",6])
def test_calibration_and_fold_isolation(policy):
    x,y=sample()
    cv=list(StratifiedKFold(3,shuffle=True,random_state=51).split(x,y))
    args=dict(policy=policy,rounds=11,geometry=True)
    m=SearchBoost(**args,seed=5).fit(x,y,folds=cv)
    oof=np.empty(len(y))
    for k,(a,v) in enumerate(cv):
        sub=SearchBoost(**args,seed=5+k*8192,calibrate=False).fit(x[a],y[a])
        oof[v]=sub.raw_margin(x[v])
    full=SearchBoost(**args,seed=5+3*8192,calibrate=False).fit(x,y)
    np.testing.assert_allclose(m.coef_,refine(oof,y),atol=1e-6)
    np.testing.assert_allclose(m.raw_margin(x),full.raw_margin(x))
    np.testing.assert_allclose(m.predict_proba(x).sum(axis=1),1.)
    with pytest.raises(ValueError):
        m.fit(x,y,folds=[cv[0]]*3)


def test_constants_and_flat_schedule():
    x,y=sample()
    params=dict(rounds=15,calibrate=False)
    m=SearchBoost(**params).fit(x,y)
    flat=SearchBoost(**params,policy="flat").fit(x,y)
    assert m.attempts_.sum()==flat.attempts_.sum()
    assert np.ptp(flat.attempts_)<=1
    z=SearchBoost(**params).fit(np.ones_like(x),y)
    assert z.attempts_.sum()==0 and np.ptp(z.decision_function(x))==0
    y[:]=0
    z=SearchBoost(rounds=15).fit(x,y)
    assert z.fallback_ and np.allclose(z.predict_proba(x)[:,1],.5/(len(y)+1))


@pytest.mark.parametrize("bad",[dict(rounds=0),dict(policy=True),dict(policy=17),
                                 dict(policy=-2),dict(scale=np.nan),dict(center=2)])
def test_guardrails(bad):
    with pytest.raises(ValueError):
        SearchBoost(**bad).fit(*sample())
