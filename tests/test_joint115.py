"""Direct checks of four-cell scores, conditional candidate scan and leaf games."""
from itertools import combinations
from math import comb

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.joint import PairedPredicateBoost, _four, _pack, _leaders
from research.joint115.run import covers, design


@pytest.mark.parametrize("n",[63,64,65,191,1024,2867])
def test_conditional_screen_is_centered_binary_gain(n):
    rng = np.random.default_rng(n)
    bits = rng.random((n,11)).T<.37
    y = rng.random(n)<.27
    def score(sub):
        b = np.logical_xor.reduce(bits[list(sub)])
        if min(b.sum(),n-b.sum()) < .1*n:
            return -1
        return float(((b-b.mean())@y)**2/(b.sum()*(n-b.sum())))
    winner,best = _four(_pack(bits),_pack(y[None,:])[0],n)
    assert score(winner)==pytest.approx(best)
    assert max(map(score,combinations(range(11),4))) == pytest.approx(best)


@pytest.mark.parametrize("mode",[0,1,2])
def test_leaders_vs_direct_table_enumeration(mode):
    rng = np.random.default_rng(413)
    x = (rng.random((15,200))<.5).astype("f")
    axis = np.arange(len(x))<6
    g,h = rng.normal(size=200).astype("f"), rng.uniform(.04,.25,200).astype("f")
    ids = _leaders(x,axis,g,h,6,2.,mode)
    def score(a,b=None):
        code = a if b is None else 2*a+b
        G = np.bincount(code.astype(int),weights=g)
        D = np.bincount(code.astype(int),weights=h)+2.
        if mode==2 and b is not None:
            return (np.dot([1,-1,-1,1],G/D))**2/np.sum(1./D)
        return np.sum(G*G/D)
    values = np.array([score(a) for a in x])
    for f in (0,1):
        assert values[ids[f,0]] == max(values[axis==(f==0)])
    for f in (2,3,4):
        options = [score(x[i],x[j]) for i,j in combinations(range(len(x)),2)
                   if 2+int(not axis[i])+int(not axis[j])==f
                   and (mode!=1 or values.argmax() in (i,j))]
        i,j = ids[f]
        if options:
            assert score(x[i],x[j]) == pytest.approx(max(options))
            if mode==1:
                assert i==values.argmax()
        else:
            assert (i,j)==(-1,-1)


def test_partial_factorial_exact_eight_way():
    x,y,test,p,cols = design(32,115011,.08)
    for block in np.split(test,32):
        assert len(np.unique(block[:,cols],axis=0))==256
        assert np.all(np.ptp(np.delete(block,cols,axis=1),axis=0)==0)
    model = PairedPredicateBoost(n_estimators=5,learning_rate=.2,random_state=115011).fit(x,y)
    assert covers(model.initial_pair_,cols)
    assert covers(model.initial_supports_,cols)
    f = model.decision_function(test)
    assert np.mean(np.logaddexp(0.,f)-p*f)<.56
    assert np.allclose(model.predict_proba(test).sum(axis=1),1.)


def brute(model,x,r,groups):
    n = groups.max()+1
    bits = ((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool)
    f = model.decision_function(np.where(bits[:,groups],x,r))
    return np.array([sum((f[s+(1<<j)]-f[s])/(n*comb(n-1,s.bit_count()))
                   for s in range(len(f)) if not s&(1<<j)) for j in range(n)])


def test_exact_eight_players_and_regrouping():
    x,y,test,p,cols = design(12,115012,.0)
    m = PairedPredicateBoost(n_estimators=1,random_state=115012).fit(x,y)
    assert covers(m.estimators_[0].columns[:2],cols)
    r = np.full(12,-1.)
    q = r.copy()
    q[cols[:7]] = 1.
    for n in (4,8):
        groups = np.zeros(12,int)
        groups[cols] = np.arange(len(cols))%n
        base, phi = m.explain(q[None,:],reference=r,groups=groups)
        np.testing.assert_allclose(phi[0],brute(m,q,r,groups),atol=1e-12)
        np.testing.assert_allclose(base+phi.sum(),m.decision_function(q[None,:])[0],atol=1e-12)


@pytest.mark.parametrize("mode",["joint","greedy","contrast"])
def test_tiny_and_constant(mode):
    x,y = np.ones((16,2)),np.arange(16)%3==0
    m = PairedPredicateBoost(strategy=mode,n_estimators=4)
    for k in (1,2):
        a = clone(m).fit(x[:,:k],y)
        assert np.isfinite(a.predict_proba(x[:,:k])).all()
        assert a.explain(x[:,:k])[1].sum()==0.


@pytest.mark.parametrize("p",[dict(strategy="none"),dict(l2=0.),dict(width=1),
                            dict(guard=1),dict(patience=0),dict(penalty=-1.)])
def test_options(p):
    with pytest.raises(ValueError):
        PairedPredicateBoost(**p).fit([[0],[1],[2],[3]],[1,1,0,0])
