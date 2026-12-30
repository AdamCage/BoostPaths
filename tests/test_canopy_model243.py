"""End-to-end checks for local two-field predicates."""
from itertools import combinations
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.canopy_paths import CanopyBoost
from boostpaths.canopy_paths.model import MODES, _encode


def sample(seed=43):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2048,7))
    a,b = x[:,0]>0,x[:,1]>0
    y = (rng.random(len(x)) < (.14+.39*(a^b)+.22*a+.19*(x[:,4]>0))).astype(int)
    return x,y


def coalitions(m,x,ref,groups):
    ids = set(groups)
    n = len(ids)
    out = np.zeros((len(x),n))
    for j in ids:
        for size in range(n):
            for subset in combinations(sorted(ids-{j}),size):
                a = np.where(np.isin(groups,subset),x,ref)
                b = np.where(groups==j,x,a)
                out[:,j] += (m.decision_function(b)-m.decision_function(a))/(n*comb(n-1,size))
    return out


@pytest.mark.parametrize("mode",MODES)
def test_refit_decision_and_grouped_shapley(mode):
    x,y = sample()
    t = np.where(y,"hit","miss")
    m = CanopyBoost(mode=mode,n_estimators=16,max_depth=5).fit(x[:1536],t[:1536],eval_set=(x[1536:],t[1536:]))
    f = m.decision_function(x[1536:])
    ll = np.logaddexp(0.,f*(2*y[1536:]-1)).mean()
    assert abs(ll-min(m.validation_curve_))<1e-12
    assert m.evaluated_==len(m.validation_curve_)
    assert m.n_estimators_==np.argmin(m.validation_curve_)+1
    assert np.array_equal(m.classes_,["hit","miss"])
    np.testing.assert_array_equal(m.predict(x[1536:]),np.where(f>0.,"miss","hit"))
    np.testing.assert_allclose(m.predict_proba(x[1536:])[:,1],expit(f))
    second = clone(m).set_params(n_estimators=m.n_estimators_).fit(x[:1536],t[:1536])
    np.testing.assert_array_equal(second.rules_,m.rules_)
    np.testing.assert_array_equal(second.values_,m.values_)
    np.testing.assert_array_equal(m.decision_function(x),pickle.loads(pickle.dumps(m)).decision_function(x))
    groups = np.array([3,3,2,2,1,1,0])
    base,phi = m.explain(x[-6:],reference=x[5],groups=groups)
    np.testing.assert_allclose(phi,coalitions(m,x[-6:],x[5],groups),rtol=0.,atol=2.e-13)
    np.testing.assert_allclose(base+phi.sum(axis=1),f[-6:],atol=1.e-13)
    assert m.counts_[:,5].sum()<=m.counts_[:,6].sum()
    assert np.all(m.counts_[:,4]+m.counts_[:,5]<=m.counts_[:,3])
    if mode=="axis":
        assert not m.counts_[:,1:3].any()
    if mode=="corner":
        assert not m.counts_[:,2].any()


def test_balanced_xor_is_a_branch_not_a_postprocessing_term():
    z = np.repeat(np.indices((2,2,2)).reshape(3,-1).T,120,axis=0)
    rng = np.random.default_rng(42)
    a,b,c = z.T
    y = ((a^b)==1).astype(int)
    # Same marginals for A and B. C controls strength, not the class frequency.
    for j in (0,1,2,3):
        part = np.flatnonzero((2*a+b==j)&(c==1))
        y[rng.choice(part,40,replace=False)] ^= 1
    m = CanopyBoost(max_depth=2,n_estimators=1).fit(z,y)
    assert tuple(m.rules_[0,0])==(0,0,1,0,6)
    assert (m.rules_[0,1:,0]==2).all()
    assert len(np.unique(m.decision_function(z)))==4
    only = CanopyBoost(max_depth=2,n_estimators=1,mode="axis").fit(z,y)
    assert not only.decision_function(z).any()
    np.testing.assert_allclose(m.explain(z[::120],reference=z[0])[1],
                               coalitions(m,z[::120],z[0],np.arange(3)),rtol=0.,atol=1e-13)


def test_wrong_anchor_can_miss_xor():
    x = np.indices((2,2,2)).reshape(3,-1).T.repeat(60,axis=0)
    y = x[:,1]^x[:,2]
    m = CanopyBoost(max_depth=1,n_estimators=1).fit(x,y)
    assert not m.decision_function(x).any()
    assert m.rules_[0,0,0]==-1


def test_encoding_edge_and_prevent_validation_leakage():
    x = np.arange(1024.)[:,None]
    y = (x[:,0]>370.).astype(int)
    a = CanopyBoost(n_estimators=3,max_bins=256).fit(x,y)
    b = CanopyBoost(n_estimators=3,max_bins=256).fit(x,y,eval_set=(x*100,y))
    np.testing.assert_array_equal(a.thresholds_[0],b.thresholds_[0])
    cut = a.thresholds_[0][0]
    z = np.array([cut,np.nextafter(cut,np.inf),1.e9])[:,None]
    assert _encode(z,a.thresholds_).ravel().tolist()==[0,1,255]
    assert not (a.counts_[:,1:3]>0).any()


def test_constant_fields_stop_and_early_minimum():
    x = np.ones((100,5))
    y = np.arange(100)%2
    m = CanopyBoost(n_estimators=15,patience=3).fit(x,y,eval_set=(x,y))
    assert m.n_estimators_==1 and m.evaluated_==4
    assert not m.explain(x[:9],reference=x[17])[1].any()
    with pytest.raises(NotFittedError):
        CanopyBoost().decision_function(x)


@pytest.mark.parametrize("kw",[dict(max_depth=0),dict(max_depth=11),dict(max_bins=257),
                              dict(n_estimators=True),dict(l2=-1.),dict(l2=np.inf),
                              dict(patience=0),dict(learning_rate=np.nan),dict(mode="other")])
def test_bad_option(kw):
    with pytest.raises(ValueError):
        CanopyBoost(**kw).fit(*sample())


def test_bad_data_and_explanations():
    x,y = sample()
    with pytest.raises(ValueError):
        CanopyBoost().fit(x,y[:,None])
    with pytest.raises(ValueError):
        CanopyBoost().fit(x,np.ones(len(y)))
    with pytest.raises(ValueError):
        CanopyBoost().fit(x,y,eval_set=(x,y+1))
    m = CanopyBoost(n_estimators=3).fit(x,y)
    for bad in (x[:2,:3],x[0],np.full((2,7),np.nan)):
        with pytest.raises(ValueError):
            m.predict(bad)
    for bad in ([2]*7,np.arange(7.)/2,[1,0],[-1]*7):
        with pytest.raises(ValueError):
            m.explain(x[:2],reference=x[0],groups=bad)
    with pytest.raises(ValueError):
        m.explain(x[:2],reference=x[:2])
