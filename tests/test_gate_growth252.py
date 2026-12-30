"""Direct tests on growth, limiting cases and field-level Shapley values."""
from math import comb
from itertools import product

import numpy as np
import pytest
from sklearn.base import clone
from boostpaths.cycle_paths import CycleBoost
from boostpaths.shared_paths import SharedBoost


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1024,7))
    y = (2*(x[:,0]*x[:,1]>0.)+.8*x[:,3]+rng.normal(size=len(x))>1).astype(int)
    return x,y


@pytest.mark.parametrize("mode",["axis","common","cycle","veto","one","clip"])
def test_rules(mode):
    x,y = sample()
    f = CycleBoost(n_estimators=32,mode=mode).fit(x,y)
    assert np.array_equal(f.predict(x),clone(f).fit(x,y).predict(x))
    a = f.levels_
    used = a[:,:,9]>0
    proposed = a[:,:,11]>0
    assert (used<=proposed).all()
    np.testing.assert_allclose(a[:,:,7],a[:,:,10],atol=1.e-7)
    if mode!="axis":
        assert a[:,:,9].sum()>0
        assert np.all(a[:,:,13]<=a[:,:,14]+1.e-8)
        assert np.all(a[:,:,14]<=a[:,:,12]+1.e-8)
        assert np.all(a[:,:,17]<=a[:,:,16]+1.e-8)
        if mode in ("common","clip"):
            assert np.array_equal(proposed,used)
        else:
            assert np.all(a[:,:,13][used]>a[:,:,6][used]+f.fee_)
        if mode=="one":
            assert (a[:,:,16][proposed]==1).all()
        if mode in ("clip","one","cycle"):
            np.testing.assert_allclose(a[:,:,7][used],a[:,:,14][used]-f.fee_,atol=1.e-7)
    if mode in ("axis","common"):
        old = SharedBoost(n_estimators=32,mode="shared" if mode=="axis" else mode).fit(x,y)
        np.testing.assert_array_equal(old.rules_,f.rules_)
        np.testing.assert_array_equal(old.values_,f.values_)


def test_xor_and_continuation():
    x = np.repeat(list(product((0.,1.),repeat=2)),128,axis=0)
    x = np.column_stack((x,(np.arange(len(x))%8)==0))
    y = ((x[:,0]!=x[:,1])^(x[:,2]>0)).astype(int)
    f = CycleBoost(n_estimators=1,max_depth=2,l2=.1,learning_rate=1.).fit(x,y)
    assert f.rules_[0,0,4]==6 and (f.rules_[0,1:3,0]==2).all()
    assert f.levels_[0,0,6]==pytest.approx(0.,abs=1.e-12)
    np.testing.assert_array_equal(f.predict(x),y)


def test_endpoints():
    x,y = sample()
    old = CycleBoost(n_estimators=5,mode="common").fit(x,y)
    f = CycleBoost(n_estimators=5,radius=0.).fit(x,y)
    np.testing.assert_array_equal(old.rules_,f.rules_)
    np.testing.assert_allclose(old.values_,f.values_,atol=1.e-14)
    v = CycleBoost(n_estimators=1,radius=1.e4).fit(x,y)
    assert v.levels_[0,0,11] and v.levels_[0,0,5]==12
    assert not CycleBoost(n_estimators=3).fit(x[:,:1],y).levels_[:,:,11].any()
    assert not CycleBoost(n_estimators=2).fit(x*0.,y).levels_[:,:,8].any()


@pytest.mark.parametrize("mapping",[[0,1,1,2,2,3,3],[0,0,1,2,3,3,2],[0]*7])
def test_shapley_against_coalitions(mapping):
    x,y = sample()
    f = CycleBoost(n_estimators=24).fit(x,y)
    query,ref = x[:9],x[25]
    m = max(mapping)+1
    base,phi = f.explain(query,reference=ref,groups=mapping)
    games = [f.decision_function(np.where([(i>>j)&1 for j in mapping],query,ref)) for i in range(2**m)]
    assert base==pytest.approx(games[0][0],abs=1.e-12)
    for j in range(m):
        expected = sum((games[i|(1<<j)]-games[i])/(m*comb(m-1,i.bit_count()))
                       for i in range(2**m) if not (i>>j)&1)
        np.testing.assert_allclose(expected,phi[:,j],atol=1.e-11)


@pytest.mark.parametrize("settings",[dict(radius=-1),dict(logit_l2=np.nan),dict(radius=True),
                                    dict(interaction=-1),dict(learning_rate=2.),dict(max_depth=11),
                                    dict(max_bins=1),dict(mode="x"),dict(min_leaf=0),dict(l2=0.)])
def test_invalid(settings):
    with pytest.raises(ValueError):
        CycleBoost(**settings).fit(*sample())

def test_documented_anchor_blind_spot():
    # The second parity has no single-bit signal. Reusing the first
    # zero-scoring anchor can miss this disjoint second pair entirely.
    x = np.repeat(list(product((0.,1.),repeat=4)),32,axis=0)
    y = ((x[:,0]!=x[:,1])|(x[:,2]!=x[:,3])).astype(int)
    f = CycleBoost(n_estimators=1,max_depth=2,l2=.1,learning_rate=1.).fit(x,y)
    assert f.rules_[0,0,4]==6 and (f.rules_[0,1:3,4]==-1).all()
    assert np.mean(f.predict(x)==y)<1.
