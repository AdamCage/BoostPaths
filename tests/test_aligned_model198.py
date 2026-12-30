"""Integration checks with genuinely different per-tree threshold grids."""
from itertools import product
from math import comb
import pickle
import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.compiled_fork import CompiledFork
from boostpaths.route_profiles import estimator
from boostpaths.subtree_trace import trace


def problem():
    rng = np.random.default_rng(198)
    x = rng.normal(size=(1440,6))
    y = (np.where(x[:,:4]>.45,1,-1).prod(axis=1)>0).astype(int)
    return x,y


def test_identical_control():
    x,y = problem()
    valid = np.arange(1200,1440)
    a = estimator("shared",17,12).fit(x,y,validation_indices=valid)
    b = AlignedRouteBoost(n_estimators=12,random_state=17,alignment="off").fit(x,y,validation_indices=valid)
    assert not b.aligned_counts_.any()
    for k in ("rounds_","weights_","pruning_stats_","validation_loss_"):
        np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
    np.testing.assert_array_equal(a.decision_function(x),b.decision_function(x))


@pytest.mark.parametrize("mode,grouped",list(product(("coarse","refine"),(False,True))))
def test_adjusted_grid_attributions(mode,grouped):
    x,y = problem()
    g = np.arange(6)%(3 if grouped else 6)
    d = 1+max(g)
    m = clone(AlignedRouteBoost(n_estimators=12,alignment=mode)).fit(x,y,groups=g)
    assert m.aligned_counts_.sum()>0
    assert not m.aligned_counts_[[0,2,3,4]].any()
    z = x[:4]
    with pytest.raises(ValueError,match="coordinates"):
        CompiledFork().capture(m)
    base,phi = m.explain(z,reference=x[82],groups=g)
    game = np.stack([m.decision_function(np.where((1<<g)&i,z,x[82])) for i in range(1<<d)])
    np.testing.assert_allclose(base,game[0],rtol=0.,atol=1.e-11)
    for j in range(d):
        target = sum((game[k+(1<<j)]-game[k])/(d*comb(d-1,k.bit_count()))
                     for k in range(1<<d) if not k&(1<<j))
        np.testing.assert_allclose(phi[:,j],target,atol=1.e-11,rtol=0.)
    saved = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(saved.predict_proba(z),m.predict_proba(z))
    for row,raw in zip(z,game[-1],strict=True):
        bias,steps = trace(saved,row)
        np.testing.assert_allclose(bias+sum(t.contribution for t in steps),raw,rtol=0.,atol=1.e-11)


@pytest.mark.parametrize("kw",[dict(n_estimators=False),dict(n_estimators=0),dict(random_state=-1),
                               dict(alignment="invalid")])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        AlignedRouteBoost(**kw).fit(*problem())
