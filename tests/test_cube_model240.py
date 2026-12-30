"""End-to-end guards on the projected cube update, attribution and path ablations."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.cube_paths.model import MODES, CubePathBoost, _train
from boostpaths.cube_paths.kernel import smooth
from boostpaths.fast_routes import CompiledAligned
from boostpaths.partition_table import _encode
from boostpaths.refit_paths.model import RefitPathBoost, _train as original_train
from boostpaths.scale_paths.trajectory import prepare


def _sample():
    rng = np.random.default_rng(550)
    x = rng.normal(size=(880, 12))
    x[:,10] = -x[:,1]
    y = (x[:,2]+x[:,1]*x[:,5]+.6*rng.normal(size=len(x)) > .2).astype(int)
    return x, y, rng.normal(size=(13,12))


@pytest.mark.parametrize("neighbors", [True,False])
def test_first_table_addresses_and_true_applied_gain(neighbors):
    x, y, _ = _sample()
    enc = prepare(x,96)
    spec = RefitPathBoost()._specs()[3]
    (bias, _, _, [tree]), gates, _, trace = _train(enc, y, 35, 1, neighbors)
    (_, _, _, [anchor]), _, _, _ = original_train(enc, y, 35, 1, spec, "axis")
    (_, _, _, [revised]), g, _, proposal = original_train(enc, y, 35, 1, spec, "shrink")
    ids = tree.indices(enc[0])
    for other in (anchor,revised):
        for k in ("nodes","routes","coords","fields","fanout"):
            np.testing.assert_array_equal(getattr(tree,k), getattr(other,k))
        np.testing.assert_array_equal(ids,other.indices(enc[0]))
    np.testing.assert_array_equal(gates,g)
    p = 1/(1+np.exp(-bias))
    mass = np.bincount(ids,minlength=len(tree.values))*p*(1-p)
    expected = smooth(anchor.values,revised.values,mass,neighbors)
    np.testing.assert_allclose(tree.values,expected,rtol=0.,atol=2.e-14)
    assert all(trace[k]==v for k,v in proposal.items())
    assert 0 < trace["survived"] <= trace["accepted"]
    def loss(t):
        return np.logaddexp(0., (1.-2.*y)*(bias+t.values[ids]))
    gain = np.bincount(ids, weights=loss(anchor)-loss(tree))
    assert gain.min()>=-1.e-12
    assert gain.sum()>0
    if neighbors:
        assert trace["after"]+.5*trace["cost"] <= trace["energy"]+1.e-12


@pytest.mark.parametrize("neighbors", [True,False])
def test_validation_prefix_matches_same_full_trajectory(neighbors):
    x, y, z = _sample()
    encoded = prepare(x,96)
    bins = _encode(z,encoded[1])
    target = np.arange(len(z))%2
    curve, _, inner = _train(encoded,y,81,12,neighbors,(bins,target))
    (base, _, _, tables), _, _, full = _train(encoded,y,81,12,neighbors)
    assert inner==full
    f = np.full(len(z),base)
    for value, table in zip(curve,tables,strict=True):
        f += table.values[table.indices(bins)]
        assert value==pytest.approx(np.logaddexp(0.,(1.-2.*target)*f).mean(),abs=1.e-13)


@pytest.mark.parametrize("mode", MODES)
def test_inference_and_hybrid_coalitions(mode):
    x, y, z = _sample()
    groups = np.r_[np.arange(6), np.arange(6)]
    model = clone(CubePathBoost(n_estimators=9, random_state=14, mode=mode)).fit(x,y,groups=groups)
    pred = model.decision_function(z)
    for ctrl in ("axis","shrink"):
        other = RefitPathBoost(n_estimators=9, random_state=14, mode=ctrl).fit(x,y,groups=groups)
        if mode==ctrl:
            np.testing.assert_array_equal(pred,other.decision_function(z))
            assert model.refinement_==other.refinement_
        for i in range(6):
            if (i not in (1,3) or mode==ctrl or (ctrl=="axis" and i==1 and mode!="shrink")
                    or (ctrl=="shrink" and mode=="lattice" and i==3)):
                np.testing.assert_array_equal(model.validation_curves_[i],other.validation_curves_[i])
                np.testing.assert_array_equal(model.pruning_stats_[i],other.pruning_stats_[i])
    fast = CompiledAligned().capture(model)
    ref = x[7]
    cube = np.array(list(product([0,1],repeat=6)),bool)
    hybrids = np.where(cube[:,None,groups],z,ref)
    vals = fast.decision_function(hybrids.reshape(-1,12)).reshape(64,-1)
    exact = np.zeros((len(z),6))
    for j in range(6):
        for i in np.flatnonzero(~cube[:,j]):
            exact[:,j] += (vals[i+(32>>j)]-vals[i])/(6.*comb(5,int(cube[i].sum())))
    for obj in (model,fast,pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(obj.decision_function(z),pred)
        base, phi = obj.explain(z, reference=ref, groups=groups)
        np.testing.assert_allclose(phi,exact,rtol=0.,atol=2.e-12)
        np.testing.assert_allclose(base+phi.sum(1),pred,rtol=0.,atol=2.e-12)


def test_invalid_cube():
    x,y,_ = _sample()
    with pytest.raises(ValueError,match="Invalid cube"):
        CubePathBoost(mode="bad").fit(x,y)
