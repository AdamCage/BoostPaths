"""End-to-end guards on the anchored update, attribution and path ablations."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.context_paths import ContextPathBoost
from boostpaths.fast_routes import CompiledAligned
from boostpaths.partition_table import _encode
from boostpaths.refit_paths.model import MODES, RefitPathBoost, _train
from boostpaths.scale_paths.trajectory import prepare


def _sample():
    rng = np.random.default_rng(550)
    x = rng.normal(size=(880, 12))
    x[:,10] = -x[:,1]
    y = (x[:,2]+x[:,1]*x[:,5]+.6*rng.normal(size=len(x)) > .2).astype(int)
    return x, y, rng.normal(size=(13,12))


@pytest.mark.parametrize("pos,rate", [(1,.24),(3,.16)])
def test_first_table_addresses_and_true_applied_gain(pos, rate):
    x, y, _ = _sample()
    enc = prepare(x,96)
    spec = RefitPathBoost()._specs()[pos]
    diagnostics = {}
    for mode in MODES:
        (bias, _, _, tables), gates, mapped, trace = _train(enc, y, 35, 1, spec, mode)
        tree, = tables
        ids = tree.indices(enc[0])
        if mode=="axis":
            original, a, g = tree, ids, gates
        else:
            for k in ("nodes","routes","coords","fields","fanout"):
                np.testing.assert_array_equal(getattr(tree,k), getattr(original,k))
            np.testing.assert_array_equal(ids,a)
            np.testing.assert_array_equal(gates,g)
        diagnostics[mode] = trace
        if mode=="faster":
            np.testing.assert_array_equal(tree.values, 2.*original.values)
        elif mode!="axis":
            assert np.max(np.abs(tree.values))<=4.*rate+1e-14
            used = np.bincount(ids,minlength=len(tree.values))>0
            assert used.sum()==trace["occupied"] and trace["accepted"]>0
            np.testing.assert_array_equal(tree.values[~used], original.values[~used])
            def loss(t):
                return np.logaddexp(0., (1.-2.*y)*(bias+t.values[ids]))
            gain = np.bincount(ids, weights=loss(original)-loss(tree))
            assert gain.min()>=-1.e-12
            assert gain.sum()==pytest.approx(trace["saved"], abs=1.e-10)
    once, three, shrink = (diagnostics[k] for k in ("once","triple","shrink"))
    assert three["gain"]>=once["gain"]
    assert three["bound"]<=once["bound"]
    assert shrink["gain"]==three["gain"] and shrink["bound"]==three["bound"]
    assert shrink["mass"]<three["mass"]==three["occupied"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pos", [1,3])
def test_validation_prefix_matches_same_full_trajectory(mode, pos):
    x, y, z = _sample()
    encoded = prepare(x, 96)
    spec = RefitPathBoost()._specs()[pos]
    bins = _encode(z,encoded[1])
    target = np.arange(len(z))%2
    curve, _, inner = _train(encoded,y,81,12,spec,mode,(bins,target))
    (base, _, _, tables), _, _, full = _train(encoded,y,81,12,spec,mode)
    assert inner==full
    f = np.full(len(z),base)
    for value, table in zip(curve,tables,strict=True):
        f += table.values[table.indices(bins)]
        assert value==pytest.approx(np.logaddexp(0.,(1.-2.*target)*f).mean(),abs=1.e-13)


@pytest.mark.parametrize("mode", MODES)
def test_inference_and_hybrid_coalitions(mode):
    x, y, z = _sample()
    groups = np.r_[np.arange(6), np.arange(6)]
    model = clone(RefitPathBoost(n_estimators=9, random_state=14, mode=mode)).fit(x,y,groups=groups)
    control = ContextPathBoost(n_estimators=9, random_state=14, mode="axis").fit(x,y,groups=groups)
    pred = model.decision_function(z)
    for i in range(6):
        if mode=="axis" or i not in (1,3):
            np.testing.assert_array_equal(model.validation_curves_[i],control.validation_curves_[i])
            np.testing.assert_array_equal(model.pruning_stats_[i],control.pruning_stats_[i])
        if i in (1,3):
            assert model.rounds_[i]==len(model.estimators_[i][3])
    if mode=="axis":
        np.testing.assert_array_equal(pred,control.decision_function(z))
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


def test_invalid_refit():
    x,y,_ = _sample()
    with pytest.raises(ValueError,match="Invalid refit"):
        RefitPathBoost(mode="bad").fit(x,y)
