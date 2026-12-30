"""Integration guards for HingePathBoost and its per-address interaction audit."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.cube_paths.model import CubePathBoost
from boostpaths.hinge_paths.model import HingePathBoost, RECIPES, MODES, PAIRING, _train
from boostpaths.hinge_paths.pack import pack
from boostpaths.fork_table import coordinates
from boostpaths.fast_routes import CompiledAligned
from boostpaths.partition_table import _encode
from boostpaths.refit_paths.model import _train as original_train
from boostpaths.scale_paths.trajectory import prepare
from research.hinge241.diagnose import moved, summarize_tree, energies


def _sample():
    rng = np.random.default_rng(550)
    x = rng.normal(size=(880, 12))
    x[:,10] = -x[:,1]
    y = (x[:,2]+x[:,1]*x[:,5]+.6*rng.normal(size=len(x)) > .2).astype(int)
    return x, y, rng.normal(size=(13,12))


def test_replica_exact_path_for_same_seed():
    x,y,_ = _sample()
    enc = prepare(x,96)
    recipe = HingePathBoost()._specs()[3]
    fit, gates, count, trace = _train(enc, y, 44, 13, "replica")
    original, old, mapped, counters = original_train(enc,y,44,13,recipe,"shrink")
    np.testing.assert_array_equal(gates, old)
    assert count == mapped and all(trace[k]==v for k,v in counters.items())
    for tree, expected in zip(fit[3], original[3], strict=True):
        for k in ("nodes","routes","coords","fields","fanout","values"):
            np.testing.assert_array_equal(getattr(tree,k),getattr(expected,k))


@pytest.mark.parametrize("recipe", RECIPES)
def test_candidate_width_and_validation_reconstruction(recipe):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1750,70))
    x[:,4] = 9.
    y = (rng.random(len(x)) < (.03+.55*(x[:,0]>0)+.38*(x[:,1]>np.sign(x[:,0])))).astype(int)
    enc = prepare(x,96)
    bins = _encode(x[:37],enc[1])
    target = np.arange(37)%2
    curve, _, inner = _train(enc,y,102,12,recipe,(bins,target))
    (base, _, _, tables), _, _, full = _train(enc,y,102,12,recipe)
    assert inner==full
    mode, rate, wide = RECIPES[recipe]
    assert full["width"] == (64 if wide else 24)
    assert sum(len(moved(tree,enc[2])[1]) for tree in tables)==full["moved"]
    if not mode:
        assert full["moved"]==full["cost"]==full["distance"]==0
    if mode==1:
        assert full["moved"]>0 and full["cost"]==0.
    if mode==2:
        assert full["moved"]>0 and full["cost"]>0.
    f = np.full(len(target),base)
    for value, tree in zip(curve,tables,strict=True):
        assert np.max(np.abs(tree.values))<=4.*rate+1.e-12
        f += tree.values[tree.indices(bins)]
        assert value==pytest.approx(np.logaddexp(0.,(1.-2.*target)*f).mean(),abs=1.e-13)


@pytest.mark.parametrize("mode", MODES)
def test_fit_reuse_inference_and_hybrid_coalitions(mode):
    x, y, z = _sample()
    groups = np.r_[np.arange(6), np.arange(6)]
    model = clone(HingePathBoost(n_estimators=9, random_state=14, mode=mode)).fit(x,y,groups=groups)
    pred = model.decision_function(z)
    a, b = PAIRING[mode]
    assert (model.path_variants_[1], model.path_variants_[3])==(a,b)
    ctrl = "axis" if b=="axis" else "lattice"
    other = CubePathBoost(n_estimators=9, random_state=14, mode=ctrl).fit(x,y,groups=groups)
    if mode==ctrl:
        np.testing.assert_array_equal(pred,other.decision_function(z))
        assert model.refinement_==other.refinement_
    for i in (0,2,3,4,5):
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


def test_repeated_raw_column_does_not_count_as_isolated():
    # The third block overflows the map. Decode the two separate axes.
    sizes = np.full(4, 9)
    grid = np.array(list(product(range(9),repeat=4)),dtype=np.uint8).T
    f = np.array([0,1,1,2,3,1])
    c = np.array([0,2,6,4,2,3])
    z = np.array([0,3,6,7,2,5])
    tree = pack(f,c,z,np.linspace(-.4,.4,64),sizes,coordinates(sizes))
    assert tuple(tree.fanout)==(4,4,2,2)
    assert moved(tree,sizes)==(list(f),[(0,0,1,0,2,3),(2,1,2,6,4,7),(4,3,1,2,3,5)])
    assert summarize_tree(tree,grid,sizes,2)==(3,[])


@pytest.mark.parametrize("k", [0,2,4])
def test_one_pair_audit_matches_product_integration(k):
    rng = np.random.default_rng(20)
    grid = rng.integers(0,5,size=(6,51),dtype=np.uint8)
    sizes = np.full(6,5)
    cuts = np.ones(6,np.int64)
    other = cuts.copy()
    other[k+1] = 3
    tree = pack(np.arange(6),cuts,other,rng.uniform(-.4,.4,64),sizes,coordinates(sizes))
    count, items = summarize_tree(tree,grid,sizes,42)
    assert count==len(items)==1
    t,lo,j,hi = energies(items[0],grid.shape[1])
    x,y,z = np.indices((51,51,51)).reshape(3,-1)
    g = grid[:,z].copy()
    g[k],g[k+1] = grid[k,x],grid[k+1,y]
    pred = tree.predict(g,sizes).reshape(51,51,51)
    sub = pred-pred.mean(axis=1,keepdims=True)
    assert lo <= j <= hi
    assert t==pytest.approx((sub**2).mean(),abs=1.e-13)
    assert j==pytest.approx(sub.var(axis=0).mean(),abs=1.e-13)


def test_invalid_modes():
    x,y,_ = _sample()
    for bad in ("shrink","off",[],None):
        with pytest.raises(ValueError,match="Invalid hinge"):
            HingePathBoost(mode=bad).fit(x,y)
