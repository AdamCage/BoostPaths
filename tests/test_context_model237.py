"""End-to-end tests, including disagreement between routing and attribution."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.context_paths import ContextPathBoost
from boostpaths.context_paths.model import MODES, _train, restore_masks
from boostpaths.fast_routes import CompiledAligned
from boostpaths.partition_table import _encode
from boostpaths.scale_paths.trajectory import prepare


def _design():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1024, 12))
    y = (x[:, 0]*x[:, 1] > 0) + .3*x[:, 2] + .3*rng.normal(size=len(x))
    return x, np.where(y>.5, "high", "low"), rng.normal(size=(17, 12))


@pytest.mark.parametrize("mode", MODES)
def test_whole_model_matches_reference_coalitions(mode):
    x, y, z = _design()
    groups = np.r_[np.arange(6), np.arange(6)]
    model = clone(ContextPathBoost(n_estimators=12, mode=mode)).fit(x, y, groups=groups)
    p = model.decision_function(z)
    side = model.context_["full"]
    assert side["n"] == model.rounds_[0]
    if mode != "global":
        assert side["tables"] == 2*side["n"]-side["constant"] == len(model.estimators_[0][3])
        assert (side["pair"] > 0) == (mode == "joint")
        assert (side["wide"] > 0) == (mode != "shared")
        assert (side["distinct"] > 0) == (mode != "shared")
        tables = model.estimators_[0][3]
        for left, right in zip(tables[::2], tables[1::2], strict=True):
            assert not left.values[len(left.values)//2:].any()
            assert not right.values[:len(right.values)//2].any()
    ref = x[5]
    fast = CompiledAligned().capture(model)
    patterns = np.array(list(product([0,1], repeat=6)), bool)
    hybrids = np.where(patterns[:, None, groups], z, ref)
    logits = fast.decision_function(hybrids.reshape(-1, 12)).reshape(64, -1)
    brute = np.zeros((len(z), 6))
    for j in range(6):
        for i in np.flatnonzero(~patterns[:, j]):
            weight = 1./(6*comb(5, int(patterns[i].sum())))
            brute[:, j] += weight*(logits[i+(1 << (5-j))] - logits[i])
    for fitted in (model, fast, pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(p, fitted.decision_function(z))
        b, phi = fitted.explain(z, reference=ref, groups=groups)
        np.testing.assert_allclose(phi, brute, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(b+phi.sum(1), p, atol=1e-12, rtol=0.)


@pytest.mark.parametrize("mode", MODES)
def test_inner_curve_equals_direct_incremental_predictions(mode):
    x, labels, z = _design()
    y = (labels == "high").astype(int)
    target = np.arange(len(z)) % 2
    enc = prepare(x, 96)
    bins = _encode(z, enc[1])
    curve, _, inner = _train(enc, y, 143, 9, mode, (bins, target))
    (bias, cuts, sizes, tables), _, full = _train(enc, y, 143, 9, mode)
    assert inner == full
    f = np.full(len(z), bias)
    it = iter(tables)
    for loss in curve:
        first = next(it)
        f += first.values[first.indices(bins)]
        if mode!="global" and len(first.values)>1:
            second = next(it)
            f += second.values[second.indices(bins)]
        assert loss == pytest.approx(np.mean(np.logaddexp(0.,f)-target*f), abs=1e-14)
    assert next(it, None) is None


def test_projected_masks_preserve_opposite_side_constant():
    x, labels, z = _design()
    enc = prepare(x, 96)
    (_, cuts, _, tables), _, _ = _train(enc, (labels=="low").astype(int), 8, 8, "joint")
    rng = np.random.default_rng(53)
    for table in tables:
        table.values[:] = rng.normal(size=len(table.values))
    bins = _encode(z, cuts)
    def logits():
        return sum(t.values[t.indices(bins)] for t in tables)
    saved = logits()
    restore_masks(tables)
    np.testing.assert_allclose(logits(), saved, atol=1e-14, rtol=0.)


@pytest.mark.parametrize("mode", MODES[1:])
def test_no_active_column(mode):
    x = np.ones((100, 4))
    enc = prepare(x, 96)
    (_, _, _, trees), gates, full = _train(enc, np.arange(100)%3==0, 7, 5, mode)
    assert len(trees) == full["constant"] == full["tables"] == 5
    assert not gates.any() and all(len(t.values)==1 for t in trees)
    restore_masks(trees)


def test_wrong_mode():
    x, y, _ = _design()
    with pytest.raises(ValueError, match="Invalid context"):
        ContextPathBoost(mode="bad").fit(x, y)
