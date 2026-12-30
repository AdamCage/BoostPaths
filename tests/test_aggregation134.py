"""Verify the resampling laws, common validation rows and prefix selection."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone

from boostpaths.adaptive_paths import evidence, perturbations
from research.aggregation134 import run


@pytest.mark.parametrize("n", [1, 2, 9, 10])
def test_row_weight_laws(n):
    seed = 134011
    for law in run.IID:
        w = run.draws(law, n, seed)
        assert w.shape == (32, n) and w.min() >= 0
        np.testing.assert_array_equal(w, run.draws(law, n, seed))
        np.testing.assert_allclose(w.sum(1), n, atol=1e-12, rtol=0)
        if law == "iid_half":
            np.testing.assert_array_equal((w == 2).sum(1), n//2)
            np.testing.assert_array_equal((w == 0).sum(1), n//2)
            np.testing.assert_array_equal((w == 1).sum(1), n % 2)
            np.testing.assert_array_equal(w[:16], 1+perturbations(n, 16, seed)[::2])
            if n > 2:
                assert np.any(w[::2]+w[1::2] != 2)
        elif law == "dirichlet":
            assert w.min() > 0
            if n > 1:
                assert np.any(w != np.rint(w))
        else:
            np.testing.assert_array_equal(w, np.rint(w))
            if n > 2:
                assert w.max() > 2
    paired = perturbations(n, 64, seed)
    for count in (1, 4, 16):
        np.testing.assert_array_equal(paired[:2*count], perturbations(n, count, seed))


@pytest.mark.parametrize("law", [*run.IID, "paired16", "ordinary"])
def test_joint_weights_and_lower_median_from_likelihood_products(law):
    seed = 20
    rng = np.random.default_rng(128)
    y = rng.integers(0, 2, 11)
    traces = [rng.normal(size=(k, len(y))) for k in (3, 5, 1, 4)]
    curves = [(np.logaddexp(0., f)-y*f).mean(axis=1) for f in traces]
    if law in run.IID:
        draws = run.draws(law, len(y), seed)
    elif law == "ordinary":
        draws = np.ones((1, len(y)))
    else:
        draws = 1+perturbations(len(y), 16, seed)
    p, conditional = run.select_median(curves, traces, y, draws)
    normalized = []
    for row_weight in draws:
        scores = []
        for f in traces:
            prior = 1./np.arange(21, 21+len(f))
            likelihood = np.prod(expit((2*y-1)*f)**row_weight, axis=1)
            scores.extend(likelihood*prior/prior.sum())
        normalized.append(scores/np.sum(scores))
    joint = np.mean(normalized, axis=0)
    for i, block in enumerate(np.split(joint, [3, 8, 9])):
        assert p[i] == pytest.approx(block.sum(), rel=0, abs=1e-13)
        median = next(k for k in range(1, len(block)+1) if block[:k].sum() >= .5*block.sum())
        np.testing.assert_array_equal(conditional[i], [0.]*(median-1)+[1.])
    if law not in run.IID:
        actual, parts = evidence(curves, traces, y, run.PAIRS[law], seed)
        np.testing.assert_allclose(p, actual, atol=1e-14)
        for a,b in zip(conditional, parts, strict=True):
            np.testing.assert_array_equal(a, b)


def test_public_refits_and_shared_training_on_synthetic_data():
    rng = np.random.default_rng(134)
    x = rng.normal(size=(191, 8))
    y = (rng.normal(size=len(x))+x[:, 0]*x[:, 1]+x[:, 3] > .2).astype(int)
    test = rng.normal(size=(15, 8))
    val = np.arange(3, len(x), 5)[::-1]
    tr = np.setdiff1d(np.arange(len(y)), val)
    models = run.models(100011, n_estimators=9, patience=5)
    hashes = set()
    for name,model in run.blend.shared(models, x, y, tr, val):
        assert model.mode == "single" and model.coverage == .5
        full = clone(model).fit(x, y, validation_indices=val)
        np.testing.assert_array_equal(model.weights_, full.weights_)
        np.testing.assert_array_equal(model.rounds_, full.rounds_)
        np.testing.assert_array_equal(model.decision_function(test), full.decision_function(test))
        hashes.add(run.source.digest(*model.validation_curves_))
        if name == "paired16":
            old = run.blend.candidate("single", 100011).set_params(n_estimators=9, patience=5)
            old.fit(x, y, validation_indices=val)
            np.testing.assert_array_equal(model.decision_function(test), old.decision_function(test))
    assert len(hashes) == 1


def test_conditional_trace_variance_for_complementary_draws():
    # The pair means are all identical and the difference has squared norm .5.
    paired = np.tile(np.eye(2), (16, 1))
    result = run.dispersion(paired, paired)
    assert result["paired"] == 0.
    assert result["independent"] == pytest.approx(.5/32)
    assert result["direct"] == pytest.approx(.5/31)
    # With identical entries in each pair, the variance doubles.
    same = np.repeat(paired[:16], 2, axis=0)
    result = run.dispersion(same, paired)
    assert result["paired"] == pytest.approx(2*result["independent"])


def test_reject_invalid_weights_and_archive_changes():
    for w in (np.array([[2., -1.]]), np.array([[.4, .4]]), np.array([[1., np.nan]])):
        with pytest.raises(ValueError):
            run.select_median([np.ones(1)], [np.zeros((1, 2))], np.array([0, 1]), w)
    ref = dict(data_hash="data",split_hash="split",seed=1)
    record = dict(raw_hash="raw",pred_hash="pred",curves_hash="curves",conditional_hash="conditional",
                  rounds=[10]*6,weights=[1./6]*6,steps=60,logloss=.5,auc=.6,brier=.2)
    item = dict(**ref,task="synthetic",fits=[dict(record, model=name) for name in run.ARMS])
    old = ("data",record)
    run.check(item, ref, old)
    for field in run.REPLAY:
        other = deepcopy(item)
        other["fits"][0][field] = None
        with pytest.raises(ValueError):
            run.check(other, ref, old)
    item["fits"][-1]["curves_hash"] = "different"
    with pytest.raises(ValueError):
        run.check(item, ref, old)
