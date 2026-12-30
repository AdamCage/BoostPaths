"""Validation perturbations, horizon selection and folded prefix predictions."""
from itertools import combinations
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.adaptive_paths import AdaptiveTableBase, evidence, perturbations
from boostpaths.pathcontrast import path_weights
from research.blend128 import run


def sample():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(202, 7))
    y = (x[:, 2] - x[:, 1]*x[:, 3] + rng.normal(size=len(x)) > .2).astype(int)
    return x[:181], y[:181], x[181:], np.arange(0, 181, 5)[::-1]


@pytest.mark.parametrize("n", [1, 2, 13, 14])
def test_balanced_pairs(n):
    s = perturbations(n, 6, 55)
    assert s.shape == (12, n)
    np.testing.assert_array_equal(s, perturbations(n, 6, 55))
    np.testing.assert_array_equal(s[::2], -s[1::2])
    np.testing.assert_array_equal((s > 0).sum(axis=1), n//2)
    np.testing.assert_array_equal((s < 0).sum(axis=1), n//2)
    np.testing.assert_array_equal((s == 0).sum(axis=1), n % 2)
    np.testing.assert_array_equal((1+s).sum(axis=1), n)
    np.testing.assert_array_equal(s.mean(axis=0), 0.)
    if n > 2:
        assert not np.array_equal(s, perturbations(n, 6, 56))


def oracle(traces, y, seed, pairs, amplitude, temperature):
    # Compute products of row likelihoods directly. The same row multipliers
    # must score all paths, and normalization precedes averaging the draws.
    n = len(y)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(pairs):
        order = rng.permutation(n)
        for sign in (-1, 1):
            weight = np.ones(n)
            weight[order[:n//2]] += sign*amplitude
            weight[order[n//2:2*(n//2)]] -= sign*amplitude
            unnormalized = []
            for f in traces:
                prior = 1./np.arange(21, 21+len(f))
                for pi, row in zip(prior/prior.sum(), f, strict=True):
                    prob = expit((2*y-1)*row)
                    unnormalized.append(pi*np.prod(prob**(weight/temperature)))
            draws.append(unnormalized/np.sum(unnormalized))
    return np.mean(draws, axis=0)


@pytest.mark.parametrize("n,amp,temp", [(10, 1., 1.), (11, .5, .7), (9, .8, 2.)])
def test_evidence_matches_direct_paired_likelihoods_and_horizons(n, amp, temp):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=n)
    traces = [rng.normal(size=(k, n)) for k in (3, 5, 1)]
    curves = [(np.logaddexp(0., f)-y*f).mean(axis=1) for f in traces]
    mass = oracle(traces, y, 81, 5, amp, temp)
    blocks = np.split(mass, [3, 8])
    for coverage in (.5, .73, .9, 1.):
        weights, conditional = evidence(curves, traces, y, 5, 81, temp, coverage, amp)
        np.testing.assert_allclose(weights, [v.sum() for v in blocks], atol=1e-14)
        for block, actual in zip(blocks, conditional, strict=True):
            p = block/block.sum()
            stop = next((k for k in range(1, len(p)+1) if p[:k].sum() >= coverage), len(p))
            expected = np.zeros(stop)
            if coverage == .5:
                expected[-1] = 1.
            else:
                expected[:-1] = p[:stop-1]
                expected[-1] = p[stop-1:].sum()
            np.testing.assert_allclose(actual, expected, atol=1e-13)
            assert actual.sum() == pytest.approx(1.)
            if coverage == 1.:
                np.testing.assert_allclose(actual, p, atol=1e-13)
    unperturbed = path_weights(curves, len(y)/temp)
    for pairs, amplitude in ((0, 1.), (7, 0.)):
        w, conditional = evidence(curves, None, y, pairs, 81, temp, .5, amplitude)
        np.testing.assert_allclose(w, unperturbed[1], atol=1e-14)
        np.testing.assert_array_equal(list(map(len, conditional)), unperturbed[0])


def test_underflow_and_trace_errors():
    y = np.array([0., 1.])
    weights, parts = evidence([np.array([.5]), np.array([1200., 1100.])], None, y, 0, 0)
    np.testing.assert_array_equal(weights, [1., 0.])
    np.testing.assert_array_equal(parts[1], [1.])
    for curves, traces in (([np.array([.5])], [np.zeros((2, 2))]),
                           ([np.array([.5])], None), ([np.array([np.nan])], None)):
        with pytest.raises(ValueError):
            evidence(curves, traces, y, 2, 11)


def test_binary_contraction_and_three_candidate_rank_reversal():
    # Two rows and one prefix per path leave only one complementary pair.
    def masses(losses):
        losses = np.asarray(losses)
        traces = [np.log(np.expm1(row))[None, :] for row in losses]
        curves = [np.array([row.mean()]) for row in losses]
        return evidence(curves, traces, np.zeros(2), 1, 25)[0]
    p = masses([[.05, 1.05], [.9, .8]])[0]
    expected = .5*(1+np.sinh(.6)/(np.cosh(.6)+np.cosh(1.1)))
    assert p == pytest.approx(expected)
    assert .5 < p < expit(.6)
    p = masses([[4., 4.], [8.5, .5], [4.5, 4.5]])
    assert p[1] > p[0] > p[2]


def test_traces_match_explicit_predictions_on_held_out_rows():
    x, y, _, val = sample()
    tr = np.setdiff1d(np.arange(len(y)), val)
    model = AdaptiveTableBase(n_estimators=7, patience=8, random_state=57)
    for i in range(6):
        curve, trace = model._fit_curve(i, x[tr], y[tr], (x[val], y[val]))
        fitted = model._refit(i, len(curve), len(tr), x[tr], y[tr])
        direct = np.array([run.prefix(fitted, k).decision_function(x[val])
                           for k in range(1, len(curve)+1)])
        np.testing.assert_allclose(trace, direct, atol=1e-12, rtol=0)
        loss = np.logaddexp(0., direct*(1-2*y[val])).mean(axis=1)
        np.testing.assert_allclose(curve, loss, atol=1e-12, rtol=0)


@pytest.mark.parametrize("coverage", [.5, .9, 1.])
def test_survival_matches_every_explicit_stateless_prefix(coverage):
    from test_joint115 import brute

    x, y, test, val = sample()
    model = AdaptiveTableBase(n_estimators=9, patience=8, random_state=83,
                              coverage=coverage, pairs=4, shrink=0.)
    model.fit(x, np.where(y, "yes", "no"), validation_indices=val)
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    tr = np.setdiff1d(np.arange(len(y)), val)
    expected = np.zeros(len(test))
    for i, (path, probs, n) in enumerate(zip(model.estimators_, model.conditional_,
                                             model.rounds_, strict=True)):
        assert len(probs) == n
        fresh = model._refit(i, int(n), len(tr), x, y)
        mixture = np.zeros(len(test))
        for t, p in enumerate(probs, start=1):
            prefix = run.prefix(fresh, t)
            mixture += p*prefix.decision_function(test)
        np.testing.assert_allclose(path.decision_function(test), mixture, atol=1e-12, rtol=0)
        expected += model.weights_[i]*mixture
        if i == 2:
            for j, (tree, original) in enumerate(zip(path.estimators_, fresh.estimators_, strict=True)):
                np.testing.assert_allclose(tree.values, original.values*sum(probs[j:]), atol=1e-14)
    np.testing.assert_allclose(model.decision_function(test), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.predict_proba(test)[:, 1], expit(expected), atol=1e-12)
    ref = x[3]
    groups = np.array([0, 3, 2, 1, 3, 2, 0])
    base, phi = model.explain(test[:3], reference=ref, groups=groups)
    np.testing.assert_allclose(phi, [brute(model, row, ref, groups) for row in test[:3]],
                               atol=1e-11, rtol=0)
    np.testing.assert_allclose(base+phi.sum(1), expected[:3], atol=1e-11, rtol=0)
    if coverage > .5:
        assert np.count_nonzero(model.conditional_[2]) > 1


def test_shared_reproduces_all_public_arms_without_mutating_previous_fits():
    x, y, test, val = sample()
    tr = np.setdiff1d(np.arange(len(y)), val)
    models = {k:run.candidate(k, 13).set_params(n_estimators=8, patience=4) for k in run.ARMS}
    saved = {}
    for name, shared in run.shared(models, x, y, tr, val):
        public = clone(shared).fit(x, y, validation_indices=val)
        saved[name] = public.decision_function(test)
        for attr in ("rounds_", "weights_", "retention_"):
            np.testing.assert_array_equal(getattr(shared, attr), getattr(public, attr))
        for attr in ("conditional_", "validation_curves_"):
            for a, b in zip(getattr(shared, attr), getattr(public, attr), strict=True):
                np.testing.assert_array_equal(a, b)
    for name, model in models.items():
        np.testing.assert_array_equal(model.decision_function(test), saved[name])
    for a, b in combinations(models.values(), 2):
        assert not np.shares_memory(a.estimators_[2].estimators_[0].values,
                                    b.estimators_[2].estimators_[0].values)
        assert not np.shares_memory(a.estimators_[0].steps_[0].tree.values,
                                    b.estimators_[0].steps_[0].tree.values)
    restored = pickle.loads(pickle.dumps(models["adaptive"]))
    np.testing.assert_array_equal(restored.decision_function(test), saved["adaptive"])


def test_validation_and_invalid_options():
    x, y, test, val = sample()
    model = AdaptiveTableBase(n_estimators=3)
    with pytest.raises(NotFittedError):
        model.explain(test)
    for option in (dict(coverage=.49), dict(coverage=1.1), dict(amplitude=-.1),
                   dict(amplitude=1.1), dict(pairs=True), dict(pairs=-1), dict(pairs=.5),
                   dict(temperature=0.), dict(shrink=np.nan), dict(mode="bad"),
                   dict(detail_shrink=2.), dict(depth=9), dict(patience=False)):
        with pytest.raises(ValueError):
            clone(model).set_params(**option).fit(x, y)
    for indices in ([], [-1], [len(y)], [2, 2], np.flatnonzero(y)):
        with pytest.raises(ValueError):
            model.fit(x, y, validation_indices=indices)
    with pytest.raises(ValueError):
        model.fit(x, np.arange(len(y)) % 3)
    model.fit(x, y, validation_indices=val)
    with pytest.raises(ValueError):
        model.explain(test, groups=np.zeros(x.shape[1]-1))
