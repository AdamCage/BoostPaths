"""Public competition estimator, training isolation and compiled explanations."""
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths import ScalePathBoost
from boostpaths.step_switch.model import CompetingRouteBoost


PARAMS = dict(random_state=2115, n_estimators=5)
GROUPS = np.array([0, 1, 2, 1, 3, 4, 5])
VA = np.arange(512, 640)


def cube():
    """Four complete training cubes, one validation cube and one dummy field."""
    x = np.tile(np.array(list(product((-1., 1.), repeat=7))), (5, 1))
    regime = x[:, [1, 2, 4, 6]].prod(axis=1)
    y = (np.where(regime > 0, x[:, 0], x[:, 5]) > 0).astype(int)
    return x, y


def bits(x, y):
    x, y = np.asarray(x), np.asarray(y)
    assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def equivalent(a, b, x):
    for attr in ("rounds_", "validation_loss_", "weights_", "initial_weights_", "center_",
                 "pruning_stats_", "aligned_counts_", "field_retention_", "field_energy_",
                 "field_scatter_", "mean_drift_", "rms_shift_", "classes_"):
        bits(getattr(a, attr), getattr(b, attr))
    for u, v in zip(a.validation_curves_, b.validation_curves_, strict=True):
        bits(u, v)
    for left, right in zip(a.estimators_, b.estimators_, strict=True):
        bits(left[0], right[0])
        bits(left[2], right[2])
        for c, d in zip(left[1], right[1], strict=True):
            bits(c, d)
        for t, u in zip(left[3], right[3], strict=True):
            for attr in ("nodes", "routes", "fanout", "fields", "values", "coords"):
                bits(getattr(t, attr), getattr(u, attr))
    for method in ("decision_function", "predict_proba", "predict"):
        bits(getattr(a, method)(x), getattr(b, method)(x))
    bits(a.explain(x, groups=GROUPS)[1], b.explain(x, groups=GROUPS)[1])


@pytest.mark.parametrize("mode,small", [("plain", False), ("pair", True),
                                        ("switch", True), ("all", True)])
def test_bitwise_scale_fallback(mode, small):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(112 if small else 490, 7))
    y = np.where(x[:, 0] + x[:, 4]*x[:, 2] > 0., "yes", "no")
    kwargs = dict(groups=GROUPS)
    if small:
        kwargs["validation_indices"] = np.arange(90, 112)
    expected = ScalePathBoost(**PARAMS).fit(x, y, **kwargs)
    m = CompetingRouteBoost(mode=mode, **PARAMS).fit(x, y, **kwargs)
    assert m.competition_ == dict(rule=None, refit=None,
                                  inner=["next"]*len(m.validation_curves_[1]),
                                  sequence=["next"]*m.rounds_[1])
    equivalent(m, expected, rng.normal(size=(9, 7)))


@pytest.fixture(scope="module")
def fitted():
    x, y = cube()
    result = {}
    for mode in ("plain", "pair", "switch", "all"):
        model = clone(CompetingRouteBoost(**PARAMS, mode=mode))
        assert is_classifier(model) and model.get_params() == dict(PARAMS, mode=mode)
        assert model.fit(x, y, groups=GROUPS, validation_indices=VA) is model
        assert model.n_features_in_ == 7
        assert not hasattr(clone(model), "competition_")
        result[mode] = model
    # Corrupt exactly three out of eight repetitions of each agreement.
    # The disagreement signal stays pure, with four selector signs.
    x = np.tile(x[:128], (16, 1))
    y = np.tile(y[:128], 16)
    y[(x[:, 0] == x[:, 5]) & ((np.arange(len(y))//128) % 8 < 3)] ^= 1
    result["noisy"] = CompetingRouteBoost(**PARAMS).fit(
        x, y, groups=GROUPS, validation_indices=np.arange(1024, 2048))
    return result


@pytest.mark.parametrize("mode", ["pair", "switch", "all"])
def test_winning_steps_and_preserved_paths(fitted, mode):
    m, base = fitted[mode], fitted["plain"]
    winner = "pair" if mode == "pair" else "switch"
    trace = m.competition_
    rule = trace["rule"]
    assert rule == trace["refit"]
    assert set(rule["columns"]) == {1, 2, 4, 6}
    assert {rule[k]["column"] for k in ("left", "right")} == {0, 5}
    assert trace["inner"] == trace["sequence"] == [winner]*5
    assert len(m.estimators_) == 6 and len(m.weights_) == 6
    assert min(m.weights_) >= 0 and sum(m.weights_) == pytest.approx(1.)
    bits(m.initial_weights_, m.weights_)
    for i, n in enumerate(m.rounds_):
        assert len(m.estimators_[i][3]) == n <= len(m.validation_curves_[i])
        assert m.validation_loss_[i] == m.validation_curves_[i][n-1]
        if i != 1:
            bits(m.validation_curves_[i], base.validation_curves_[i])
            bits(m.pruning_stats_[i], base.pruning_stats_[i])
            assert n == base.rounds_[i]
    for tree in m.estimators_[1][3]:
        np.testing.assert_array_equal(tree.fanout, [2, 2])
        assert set(tree.fields) == ({0, 5} if mode == "pair" else {0, 1, 2, 4, 5, 6})
    assert m.validation_loss_[1] < base.validation_loss_[1]


def test_inner_updates_ignore_validation_labels(fitted):
    x, y = cube()
    y[VA] = 1-y[VA]
    other = CompetingRouteBoost(**PARAMS).fit(x, y, validation_indices=VA, groups=GROUPS)
    first = fitted["all"]
    assert other.competition_["rule"] == first.competition_["rule"]
    assert other.competition_["inner"] == first.competition_["inner"] == ["switch"]*5
    assert other.rounds_[1] == 1 and first.rounds_[1] == 5
    # In each of the four pure leaves there are 128 identical training
    # labels. The signed logit magnitude evolves by one scalar Newton step.
    margin = 0.
    for i in range(5):
        prob = expit(margin)
        margin += .24 * min(4., 128*(1-prob)/(4 + 128*prob*(1-prob)))
        for model, sign in ((first, -1), (other, 1)):
            assert model.validation_curves_[1][i] == pytest.approx(
                np.logaddexp(0., sign*margin), rel=0., abs=2e-14)


def test_all_can_switch_between_contrast_and_tree(fitted):
    model = fitted["noisy"]
    path = model.competition_
    assert path["inner"] == path["sequence"] == ["contrast"]*4 + ["switch"]
    assert [len(t.fanout) for t in model.estimators_[1][3]] == [3, 3, 3, 3, 2]
    # First contrast has magnitude one on 512 disagreement rows, where
    # its sign matches the label. Agreement rows keep the initial logit.
    step = .24 * (512*.5)/(4 + 512*.25)
    expected = .5*(np.log(2.) + np.logaddexp(0., -step))
    assert model.validation_curves_[1][0] == pytest.approx(expected, rel=0., abs=2e-14)


@pytest.mark.parametrize("mode", ["all", "switch", "pair", "noisy"])
def test_snapshot_probabilities_and_exact_games(fitted, mode):
    m = fitted[mode]
    snap = CompiledAligned().capture(m)
    z = cube()[0][[0, 1, 25, 55, 66, 81, 110, 127]]
    ref = z[0]
    logits = m.decision_function(z)
    np.testing.assert_allclose(m.predict_proba(z), np.column_stack((expit(-logits), expit(logits))),
                               atol=1e-14, rtol=0.)
    np.testing.assert_array_equal(m.predict(z), (logits > 0).astype(int))
    for fn in ("decision_function", "predict_proba", "predict"):
        bits(getattr(m, fn)(z), getattr(snap, fn)(z))
    # The second game joins both experts and two selector columns.
    for groups in (None, np.array([3, 1, 2, 0, 1, 3, 0])):
        b, phi = m.explain(z, reference=ref, groups=groups)
        b_fast, fast = snap.explain(z, reference=ref, groups=groups)
        bits(b, b_fast)
        bits(phi, fast)
        np.testing.assert_allclose(b + phi.sum(axis=1), logits, atol=2e-12, rtol=0.)
        np.testing.assert_array_equal(phi[0], 0.)
        ids = np.arange(z.shape[1]) if groups is None else groups
        d = int(ids.max()+1)
        masks = np.arange(1 << d)[:, None, None] & (1 << ids)
        hybrids = np.where(masks, z, ref)
        game = m.decision_function(hybrids.reshape(-1, z.shape[1])).reshape(1 << d, len(z))
        np.testing.assert_allclose(game[0], b, atol=1e-13, rtol=0.)
        for j in range(d):
            bit = 1 << j
            exact = sum((game[k | bit]-game[k])/(d*comb(d-1, k.bit_count()))
                        for k in range(1 << d) if not k & bit)
            np.testing.assert_allclose(phi[:, j], exact, rtol=0., atol=2e-12)


def test_same_refit_when_all_winners_are_switch(fitted):
    equivalent(fitted["switch"], fitted["all"], cube()[0][:16])


@pytest.mark.parametrize("bad", [
    dict(mode=None), dict(mode="bad"), dict(mode=["pair"]), dict(mode="contrast"),
    dict(random_state=False), dict(random_state=-1), dict(n_estimators=0), dict(n_estimators=1.5),
])
def test_bad_parameters(bad):
    with pytest.raises(ValueError):
        CompetingRouteBoost(**bad).fit(*cube())


def test_bad_fit_inputs():
    x, y = cube()
    model = CompetingRouteBoost(n_estimators=1)
    with pytest.raises(NotFittedError):
        model.predict(x)
    for target in (np.zeros(len(y)), np.arange(len(y)) % 3, np.arange(len(y)) / len(y), y[:-1]):
        with pytest.raises(ValueError):
            model.fit(x, target)
    for indices in ([], [0, 0], [1.5], [-1], [len(y)], np.flatnonzero(y)):
        with pytest.raises(ValueError):
            model.fit(x, y, validation_indices=indices)
    for groups in (GROUPS+1, GROUPS.astype(float), GROUPS[:-1], np.full(7, -1)):
        with pytest.raises(ValueError):
            model.fit(x, y, groups=groups)
    for invalid in (np.nan, np.inf):
        x[0, 0] = invalid
        with pytest.raises(ValueError):
            model.fit(x, y)
