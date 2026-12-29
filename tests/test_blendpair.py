"""067. BlendPairBoost estimator, OOF isolation and strict interaction admission."""

from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import get_tags

from boostpaths import blendpair as bp
from boostpaths.blendpair import BlendPairBoost
from boostpaths.signalpair import SignalPairBoost, inner_fit


def xor():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(96, 23))
    x[:, :2] = x[:, :2] > 0
    y = (x[:, 0] != x[:, 1]).astype(float)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=17).split(x, y))
    q = rng.normal(size=(17, x.shape[1]))
    q[:, :2] = q[:, :2] > 0
    return x, y, folds, q


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def test_constructor_clone_and_fit_reset():
    x, y, folds, q = xor()
    m = BlendPairBoost(seed=np.int64(17))
    assert m.get_params() == {"seed": 17, "policy": "auto"}
    assert is_classifier(m) and not get_tags(m).classifier_tags.multi_class
    with pytest.raises(NotFittedError):
        m.predict_components(q)
    before = x.copy(), y.copy()
    assert m.fit(x, y, folds=iter(folds)) is m
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(y, before[1])
    assert m.n_features_in_ == 23 and m.active_ and m.replay_
    np.testing.assert_array_equal(m.classes_, [0, 1])
    expected = m.decision_function(q)
    c = clone(m)
    with pytest.raises(NotFittedError):
        c.predict_proba(q)
    close(c.fit(x, y).decision_function(q), expected)
    for count in (0, 2, 94, 96):
        m.fit(x[:, :2], np.arange(len(y)) < count)
        assert m.n_features_in_ == 2 and m.policy_ == "off"
        assert m.fallback_ and not m.active_ and not m.replay_
        assert m.target_ is m.fitted_ is m.stumps_ is m.linear_ is None
        assert m.permits_ == m.repeat_count_ == 0
        assert not m.gains_ and not m.approved_
        assert m.rho_ == m.agreement_ == m.simple_weight_ == m.target_weight_ == 0.0
        close(m.linear_weights_, 0.0)
        prob = (count + 0.5) / 97
        close(m.predict_proba(q[:, :2])[:, 1], prob)
        close(m.predict_components(q[:, :2])[:, 1:], 0.0)
        with pytest.raises(ValueError):
            m.predict(q)
    close(m.fit(x, y).decision_function(q), expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": True},
        {"seed": 1.5},
        {"policy": "always"},
        {"policy": None},
    ],
)
def test_bad_options(kwargs):
    x, y, _, _ = xor()
    with pytest.raises(ValueError):
        BlendPairBoost(**kwargs).fit(x, y)


def test_invalid_fit_folds_and_query():
    x, y, folds, q = xor()
    m = BlendPairBoost()
    for a, b in [
        (x[:8], y[:8]),
        (x[:, :0], y),
        (x[:, 0], y),
        (x, y[:-1]),
        (x, y[:, None]),
        (x, np.arange(len(y)) % 3),
        (x, np.full(y.shape, np.nan)),
        (np.full(x.shape, np.inf), y),
    ]:
        with pytest.raises(ValueError):
            m.fit(a, b)
    for bad in (folds[:2], [folds[0]] * 3, [(folds[0][0], folds[0][0]), *folds[1:]]):
        with pytest.raises(ValueError):
            m.fit(x, y, folds=bad)
    with pytest.raises(ValueError, match="Both classes"):
        m.fit(x, np.isin(np.arange(len(y)), folds[0][1]), folds=folds)
    m.fit(x, y, folds=folds)
    for invalid in [q[:, 1:], q[:0], q[:, 0], np.full_like(q, np.nan)]:
        with pytest.raises(ValueError):
            m.predict_proba(invalid)


@pytest.mark.parametrize("n,p", [(9, 1), (24, 1), (64, 384)])
def test_extreme_widths_and_constant_columns(n, p):
    rng = np.random.default_rng(671)
    x = rng.normal(size=(n, p))
    y = np.arange(n) % 2
    m = BlendPairBoost(seed=13).fit(x, y)
    assert np.isfinite(m.decision_function(x)).all()
    if p == 1:
        assert not m.gains_ and m.target_ is None
    m.fit(np.ones_like(x), y)
    assert not m.fallback_ and not m.gains_ and m.target_ is None
    assert np.ptp(m.decision_function(np.ones_like(x))) < 1e-12


@pytest.mark.parametrize(
    ("policy", "inner", "final"),
    [
        ("off", "off", "off"),
        ("auto", "local", "auto"),
        ("final_fresh", "local", "fresh"),
        ("final_always", "local", "coverage"),
        ("local", "local", "local"),
        ("fresh", "fresh", "fresh"),
        ("coverage", "coverage", "coverage"),
    ],
)
def test_policies_signal_identity_and_replay_counts(monkeypatch, policy, inner, final):
    x, y, folds, q = xor()
    observed = Mock(wraps=bp.fit_block)
    monkeypatch.setattr(bp, "fit_block", observed)
    m = BlendPairBoost(seed=17, policy=policy).fit(x, y, folds=folds)
    assert [call.args[3] for call in observed.call_args_list] == [inner] * 3 + [final]
    assert [call.args[2] for call in observed.call_args_list] == [
        17 + 8192 * i for i in range(4)
    ]
    prior = SignalPairBoost(seed=17, policy=policy).fit(x, y, folds=folds)
    close(m.coef_, prior.coef_)
    z, change, simple, target = m.predict_components(q).T
    close(z, prior.decision_function(q))
    assert m.replay_ == prior.replay_ and m.active_ == prior.active_
    assert (m.permits_, m.repeat_count_) == (prior.permits_, prior.repeat_count_)
    assert m.gains_ == prior.gains_ and m.approved_ == prior.approved_
    assert m.replay_ == (m.repeat_count_ > 0)
    if final == "coverage":
        assert m.permits_ == 254 and m.repeat_count_ > 0
    if final in ("fresh", "off"):
        assert not m.repeat_count_
    if policy == "off":
        assert not m.fitted_[2] and not m.active_
        close(m.coef_[2:4], 0.0)
    # On these data the calibrated kernel weight and stump weight are both zero.
    close(change, 0.0)
    assert m.simple_weight_ == 0.0 and not np.any(simple)
    if policy != "auto":
        assert not m.gains_ and m.target_ is None and m.target_weight_ == 0.0
        close(target, 0.0)
        close(m.decision_function(q), prior.decision_function(q))
    else:
        assert m.target_ is not None and np.max(np.abs(target)) > 1.0
        close(m.decision_function(q) - prior.decision_function(q), target)


def binary_contrast(x, y, q):
    # Closed form for one binary partition per axis, without using the term fitter.
    patterns = np.array(list(product([0.0, 1.0], repeat=2)))

    def membership(rows):
        return np.all(rows[:, None, :2] == patterns[None, :, :], axis=2)

    counts = membership(x).sum(axis=0)
    assert min(counts) >= 3
    f = np.array([1.0, -1.0, -1.0, 1.0]) / counts
    f /= np.mean(abs(f))
    step = membership(x) @ f
    beta = (step @ y) / (1 + step @ step / 4)
    return (membership(q) @ f) * beta


def test_strong_xor_fold_weight_and_full_refit(monkeypatch):
    x, y, folds, q = xor()
    seen = Mock(wraps=bp.term)
    monkeypatch.setattr(bp, "term", seen)
    m = BlendPairBoost(seed=17).fit(x, y, folds=folds)
    assert m.target_.pair == (0, 1)
    assert max(m.gains_, key=m.gains_.get) == (0, 1)
    assert m.gains_[(0, 1)] > np.log(24)
    assert seen.call_count == 4
    cv, _ = inner_fit(x, y, 17, folds, "auto")
    u = w = 0.0
    for i, (a, v) in enumerate(folds):
        xx, yy, key = seen.call_args_list[i].args
        np.testing.assert_array_equal(xx, x[a])
        np.testing.assert_array_equal(yy, y[a])
        assert key == (0, 1)
        b = np.log((yy.sum() + 0.5) / (len(a) - yy.sum() + 0.5))
        ref = b + 0.7 * cv[v, 1] + 0.3 * cv[v, 2]
        d = binary_contrast(xx, yy, x[v])
        u += d @ (y[v] - expit(ref))
        w += d @ d / 4
    np.testing.assert_array_equal(seen.call_args_list[-1].args[0], x)
    np.testing.assert_array_equal(seen.call_args_list[-1].args[1], y)
    assert 0.0 < m.target_weight_ < 1.0
    close(m.target_weight_, u / (w + 4))
    close(m.target_.margin(q), binary_contrast(x, y, q))
    close(m.predict_components(q)[:, 3], m.target_weight_ * binary_contrast(x, y, q))
    # The targeted step survives a zero weight on the two ordinary pair paths.
    # A nonzero stump coefficient must shrink that step along with the base.
    original_mix = bp.mix

    def zero_paths(*args):
        coeff, linear, _, agreement, rho = original_mix(*args)
        coeff[2:4] = 0.0
        return coeff, linear, 0.25, agreement, rho

    monkeypatch.setattr(bp, "mix", zero_paths)
    m.fit(x, y, folds=folds)
    assert not m.active_ and not m.replay_ and not m.fitted_[2]
    assert m.target_ is not None and m.target_weight_ > 0
    z, change, stump, target = m.predict_components(q).T
    close(target, u / (w + 4) * binary_contrast(x, y, q))
    close(m.decision_function(q), 0.75 * (z + change + target) + 0.25 * stump)


def test_strict_admission_ties_and_only_nominating_folds(monkeypatch):
    x, y, folds, _ = xor()
    key = (0, 1)
    other = (2, 3)
    a, v = folds[1]
    ref = np.zeros(len(v))
    blocks = {key: [(a, v, ref)]}
    threshold = np.log(24.0)
    seen = Mock(wraps=bp.term)
    monkeypatch.setattr(bp, "term", seen)
    for value in (np.log(2.0) + 0.5, np.nextafter(threshold, -np.inf), threshold):
        assert bp.targeted(x, y, {key: value}, blocks) == (None, 0.0)
    assert seen.call_count == 0
    above = np.nextafter(threshold, np.inf)
    model, w = bp.targeted(x, y, {other: above, key: above}, blocks)
    assert model.pair == key and seen.call_count == 2
    np.testing.assert_array_equal(seen.call_args_list[0].args[0], x[a])
    d = binary_contrast(x[a], y[a], x[v])
    close(w, min(1.0, d @ (y[v] - 0.5) / (4 + d @ d / 4)))
    # Reversing only held-out labels must suppress refitting despite a high local gain.
    bad = y.copy()
    bad[v] = 1 - bad[v]
    assert bp.targeted(x, bad, {key: above}, blocks) == (None, 0.0)
    assert seen.call_count == 3
    assert bp.targeted(np.ones_like(x), y, {key: above}, blocks) == (None, 0.0)


def test_fold_isolation_and_replay_threshold(monkeypatch):
    x, y, folds, _ = xor()
    first = folds[0][1]
    oof = bp.heldout(x, y, folds, 17, "auto")
    changed = y.copy()
    changed[first] = 1.0 - changed[first]
    other = bp.heldout(x, changed, folds, 17, "auto")
    for d, e in zip(oof[:3], other[:3], strict=True):
        close(d[first], e[first])
    cut = np.log(2.0)
    fake = {
        (0, 1): cut,
        (0, 2): np.nextafter(cut, np.inf),
        (1, 3): np.nextafter(cut, -np.inf),
    }
    monkeypatch.setattr(bp, "heldout", lambda *args: (*oof[:3], fake, {}))
    m = BlendPairBoost(seed=17).fit(x, y, folds=folds)
    assert m.approved_ == {(0, 2)} and m.target_ is None and m.target_weight_ == 0.0


def test_nonzero_auxiliary_components_and_probability_mapping():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 7))
    y = (x[:, 1] > 0).astype(float)
    q = rng.normal(size=(19, 7))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=17).split(x, y))
    m = BlendPairBoost(seed=17).fit(x, y, folds=folds)
    cv, lin, simple, _, _ = bp.heldout(x, y, folds, 17, "auto")
    b = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    logits = lin + b
    loss = np.logaddexp(0.0, (1.0 - 2 * y[:, None]) * logits).sum(axis=0)
    odds = np.array([1.0, 2.0, 1.0]) * np.exp(-loss / 4)
    close(m.linear_weights_, odds / odds.sum())
    h = cv[:, :2] @ [1 - m.rho_, m.rho_]
    z = np.column_stack([h, cv[:, 2:]]) @ m.coef_[:4] + m.coef_[4]
    delta = simple + b - z
    v = delta @ delta / 4
    close(
        m.simple_weight_,
        np.clip((delta @ (y - expit(z)) - 0.5 * np.sqrt(v)) / (v + 4), 0, 0.75),
    )
    assert m.simple_weight_ > 0 and m.stumps_ is not None
    z, change, stump, target = m.predict_components(q).T
    assert np.ptp(change) > 1.0e-3 and np.ptp(stump) > 1.0
    kernel = m.fitted_[1]
    linear = m.linear_.design(q, kernel) @ m.linear_.beta
    expected_linear = np.average(linear, axis=1, weights=odds)
    close(change, 0.5 * m.coef_[1] * (expected_linear - kernel.margin(q) + b))
    close(stump, m.stumps_.margin(q))
    expected = (1 - m.simple_weight_) * (z + change + target) + m.simple_weight_ * stump
    close(m.decision_function(q), expected)
    p = expit(expected)
    close(m.predict_proba(q), np.column_stack([1 - p, p]))
    np.testing.assert_array_equal(m.predict(q), expected > 0)
