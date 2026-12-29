"""Independent checks for AutoPairBoost, its training-only decisions and pilot."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit, log_expit, logit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils import get_tags

from boostpaths import autopair, holdout_data, random_sources
from boostpaths.autopair import (
    AutoPairBoost,
    RankSmoother,
    combine,
    fold_features,
    replay_decision,
)
from boostpaths.maxbias import MaxBiasBoost
from boostpaths.pairboost import paths


def sample():
    rng = np.random.default_rng(907)
    x = rng.normal(size=(36, 5))
    x[:, 1] = np.round(x[:, 1])
    x[:, 2] = 3.0
    y = (x[:, 0] * x[:, 1] + 0.3 * x[:, 4] > 0).astype(float)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=137).split(x, y))
    return x, y, folds


def kernel_oracle(x, y, q):
    # Direct comparison counts and a bordered linear system for the intercept.
    keep = np.ptp(x, axis=0) > 0

    def ranks(a):
        if not keep.any():
            return np.zeros((len(a), 1))
        return np.sign(a[:, None, keep] - x[None, :, keep]).mean(axis=1)

    basis = ranks(x)

    def kernel(a):
        return np.exp(-1.35 * ((ranks(a)[:, None] - basis[None]) ** 2).mean(axis=-1))

    n = len(x)
    lhs = np.ones((n + 1, n + 1))
    lhs[:n, :n] = kernel(x) + 0.5 * np.eye(n)
    lhs[n, n] = 0
    w = np.linalg.solve(lhs, np.r_[np.where(y, 1.0, -1.0), 0.0])
    score = kernel(q) @ w[:-1] + w[-1]
    return logit(np.clip((1.0 + score) / 2, 0.0125, 0.9875))


@pytest.mark.parametrize("constant", [True, False])
def test_smoother_ties_extrapolation_and_unsigned_labels(constant):
    x = np.array(
        [[1.0, 2.0, 3.0], [1, 1, 3], [2, 1, 3], [5, 4, 3], [5, 3, 3], [6, 2, 3]]
    )
    if constant:
        x[:] = 2.0
    y = np.array([0, 0, 1, 1, 0, 0], dtype=np.uint8)
    q = np.array([[-10, 1, 6], [1, 2, 3], [3, 4, 0], [9, 9, 0]])
    sm = RankSmoother.fit(x, y)
    assert abs(sum(sm.weights)) < 1.0e-12
    expected = kernel_oracle(x, y, q)
    np.testing.assert_allclose(sm.margin(q), expected, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(
        RankSmoother.fit(x**3, y).margin(q**3), expected, rtol=0, atol=1.0e-12
    )
    if constant:
        np.testing.assert_allclose(sm.margin(q), logit(2 / 6))
    for value in (0, 1):
        clipped = RankSmoother.fit(x, np.full(len(x), value)).margin(q)
        np.testing.assert_allclose(clipped, logit(0.9875 if value else 0.0125))


def test_guard_paired_loss_sign_threshold_and_tie():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    fresh = np.array([0.0, 1.0, -1.0, -1200.0])
    replay = np.array([-2.0, 0.5, 2.0, -1210.0])
    sign = 2 * y - 1
    diff = log_expit(sign * replay) - log_expit(sign * fresh)
    gain = diff.mean()
    spread = np.sqrt(sum((diff - gain) ** 2) / 12)
    assert gain > 0 and spread > 0
    for guard, answer in [
        (0, True),
        (gain / spread, False),
        (gain / spread + 1, False),
    ]:
        a, b, selected = replay_decision(y, fresh, replay, guard)
        assert a == pytest.approx(gain, abs=1.0e-12)
        assert b == pytest.approx(spread, abs=1.0e-12)
        assert selected is answer
    assert replay_decision(y, replay, replay, 0) == (0.0, 0.0, False)
    assert not replay_decision(y, replay, fresh, 0)[2]
    with np.errstate(invalid="ignore"), pytest.raises(ValueError):
        replay_decision(y, fresh, np.full(4, np.nan))


@pytest.mark.parametrize(
    "paired,smooth", [(False, False), (True, False), (False, True), (True, True)]
)
def test_prior_identity_and_intercept(paired, smooth):
    # No slope signal. Solve the only remaining scalar estimating equation.
    y = np.r_[np.zeros(13), np.ones(5)]
    w = combine(np.zeros((len(y), 4)), y, paired=paired, smooth=smooth, strength=3)
    b = brentq(lambda v: len(y) * expit(v) - y.sum() + 6 * v, -3, 3)
    a = 0.2 * paired
    k = 0.2 * smooth
    np.testing.assert_allclose(w, [1 - a - k, a, a / 2, k, b], rtol=0, atol=1.0e-7)


def test_calibration_nonnegative_boundary_and_optimizer_recovery(monkeypatch):
    x, y, _ = sample()
    scores = x[:, [0, 1, 3, 4]].copy()
    scores[:, 2] = 7 * (1 - 2 * y)
    w = combine(scores, y)
    assert w[2] == pytest.approx(0, abs=1.0e-10)
    # Derivative from the scalar squared penalties for G+A+K, A, I, K and offset.
    g, a, i, k, b = w
    total = g + a + k - 1
    residual = expit(scores @ w[:4] + b) - y
    gradient = np.r_[scores.T @ residual, residual.sum()] + 16 * np.array(
        [total, total + a - 0.2, i - 0.1, total + k - 0.2, b]
    )
    assert np.all(w[:-1] >= 0)
    assert gradient[2] > 0
    for j, d in enumerate(gradient):
        if j == 4 or w[j] > 1.0e-8:
            assert abs(d) < 1.0e-5
        else:
            assert d >= -1.0e-5
    monkeypatch.setattr(
        autopair, "minimize", lambda *a, **kw: SimpleNamespace(x=np.full(5, np.nan))
    )
    np.testing.assert_allclose(combine(scores, y), w, rtol=0, atol=2.0e-6)


def components(x, y, q, seed, policy):
    gate = MaxBiasBoost(mode="gate", seed=seed, calibrate=False).fit(x, y)
    models = paths(x, y, seed, policy, members=2)
    parts = np.mean([p.predict_parts(q) for p in models], axis=0)
    return np.column_stack([gate.raw_margin(q), parts, kernel_oracle(x, y, q)])


def test_every_oof_channel_matches_its_training_rows_and_seed():
    x, y, folds = sample()
    seed = 518
    oof = fold_features(x, y, folds, seed, 2)
    for k, (a, v) in enumerate(folds):
        for policy, cols in [("fresh", [0, 1, 2, 5]), ("coverage", [0, 3, 4, 5])]:
            expected = components(x[a], y[a], x[v], seed + 8192 * k, policy)
            np.testing.assert_allclose(oof[v][:, cols], expected, atol=2.0e-11, rtol=0)
    # Change every validation label, with fold assignments fixed.
    v = folds[0][1]
    modified = y.copy()
    modified[v] = 1 - y[v]
    again = fold_features(x, modified, folds, seed, 2)
    np.testing.assert_array_equal(again[v], oof[v])
    assert not np.array_equal(again, oof)


@pytest.mark.parametrize("policy", ["auto", "fresh", "coverage"])
def test_full_components_and_coefficients_follow_selected_policy(policy):
    x, y, folds = sample()
    seed = 42
    m = AutoPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
    oof = fold_features(x, y, folds, seed, 2)
    f = oof[:, 1] + oof[:, 2]
    r = oof[:, 3] + oof[:, 4]
    diff = log_expit((2 * y - 1) * r) - log_expit((2 * y - 1) * f)
    assert m.gain_ == pytest.approx(diff.mean(), abs=1.0e-12)
    assert m.spread_ == pytest.approx(diff.std(ddof=1) / 6, abs=1.0e-12)
    replay = (
        bool(diff.sum() > 0.5 * 6 * diff.std(ddof=1) + 1.0e-10)
        if policy == "auto"
        else policy == "coverage"
    )
    assert m.replay_ is replay
    assert m.policy_ == ("coverage" if replay else "fresh")
    cols = [0, 3, 4, 5] if replay else [0, 1, 2, 5]
    np.testing.assert_allclose(m.coef_, combine(oof[:, cols], y), atol=1.0e-10, rtol=0)
    q = x[:8] + 0.125
    design = components(x, y, q, seed + 24576, m.policy_)
    np.testing.assert_allclose(m.predict_components(q), design, atol=2.0e-11, rtol=0)
    np.testing.assert_allclose(
        m.raw_margin(q), design @ [0.6, 0.2, 0.1, 0.2], atol=1.0e-11
    )
    np.testing.assert_allclose(
        m.decision_function(q), design @ m.coef_[:-1] + m.coef_[-1], atol=1.0e-11
    )


def test_external_labels_cannot_affect_their_predictions_and_metrics():
    x, y, folds = sample()
    base = AutoPairBoost(seed=37, members=1)
    assert is_classifier(base) and not get_tags(base).classifier_tags.multi_class
    with pytest.raises(NotFittedError):
        base.predict(x)
    a, v = folds[0]
    changed = y.copy()
    changed[v] = 1 - y[v]

    # The outer split is held fixed, independent of both sets of labels.
    def out(labels):
        return cross_val_predict(base, x, labels, cv=folds, method="predict_proba")[v]

    proba = out(y)
    np.testing.assert_allclose(out(changed), proba, atol=1.0e-12, rtol=0)
    m = clone(base).fit(x[a], y[a])
    np.testing.assert_array_equal(m.classes_, [0, 1])
    np.testing.assert_allclose(m.predict_proba(x[v]), proba, atol=1.0e-12, rtol=0)
    z = m.decision_function(x[v])
    np.testing.assert_allclose(proba, np.column_stack([expit(-z), expit(z)]))
    np.testing.assert_array_equal(m.predict(x[v]), z > 0)
    np.testing.assert_allclose(m.decision_function(x[v[::-1]])[::-1], z, atol=1.0e-12)
    truth = y[v]
    assert log_loss(truth, proba) == pytest.approx(
        -log_expit((2 * truth - 1) * z).mean()
    )
    assert brier_score_loss(truth, proba[:, 1]) == pytest.approx(
        np.mean((truth - expit(z)) ** 2)
    )
    gaps = z[truth == 1, None] - z[truth == 0]
    assert roc_auc_score(truth, z) == pytest.approx(
        np.mean((gaps > 0) + 0.5 * (gaps == 0))
    )


@pytest.mark.parametrize("smooth", [True, False])
def test_gate_control_disables_pair_fitting_and_optional_smoother(monkeypatch, smooth):
    x, y, folds = sample()

    def forbidden(*args, **kwargs):
        pytest.fail("A disabled component was trained")

    monkeypatch.setattr(autopair, "paths", forbidden)
    if not smooth:
        monkeypatch.setattr(RankSmoother, "fit", forbidden)
    m = AutoPairBoost(policy="off", smooth=smooth).fit(x, y, folds=folds)
    assert m.policy_ == "off" and not m.replay_ and not m.paths_
    assert (m.smoother_ is not None) == smooth
    assert not np.any(m.coef_[1:3])
    np.testing.assert_allclose(m.raw_coef_, [1 - 0.2 * smooth, 0, 0, 0.2 * smooth, 0])
    if not smooth:
        assert m.coef_[3] == 0
        np.testing.assert_allclose(
            m.decision_function(x), m.coef_[0] * m.raw_margin(x) + m.coef_[-1]
        )


def test_constant_design_and_rare_class_clear_previous_fit():
    x, y, folds = sample()
    m = AutoPairBoost().fit(x, y, folds=folds)
    assert m.paths_ and m.anchor_ and m.smoother_ is not None
    constant = np.ones((9, 1))
    for hits in (0, 1, 2, 7, 8, 9):
        labels = (np.arange(9) < hits).astype(int)
        m.fit(constant, labels, folds=[])
        assert m.fallback_ and not m.paths_ and not m.anchor_ and m.smoother_ is None
        assert m.policy_ == "off" and not m.replay_ and m.gain_ == m.spread_ == 0
        np.testing.assert_allclose(m.predict_proba(constant)[:, 1], (hits + 0.5) / 10)
        np.testing.assert_allclose(
            m.raw_margin(constant), m.decision_function(constant)
        )
    m.fit(constant, np.arange(9) % 2)
    assert not m.fallback_ and np.isfinite(m.decision_function(constant)).all()
    with pytest.raises(ValueError):
        m.predict(x)


def test_bad_inputs_and_splits():
    x, y, folds = sample()
    for setting in (
        {"policy": "unknown"},
        {"smooth": 1},
        {"members": 0},
        {"members": True},
        {"strength": 0},
        {"strength": np.inf},
        {"guard": np.nan},
        {"guard": -1},
        {"seed": -1},
    ):
        with pytest.raises(ValueError):
            AutoPairBoost(**setting).fit(x, y)
    for a, b in [
        (x[:8], y[:8]),
        (x, y + 0.5),
        (x, y[:-1]),
        (x.ravel(), y),
        (x * np.nan, y),
    ]:
        with pytest.raises(ValueError):
            AutoPairBoost().fit(a, b)
    for broken in (folds[:2], [folds[0]] * 3, [(folds[0][1], folds[0][1]), *folds[1:]]):
        with pytest.raises(ValueError):
            AutoPairBoost().fit(x, y, folds=broken)
    labels = np.zeros(len(y))
    labels[folds[0][1]] = 1
    with pytest.raises(ValueError, match="Empty training class"):
        AutoPairBoost().fit(x, labels, folds=folds)


@pytest.mark.parametrize("task", ["cars", "cleveland", "vertebral", "maintenance"])
def test_local_pilot_replay(task):
    """Repeat zero, nested training budgets. Never download missing data in tests."""
    path = random_sources._CACHE / f"{random_sources._SOURCES[task].uci_id}.csv"
    if not path.is_file():
        pytest.skip(f"Optional public development cache absent: {path}")
    archive = Path(__file__).resolve().parents[1] / "research" / "auto064" / "pilot.csv"
    with archive.open(encoding="utf-8", newline="") as stream:
        records = [
            row
            for row in csv.DictReader(stream)
            if row["task"] == task
            and row["repeat"] == "0"
            and row["model"] == "weight_8_0.2_8.0"
        ]
    assert sorted(int(r["B"]) for r in records) == [64, 128]
    x, y = random_sources.load_task(task)
    index = (holdout_data.TASKS + random_sources.TASKS).index(task)
    order = np.random.default_rng([954171, index, 0]).permutation(len(y))
    seed = 1550000000 + 32768 * (4 * index)
    te = order[128:]
    for row in records:
        n = int(row["B"])
        tr = order[:n]
        inner = seed if n == 64 else 954171000 + 4 * index
        folds = StratifiedKFold(3, shuffle=True, random_state=inner).split(x[tr], y[tr])
        m = AutoPairBoost(seed=seed).fit(x[tr], y[tr], folds=folds)
        assert int(m.replay_) == int(row["replay"])
        loss = log_loss(y[te], m.predict_proba(x[te]))
        # The pilot used a looser stopping tolerance for L-BFGS-B.
        assert loss == pytest.approx(float(row["loss"]), abs=2.0e-7, rel=0)
