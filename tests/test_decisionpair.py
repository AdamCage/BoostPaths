"""Independent calibration, data isolation and pilot-transfer checks for 065."""

import csv
import gzip
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils import get_tags

from boostpaths import decision_kernel as dk
from boostpaths import decisionpair as dp
from boostpaths import random_sources
from boostpaths.decisionpair import DecisionPairBoost
from boostpaths.pairboost import schedule


def sample():
    rng = np.random.default_rng(998)
    x = rng.normal(size=(64, 7))
    x[:, :2] = np.sign(x[:, :2])
    x[:, -1] = 4
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    cv = list(StratifiedKFold(3, shuffle=True, random_state=51).split(x, y))
    return x, y, cv, rng.normal(size=(13, 7))


def prior(y):
    return np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))


def check_optimum(data, y, w, alpha, offset, paired):
    # Scalar residuals of the five penalties written directly in the free slopes.
    g, a, i, k, b = w
    err = expit(offset + data @ w[:4] + b) - y
    scale = g + a + k - alpha
    grad = np.r_[data.T @ err, err.sum()] + 16 * np.array(
        [scale, scale + a - 0.2 * alpha, i - 0.1 * alpha, scale + k - 0.3 * alpha, b]
    )
    keep = [0, 1, 2, 3] if paired else [0, 3]
    if not paired:
        assert a == i == 0
    assert min(w[:4]) >= 0
    for j in keep:
        assert abs(grad[j]) < 1.01e-5 if w[j] > 1.0e-12 else grad[j] >= -1.01e-5
    assert abs(grad[-1]) < 1.01e-5


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_centered_calibration_with_inactive_bounds(monkeypatch, paired, force_fallback):
    rng = np.random.default_rng(19)
    z = rng.normal(size=(70, 4))
    y = (z[:, 0] - z[:, 3] > 0.6).astype(float)
    if force_fallback:
        # Exercise the constrained face solver even on platforms where L-BFGS-B converges.
        monkeypatch.setattr(
            dp, "minimize", lambda f, x, **kw: SimpleNamespace(x=-np.ones_like(x))
        )
    w = dp.calibrate(z, y, prior(y), 0.67, paired)
    assert w[3] == 0
    check_optimum(z, y, w, 0.67, prior(y), paired)


def test_weighted_rank_scale_ties_and_kernel_projection():
    rng = np.random.default_rng(610)
    x = rng.integers([0, 0, 0, 0], [2, 1, 4, 7], size=(48, 4)).astype(float)
    y = (x[:, 0] + 0.4 * rng.normal(size=len(x)) > 0.5).astype(float)
    q = rng.uniform(-1, 6, (9, 4))
    idx = [0, 2, 3]
    m = dp.WeightedRanks.fit(x, y)
    assert [j for j, _ in m.columns] == idx

    def weight(j):
        values = []
        for cut in np.unique(x[:, j])[:-1]:
            left = x[:, j] <= cut
            diff = y[left].mean() - y[~left].mean()
            values.append(2 * abs(diff) * np.sqrt(left.sum() * (~left).mean()))
        return 1 + max(values)

    raw = np.array([weight(j) for j in idx])
    factor = np.sqrt(1.35 * raw / raw.sum())
    np.testing.assert_allclose(m.factor, factor)

    def basis(query):
        # Midranks in [-1,1] with ties contributing zero.
        return np.sign(query[:, None, idx] - x[None, :, idx]).mean(axis=1) * factor

    def kernel(query):
        diff = basis(query)[:, None] - basis(x)[None, :]
        return np.exp(-np.sum(diff**2, axis=2))

    n = len(x)
    lin = np.block(
        [
            [kernel(x) + 0.5 * np.eye(n), np.ones((n, 1))],
            [np.ones((1, n)), np.zeros((1, 1))],
        ]
    )
    sol = np.linalg.solve(lin, np.r_[2 * y - 1, 0.0])
    expected = 2 * np.arctanh(np.clip(kernel(q) @ sol[:-1] + sol[-1], -0.975, 0.975))
    np.testing.assert_allclose(m.basis, basis(x), atol=2.0e-15)
    np.testing.assert_allclose(m.margin(q), expected, atol=1.0e-12)
    scale = np.array([8.0, 0.25, 4.0, 2.0])
    alt = dp.WeightedRanks.fit(7 + x * scale, y)
    np.testing.assert_allclose(alt.margin(7 + q * scale), expected, atol=1.0e-12)


def columns(fitted, query, b):
    gate, pair, kernel = fitted
    g = np.mean([p.margins(query, (64, 512)) for p in gate], axis=0) - b
    u = np.mean([p.predict_parts(query) for p in pair], axis=0)
    return np.column_stack([g, u[:, 0] - b, u[:, 1], kernel.margin(query) - b])


def test_auto_single_policy_and_training_only_components(monkeypatch):
    x, y, folds, q = sample()
    seed = 106
    seen = []
    fit = dp.fit_base

    def capture(*args):
        seen.append(fit(*args))
        return seen[-1]

    monkeypatch.setattr(dp, "fit_base", capture)
    for module, key in [(dp, "paths"), (dk, "train")]:
        monkeypatch.setattr(
            module, key, Mock(side_effect=AssertionError("Second policy"))
        )
    spies = []
    for obj, key in [
        (dp, "paths_local"),
        (dp, "gate_paths"),
        (dp.WeightedRanks, "fit"),
        (dk, "train_local"),
    ]:
        spy = Mock(wraps=getattr(obj, key))
        spies.append(spy)
        monkeypatch.setattr(obj, key, spy)
    m = DecisionPairBoost(seed=seed).fit(x, y, folds=iter(folds))
    assert m.policy_ == "auto"
    # Two members of ONE policy per inner model and refit.
    assert [s.call_count for s in spies] == [4, 4, 4, 8]
    assert len(seen) == 4
    cv = np.zeros((len(y), 5))
    for k, train in enumerate([a for a, _ in folds] + [np.arange(len(y))]):
        for spy in spies[:3]:
            call = spy.call_args_list[k]
            np.testing.assert_array_equal(call.args[0], x[train])
            np.testing.assert_array_equal(call.args[1], y[train])
            if spy is not spies[2]:
                assert call.args[2] == seed + 8192 * k
        for c in spies[-1].call_args_list[2 * k : 2 * k + 2]:
            np.testing.assert_array_equal(c.args[2], y[train])
            assert c.args[-1] is True
        if k < 3:
            v = folds[k][1]
            cv[v] = columns(seen[k], x[v], prior(y[train]))
    raw = np.array([0.6, 0.2, 0.1, 0.2])
    s = np.sqrt(len(y)) * np.corrcoef(y, cv[:, 1:] @ raw)[0, 1]
    rho = np.clip(s / 4, 0, 1)
    alpha = 0.5 + 0.5 * np.clip(s / 6, 0, 1)
    assert (m.agreement_, m.rho_, m.alpha_) == pytest.approx((s, rho, alpha))

    def blend(z):
        return np.column_stack([(1 - rho) * z[:, 0] + rho * z[:, 1], z[:, 2:]])

    b = prior(y)
    w = m.coef_.copy()
    w[-1] -= b
    check_optimum(blend(cv), y, w, alpha, b, True)
    test = blend(columns(seen[3], q, b))
    np.testing.assert_allclose(m.predict_components(q), test, atol=1.0e-12)
    np.testing.assert_allclose(
        m.decision_function(q), test @ w[:4] + b + w[4], atol=1.0e-12
    )
    np.testing.assert_allclose(m.raw_margin(q), test @ raw + b, atol=1.0e-12)


def test_changing_validation_labels_cannot_change_own_oof_rows(monkeypatch):
    x, y, cv, _ = sample()
    out = []
    base = dp.base_columns

    def record(*args):
        out.append(base(*args))
        return out[-1]

    monkeypatch.setattr(dp, "base_columns", record)
    altered = y.copy()
    altered[cv[0][1]] = 1 - altered[cv[0][1]]
    for labels in (y, altered):
        DecisionPairBoost(seed=77).fit(x, labels, folds=cv)
    assert len(out) == 6
    np.testing.assert_array_equal(out[0], out[3])
    assert not np.array_equal(out[1], out[4])


def test_hand_conditional_projection_and_schedule():
    rng = np.random.default_rng(42)
    x = rng.integers([0, 0], [4, 5], size=(57, 2)).T.copy()
    bins = np.array([4, 5])
    y = ((x[0] > 0) == (x[1] > 2)).astype(float)

    def sign(z, t):
        return np.where(z > t, 1.0, -1.0)

    f = (2 * sign(x[0], 0) + sign(x[0], 1)) / 3
    f *= (sign(x[1], 1) + 2 * sign(x[1], 2) + sign(x[1], 3)) / 4

    def score(axis):
        r = f - np.array([f[axis == i].mean() for i in axis])
        return (r @ (2 * y - 1)) ** 2 / (r @ r)

    assert dk.conditional(x, bins, y, 0, 1, 0, 2) == pytest.approx(min(map(score, x)))
    assert dk.conditional(x, bins, (x[0] > 0).astype(float), 0, 1, 0, 2) < 1.0e-12
    p = 9
    cycle = 5
    edges, _ = schedule(p, 24, 92)
    graph = dk.adjacent(edges, p)
    for t, group in enumerate(edges):
        for a, b in group:
            visit = next(
                (
                    k
                    for k in range(t + 1, len(edges))
                    if (edges[k] == [a, b]).all(axis=1).any()
                ),
                t + cycle,
            )
            assert dk.delay(graph, t, a, b) == min(cycle, visit - t)


@pytest.mark.parametrize("policy", ["auto", "static", "coverage", "off"])
def test_repeatability_and_exact_spare_edge_count(policy):
    x, y, cv, q = sample()
    seed = 712
    model = DecisionPairBoost(policy=policy, seed=seed)
    assert model.fit(x, y, folds=cv) is model
    again = clone(model).fit(x, y, folds=cv)
    np.testing.assert_array_equal(
        model.decision_function(q), again.decision_function(q)
    )
    assert model.policy_ == policy
    if policy == "off":
        assert not model.paths_
        assert not model.predict_components(q)[:, 1:3].any()
        assert not model.coef_[1:3].any()
    else:
        assert len(model.paths_) == 2
        assert model.repeat_count_ > 0
    count = 0
    for member, path in enumerate(model.paths_):
        edges, _ = schedule(len(path.active), 128, [seed + 24576, 63071, member])
        allow = path.trace[:, 8]
        assert allow[0] == path.trace[0, 9] == 0
        if policy == "coverage":
            assert allow[1:].all() and model.permits_ == 254
        else:
            np.testing.assert_array_equal(allow[1:], path.trace[:-1, 7])
        for t in range(1, len(path.splits)):
            last = path.splits[t - 1, :2]
            offered = (
                allow[t] and last[1] >= 0 and not (edges[t] == last).all(axis=1).any()
            )
            assert path.trace[t, 9] == int(offered)
            count += int(offered)
    assert count == model.repeat_count_ <= model.permits_ <= 254
    assert model.replay_ == (count > 0)


def test_classifier_api_and_constant_refits():
    x, y, cv, q = sample()
    m = DecisionPairBoost(seed=24)
    assert is_classifier(m) and not get_tags(m).classifier_tags.multi_class
    with pytest.raises(NotFittedError):
        m.predict_proba(q)
    m.fit(x, y, folds=cv)
    np.testing.assert_array_equal(m.classes_, [0, 1])
    p = expit(m.decision_function(q))
    np.testing.assert_allclose(m.predict_proba(q), np.column_stack([1 - p, p]))
    np.testing.assert_array_equal(m.predict(q), p > 0.5)
    scores = cross_val_score(
        m, x, y, cv=cv, scoring="neg_log_loss", error_score="raise"
    )
    assert np.isfinite(scores).all() and max(scores) <= 0
    with pytest.raises(ValueError):
        m.predict(q[:, :-1])
    m.fit(np.ones_like(x), y)
    assert not m.fallback_ and m.repeat_count_ == 0
    assert np.ptp(m.decision_function(q)) < 1.0e-12
    for count in (0, 2, len(y) - 2, len(y)):
        m.fit(x, np.arange(len(y)) < count, folds=[])
        assert m.fallback_ and m.policy_ == "off"
        assert not m.anchor_ and not m.paths_ and m.smoother_ is None
        assert not m.permits_ and not m.repeat_count_
        np.testing.assert_allclose(
            m.predict_proba(q)[:, 1], (count + 0.5) / (len(y) + 1)
        )
        np.testing.assert_array_equal(m.decision_function(q), m.raw_margin(q))
    for kw in ({"seed": -1}, {"policy": "unknown"}):
        with pytest.raises(ValueError):
            DecisionPairBoost(**kw).fit(x, y)
    with pytest.raises(ValueError):
        m.fit(x, y, folds=cv[:2])


@pytest.mark.parametrize(
    "task,repeat", [("cars", 0), ("bands", 2), ("grid", 1), ("maintenance", 0)]
)
def test_pilot_evidence_log_loss(task, repeat):
    path = random_sources._CACHE / f"{random_sources._SOURCES[task].uci_id}.csv"
    if not path.is_file():
        pytest.skip(f"Optional public development cache absent: {path}")
    archive = (
        Path(__file__).resolve().parents[1]
        / "research"
        / "decision065"
        / "evidence.csv.gz"
    )
    with gzip.open(archive, mode="rt", encoding="utf-8", newline="") as stream:
        records = {
            (int(row["B"]), row["model"]): float(row["loss"])
            for row in csv.DictReader(stream)
            if row["task"] == task
            and row["panel"] == "dev"
            and int(row["repeat"]) == repeat
        }
    x, y = random_sources.load_task(task)
    rng = np.random.default_rng(
        [650101, int.from_bytes(task.encode(), "little"), repeat]
    )
    order = rng.permutation(len(y))
    seed = int(rng.integers(1 << 30))
    test = order[128:]
    for n in (64, 128):
        train = order[:n]
        for policy, i in (("auto", 11), ("fresh", 5), ("coverage", 7)):
            m = DecisionPairBoost(seed=seed, policy=policy).fit(x[train], y[train])
            key = "constant" if m.fallback_ else f"path{i}_floor2.0_weight0.0"
            actual = log_loss(y[test], m.predict_proba(x[test]), labels=[0, 1])
            # Pilot and estimator use slightly different stopping criteria.
            assert actual == pytest.approx(records[n, key], abs=2.0e-7, rel=0)
