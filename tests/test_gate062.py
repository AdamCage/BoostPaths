"""Prefix choice, marginal prediction and control invariants for study 062."""

import sys
from pathlib import Path

import numpy as np
import pytest

from boostpaths.maxbias import MaxBiasBoost

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "gate062"))
from local_steps import inspect_steps
from matched import SELECTED, aligned, coupled, stream
from prefix import PrefixBoost, prepare, shuffle, train
from projection import parts
from simulation import KEYS, dataset


@pytest.mark.parametrize("rand", [False, True])
def test_actual_matched_rms_and_descent(rand):
    x, y, _, _, seed, _, _ = dataset(KEYS["pilot"], 5, "linear", 0.5)
    prep = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    draws, rng = stream(prep, SELECTED, 512, seed, 0)
    args = (*prep, y, draws, init, rng)
    if rand:
        perm = np.stack([rng.permutation(16) for _ in range(32)])
        res = aligned(*args, np.full(512, 0.011), perm)
    else:
        res = coupled(*args)
    cols, cuts, values, rms, _, skipped = res
    assert not skipped
    depth = (cols >= 0).sum(axis=2)
    assert (depth[0] != depth[1]).any()
    if rand:
        np.testing.assert_array_equal(depth[0] == 0, depth[1] == 0)
        np.testing.assert_array_equal(*np.sort(depth.reshape(2, 32, 16), axis=2))
    for k in range(2):
        key = np.zeros((len(y), 512), dtype=np.int64)
        for d in range(3):
            col = cols[k, :, d]
            key += (1 << d) * ((col >= 0) & (x[:, col] > cuts[k, :, d]))
        steps = values[k, np.arange(512), key]
        actual = np.sqrt(np.mean(steps**2, axis=0))
        np.testing.assert_allclose(actual, rms[k], rtol=0.0, atol=1.0e-15)
        z = init + np.column_stack([np.zeros(len(y)), steps.cumsum(axis=1)])
        losses = (np.logaddexp(0.0, z) - y[:, None] * z).mean(axis=0)
        assert np.diff(losses).max() < 2.0e-13
    np.testing.assert_allclose(rms[0], rms[1], rtol=0.0, atol=1.0e-15)


@pytest.mark.parametrize(
    "kind", ["continuous", "binary", "binary3", "constant", "tied"]
)
@pytest.mark.parametrize("mode", ["gate", "fb"])
def test_direct_vs_recursive(kind, mode):
    rng = np.random.default_rng(6250)
    x = rng.normal(size=(90, 8))
    test = rng.normal(size=(55, 8))
    if kind.startswith("binary"):
        x = np.sign(x)
        test = np.sign(test)
    if kind == "constant":
        x.fill(1.0)
    if kind == "tied":
        x = np.round(x)
        x[:, 3:5] = x[:, :2]
    y = rng.integers(2, size=len(x))
    params = {"mode": mode, "seed": 12, "rounds": 48, "fixed3": kind == "binary3"}
    ref = MaxBiasBoost(**params).fit(x, y)
    fit = PrefixBoost(**params).fit(x, y)
    assert fit.depth_ == ref.depth_
    # 062 always logs "positive score" in field 2. In 061 this is the
    # actual blending coefficient, identically one for every valid FB level.
    expected = ref.trace_.copy()
    if mode == "fb":
        np.testing.assert_array_equal(expected[..., 2], expected[..., 3] > 0)
        expected[..., 2] = expected[..., 0] > 1.0e-12
    np.testing.assert_array_equal(fit.trace_, expected)
    np.testing.assert_array_equal(fit.attempts_, ref.attempts_)
    np.testing.assert_allclose(fit.coef_, ref.coef_, atol=1.0e-12, rtol=0.0)
    for data in (x, test):
        np.testing.assert_allclose(
            fit.decision_function(data),
            ref.decision_function(data),
            atol=1.0e-12,
            rtol=0.0,
        )
        for a, b in zip(fit.paths_, ref.paths_, strict=True):
            np.testing.assert_allclose(
                a.margins(data, range(1, 49)),
                b.margins(data, range(1, 49)),
                atol=1.0e-12,
                rtol=0.0,
            )


@pytest.mark.parametrize("binary", [True, False])
def test_early_exit(binary):
    rng = np.random.default_rng(6251)
    x = rng.standard_normal((128, 12))
    if binary:
        x = np.sign(x)
    y = rng.integers(2, size=128)
    params = {"mode": "early", "seed": 6251}
    fast = PrefixBoost(**params).fit(x, y)
    slow = PrefixBoost(**params, exit_early=False).fit(x, y)
    assert fast.attempts_.sum() < slow.attempts_.sum()
    assert fast.inner_trials_ < slow.inner_trials_
    np.testing.assert_array_equal(fast.decision_function(x), slow.decision_function(x))
    for a, b in zip(fast.paths_, slow.paths_, strict=True):
        for field in ("splits", "cuts", "values", "stats"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_xor_recovery_and_root_only():
    x = np.tile(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]), (32, 1))
    y = (x[:, 0] != x[:, 1]).astype(float)
    draws = np.zeros((1, 3, 3, 2), dtype=np.int64)
    draws[0, 1, :, 0] = 1
    paths = [
        train(
            *prepare(x),
            y,
            draws,
            0.0,
            m,
            np.random.default_rng(1),
            np.zeros(1, np.int64),
            np.full(1, -1.0),
            True,
        )
        for m in range(3)
    ]
    gate, early, fb = paths
    assert gate[-1][0, 0, 0] < 0 < gate[-1][0, 1, 0]
    assert gate[-1][0, 2, 3] == 0
    np.testing.assert_array_equal(gate[0], [[0, 1, -1]])
    np.testing.assert_array_equal(early[0], [[-1, -1, -1]])
    np.testing.assert_array_equal(early[2], np.zeros((1, 8)))
    np.testing.assert_array_equal(gate[2], fb[2])
    np.testing.assert_allclose(gate[2][0, :4], np.array([-1, 1, 1, -1]) * 0.04 * 16 / 9)


def test_odd_projection_full_ensemble():
    x, y, test, _, seed, _, folds = dataset(KEYS["pilot"], 7, "sign", 0.5)
    fit = PrefixBoost(mode="gate", seed=seed, rounds=128).fit(x, y, folds=folds)
    test = test[:64]
    v, n = parts(fit, test)
    assert n["held"] == 0 and n["new"] > 0
    total = np.zeros(len(test))
    for a in [-1, 1]:
        for b in [-1, 1]:
            u = test.copy()
            u[:, 0] *= a
            u[:, 1] *= b
            total += a * b * 0.25 * fit.raw_margin(u)
    np.testing.assert_allclose(total, v["all"], atol=1.0e-14)
    np.testing.assert_allclose(
        v["all"], v["uninterrupted"] + v["recovered"], atol=1.0e-14
    )


def test_step_risk_on_unseen_sample():
    x, y, test, p, seed, _, folds = dataset(KEYS["pilot"], 4, "linear", 0.5)
    fit = PrefixBoost(mode="gate", seed=seed).fit(x, y, folds=folds)
    test, p = test[:128], p[:128]
    rows = inspect_steps(x, y, test, p, fit, {"seed": seed})
    assert len(rows) == 96
    states = [
        np.column_stack(
            [np.full(len(test), path.init), path.margins(test, range(1, 513))]
        )
        for path in fit.paths_
    ]
    for row in rows:
        t = row["tree"]
        z = states[row["path"]][:, t - 1 : t + 1]
        losses = (np.logaddexp(0.0, z) - p[:, None] * z).mean(axis=0)
        assert row["gate_risk"] == pytest.approx(losses[1] - losses[0], abs=1.0e-14)
        if row["early_depth"] == row["gate_depth"]:
            assert row["early_risk"] == row["gate_risk"]
            assert row["early_match"] == 0


def test_rand_schedule_and_fallback():
    rng = np.random.default_rng(525)
    x = rng.normal(size=(40, 9))
    y = np.zeros(40)
    y[:2] = 1.0
    fit = PrefixBoost(mode="rand", seed=10, rounds=45)
    fit.fit(x, y)
    assert fit.fallback_ and not fit.attempts_.any()
    np.testing.assert_allclose(fit.predict_proba(x)[:, 1], 2.5 / 41)
    depths = np.arange(45) % 4
    schedule = shuffle(depths, 52, 1)
    assert np.any(depths != schedule)
    for t in range(0, 45, 16):
        np.testing.assert_array_equal(
            np.sort(schedule[t : t + 16]), np.sort(depths[t : t + 16])
        )
