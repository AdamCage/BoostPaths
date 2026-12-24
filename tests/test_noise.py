"""Independent checks for protocols 007–009."""
from itertools import permutations
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss

from boostpaths import noise, noise007, noise009
from boostpaths.cli import sha


def test_example_same_logit_different_regularizers():
    trajectories = [[0, .2, .4, .6, .8, 1], [0, .8, -.3, 1.4, .5, 1]]
    v = np.diff(trajectories)
    support = np.array([[8, 8, 8, 8, 8], [5, 0, 3, 8, 15]])
    r = noise.complexity(v, support)
    np.testing.assert_allclose(r["absolute"], [1., 1.])
    np.testing.assert_allclose(r["A"], [0., 4.], atol=1e-14)
    np.testing.assert_allclose(r["B"], [0., 4.73], atol=1e-14)
    np.testing.assert_allclose(r["C"], [0., 20.17], atol=1e-14)
    np.testing.assert_allclose(r["D"], [0., 3.61+7.84/2+6.76/3+1.96/4], atol=1e-14)
    altered = noise.complexity(v[:, [3, 0, 1, 2, 4]], support)
    np.testing.assert_allclose(altered["A"], r["A"])
    assert altered["C"][1] != pytest.approx(r["C"][1])
    zero = np.zeros_like(v)
    assert all(not a.any() for a in noise.complexity(zero, support).values())


def test_overlapping_noise_complement_and_consistency():
    y = np.arange(30, dtype=np.int8) % 2
    order = np.random.default_rng(42).permutation(len(y))
    edited = noise.corrupt(y, order, .2)
    positions = np.flatnonzero(edited != y)
    np.testing.assert_array_equal(positions, np.sort(order[:6]))
    np.testing.assert_array_equal(noise.corrupt(edited, order, .2), y)
    assert set(positions) <= set(np.flatnonzero(noise.corrupt(y, order, .4) != y))
    with pytest.raises(ValueError):
        noise.corrupt(y, order[:-1], .1)


def test_cosine_and_sign_null_enumerating_every_permutation():
    v = np.array([[2., 1., 0.], [-1., 0., 2.]])
    w = np.array([[0., -3., 1.], [1., -2., -1.]])
    def direct(a, b):
        return np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b)), np.mean(np.sign(a)==np.sign(b))
    paired = noise.stability(v, w)
    expected = np.mean([direct(a, b[list(idx)]) for a, b in zip(v, w) for idx in permutations(range(3))], axis=0)
    np.testing.assert_allclose([paired["cosine_null"], paired["signs_null"]], expected)
    same = noise.stability(v, v)
    assert same["cosine"] == pytest.approx(1)
    assert same["signs"] == 1
    assert same["prefix_rmse"] == same["endpoint_rmse"] == same["shape_rmse"] == 0
    linear = noise.stability(v, v+1.)
    assert linear["shape_rmse"] == pytest.approx(0)
    assert linear["endpoint_rmse"] == pytest.approx(3)


def test_loss_label_and_expectation():
    raw = np.array([-3., -.3, 1., 5.])
    y = np.array([0, 1, 1, 0])
    assert noise.loss(raw, y).mean() == pytest.approx(log_loss(y, expit(raw)))
    p = np.array([.1, .2, .25, .6])
    np.testing.assert_allclose(noise.loss(raw, p), -p*np.log(expit(raw))-(1-p)*np.log(1-expit(raw)))
    assert noise.calibration(np.array([.01, .09, .85, 1.]), np.array([0, 1, 1, 0])) == pytest.approx(2.05/4)


def test_fixed_size_partial_vs_least_squares_gap_identity():
    rng = np.random.default_rng(27)
    a, b, x, y = rng.normal(size=(4, 60))
    ctrl = np.column_stack((np.ones(len(a)), a, b, a+b))
    def residual(z):
        return z-ctrl@np.linalg.lstsq(ctrl, z, rcond=None)[0]
    expected = np.corrcoef(residual(x), residual(y))[0, 1]
    measured = noise007.partial(x, y, [a, b, a+b])
    assert measured == pytest.approx(expected)
    assert noise007.partial(x, y-b, [a, b]) == pytest.approx(expected)
    assert noise007.partial(x, y, [np.ones(len(x)), a, b]) == pytest.approx(expected)


def test_reversal_splits_actual_loss_and_excludes_zero():
    v = np.array([[1., -.5, .2, 0., -.4], [1., -.5, .2, 0., -.4]])
    p = np.array([.1, .9])
    r = noise009.changes(v, p)
    np.testing.assert_array_equal(r["turn"], [[False, True, True, False, False]]*2)
    np.testing.assert_allclose(r["net"], noise.loss(.7, p)-noise.loss(1., p))
    np.testing.assert_allclose(r["net"]+r["other"], noise.loss(.3, p)-np.log(2))
    assert r["net"][0] < 0 < r["net"][1]
    X = noise009.design(v, np.ones_like(v))
    np.testing.assert_array_equal(X["path"][0], X["path"][1])
    np.testing.assert_array_equal(X["control"], X["path"][:, :-5])


def test_pairing_bootstrap_constant_contrast():
    cfg = {"seed": 1, "replicates": 8, "bootstrap": 100, "worlds": ["one", "two", "three"]}
    shifts = np.repeat(np.array([[1.], [2.], [6.]]), 8, axis=1)
    res = noise.paired_summary(cfg, {"paired": shifts})
    assert res["paired"]["all"] == {"mean": 3., "low": 3., "high": 3.}


@pytest.mark.parametrize("ident", ["007", "008", "009"])
def test_inputs_and_metrics_reaggregation(ident):
    out = Path("results") / ident
    cfg, basis = noise.check(ident, out)
    manifest = noise.load(out / "manifest.json")
    assert manifest["metrics_sha256"] == sha(out / "metrics.csv")
    assert manifest["protocol_sha256"] == basis["protocol_sha256"]
    assert manifest["protocol_lock_sha256"] == sha(out / "protocol.lock.json")
    with (out / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = [{k: (v if k == "world" else (float(v) if v else None)) for k, v in r.items()}
                for r in csv.DictReader(file)]
    assert len(rows) == manifest["rows"]
    module = {"007": noise007, "008": noise, "009": noise009}[ident]
    summary = module.summarize(cfg, rows)
    assert json.dumps(summary, sort_keys=True) == json.dumps(manifest["outcome"], sort_keys=True)
    with pytest.raises(ValueError):
        module.summarize(cfg, rows[:-1])
