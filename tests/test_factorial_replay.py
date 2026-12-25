"""Toy checks for the retrospective diagnostic redraws, without any real histories."""
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import factorial_replay as replay, temporal_core as c


def _predictions(z, features, shift, labels):
    """Direct augmented least squares, with a free intercept, for each response."""
    n, k = features.shape
    scale = features.std(axis=0)
    scale[scale < 1e-12] = 1.
    design = np.column_stack((np.ones(n), (features - features.mean(axis=0)) / scale))
    penalty = np.sqrt(.05 * n) * np.eye(k + 1)[1:]
    loss = np.logaddexp(0., (1. - 2*labels[:, :, None]) * z)
    rhs = np.vstack(((loss[:, :, 0] - loss[:, :, 1]).T, np.zeros((k, len(labels)))))
    coef = np.linalg.lstsq(np.vstack((design, penalty)), rhs, rcond=None)[0]
    return (shift / scale) @ coef[1:]


def test_conditional_moments_by_enumeration_and_both_redraw_columns():
    z = np.array([[-.7, .3], [1., 1.5], [-2., -.5], [0., 1.]])
    y = np.array([0, 1, 0, 0])
    p = np.array([.1, .6, .2, .4])
    target = .03
    X = np.array([[1., 1.], [1., 3.], [1., 0.], [1., 2.]])
    designs = dict(base=(X, np.array([0., .3])), order=(np.c_[X, z], np.array([0., .3, -.8, .2])))
    labels = np.array(list(product((0, 1), repeat=4)))
    mass = np.where(labels, p, 1-p).prod(axis=1)
    estimates = {m: _predictions(z, A, s, labels) for m, (A, s) in designs.items()}
    forecasts = {m: a[(labels == y).all(axis=1)].item() for m, a in estimates.items()}
    totals, errors = replay._replay(z, y, p, designs, forecasts, target, 37)
    assert errors.shape == (10000, 2)
    draws = np.random.default_rng(37).random((10000, 4)) < p
    ids = draws @ [8, 4, 2, 1]
    for j, name in enumerate(("base", "order")):
        pred = estimates[name]
        mean = mass @ pred
        expected = dict(variance=mass @ (pred - mean)**2, squared_bias=(mean-target)**2,
                        expected_mse=mass @ (pred-target)**2, observed_mse=(forecasts[name]-target)**2)
        for field, value in expected.items():
            assert totals[name+"_"+field] == pytest.approx(value, rel=0., abs=1e-13)
        np.testing.assert_allclose(errors[:, j], (pred[ids]-target)**2, rtol=0., atol=1e-13)
        with pytest.raises(ValueError, match=name):
            replay._replay(z, y, p, designs, {**forecasts, name: forecasts[name]+2e-10}, target, 37)


def test_047_key_order():
    assert replay.keys() == list(product(("consumer", "business", "proxy"), range(32)))


def test_toy_job_binds_the_original_features_and_never_redraws_future_labels(monkeypatch):
    key = "proxy", 2
    seed = 147200200
    X = np.linspace(-1., 1., 150)[:, None]
    test = np.array([[-.1], [.2]])
    far = np.array([[.2], [-.3], [1.]])
    diagnostic = c.Cohort(X, (X[:, 0] > .25).astype(int), .4 + .25*X[:, 0])
    fits = {"free": object(), "conservative": object()}
    marks = {"free": "m", "conservative": "k"}
    identity = dict(**marks, test_x=sha256(test.astype("<f8").tobytes()).hexdigest(),
                    target_x=sha256(far.astype("<f8").tobytes()).hexdigest())

    def fake_fit(k):
        assert k == (*key, "budget", 1000)
        return {"validation": diagnostic}, fits, marks

    def unlabeled(initial, *, blind):
        assert blind and initial == seed
        return {"test": test, "far": far}

    def matrices(groups, A, seeds):
        assert groups == list(fits.values()) and seeds == (seed+40, seed+41)
        return np.c_[A, .5*A], A, np.c_[A**2, A**3], None

    def forbidden(*args, **kwargs):
        pytest.fail("No future label generation or real training permitted")

    monkeypatch.setattr(replay.small, "_fit", fake_fit)
    monkeypatch.setattr(replay.ec, "new_x", unlabeled)
    monkeypatch.setattr(replay.diag, "_matrices", matrices)
    for module, name in ((replay.ec, "fit"), (replay.ec, "futures"),
                         (replay.ec, "probability"), (c, "draw"), (c, "score")):
        monkeypatch.setattr(module, name, forbidden)
    draws = np.random.default_rng(seed+60).random((10000, 150)) < diagnostic.p
    labels = np.vstack((diagnostic.y, draws[:8]))
    estimates = {}
    for method, width in (("base", 1), ("order", 3)):
        design, ref, new = [a**np.arange(1, width+1) for a in (X, test, far)]
        estimates[method] = _predictions(np.c_[X, .5*X], design, new.mean(0)-ref.mean(0), labels)
    frozen = {m: a[0] for m, a in estimates.items()}
    target = -.023
    monkeypatch.setattr(replay, "_archive", lambda folder: {key: (identity, frozen, target)})
    totals, errors = replay.job(key)
    assert (totals["world"], totals["rep"]) == key
    assert len(totals) == 10 and errors.shape == (10000, 2)
    for j, method in enumerate(("base", "order")):
        np.testing.assert_allclose(errors[:8, j], (estimates[method][1:]-target)**2, atol=1e-13)
    for field in identity:
        saved = identity[field]
        identity[field] = "changed"
        with pytest.raises(ValueError, match="Replayed"):
            replay.job(key)
        identity[field] = saved


def test_archive_joins_only_budget_1000_far_and_matches_both_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "keys", lambda: [("consumer", 0)])
    common = dict(world="consumer", rep=0, mode="budget", n=1000, horizon="far",
                  free="m", conservative="k", test_x="test", target_x="far")
    for mismatch in (False, True):
        forecasts = dict(**common, base=.2, order=.3)
        targets = dict(**common, expected_test=.125, expected_holdout=.375, expected=.25)
        if mismatch:
            targets["target_x"] = "other"
        hashes = {}
        for filename, row in (("forecasts.csv", forecasts), ("targets.csv", targets)):
            data = c.csv_bytes([dict(row, mode="train"), dict(row, n=3000),
                                dict(row, horizon="joint"), row])
            (tmp_path / filename).write_bytes(data)
            hashes[filename] = sha256(data).hexdigest()
        (tmp_path / "manifest.json").write_text(json.dumps(dict(stage=47, files=hashes)))
        replay._archive.cache_clear()
        if mismatch:
            with pytest.raises(ValueError, match="Different"):
                replay._archive(tmp_path)
        else:
            _, forecasts, target = replay._archive(tmp_path)["consumer", 0]
            assert forecasts == {"base": .2, "order": .3} and target == .25
