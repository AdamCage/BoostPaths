from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from boostpaths import early_audit as audit, early_audit_models as m


def test_panel_and_noncalendar_bank_holdout():
    assert len(set(m.design())) == len(m.design()) == 62
    blocks, spec, seed = m.panel("bank", 3, 15)
    X, y, X_test, y_test, _ = m.h.sample("bank", seed)
    assert spec == m.h.grid("standard")[15]
    np.testing.assert_array_equal(blocks["train"].X, X[:550])
    np.testing.assert_array_equal(blocks["validation"].y, y[550:])
    np.testing.assert_array_equal(blocks["test"].X, X_test)
    np.testing.assert_array_equal(blocks["test"].y, y_test)
    assert len(np.unique(np.vstack([b.X for b in blocks.values()]), axis=0)) == 1000


@pytest.mark.parametrize("job", m.design())
def test_first_three_attempts_and_explicit_offset(job):
    if job[0] == "sba" and not Path("outputs/temporal-sba/X.npy").is_file():
        pytest.skip("Optional SBA cache required for the calendar replay")
    blocks, spec, seed = m.panel(*job)
    tr = blocks["train"]
    batches = m.train(tr, spec, seed, budget=3)
    native, *custom = batches["original"]
    prior, *shifted = batches["prior"]
    z0 = np.log(tr.y.mean() / (1. - tr.y.mean()))
    assert prior.offset == pytest.approx(z0)
    X = blocks["validation"].X
    for index, model in enumerate(shifted):
        limit = 3 if index < 2 else 1
        np.testing.assert_allclose(model.path(X)[:limit], prior.path(X)[:limit], atol=m.ATOL, rtol=0.)
        np.testing.assert_allclose(model.predict(X), m.h.predict(model.model, X, 3) + z0,
                                   atol=m.ATOL, rtol=0.)
    if native.weights[0].size == 1:
        assert native.first_split() == 2 and prior.first_split() == 1
        np.testing.assert_allclose(native.observed[0], z0, atol=m.ATOL, rtol=0.)
        np.testing.assert_allclose(native.path(X)[1:], prior.path(X)[:-1], atol=m.ATOL, rtol=0.)
        for model in custom:
            np.testing.assert_array_equal(model.lengths, [1, 1, 1])
            np.testing.assert_array_equal(model.path(X), 0.)
            assert model.first_split() == 0
    else:
        assert job[0] not in ("bank", "sba")
        for model in custom[:2]:
            np.testing.assert_allclose(native.path(X), model.path(X), atol=m.ATOL, rtol=0.)


def test_first_split_without_fallback_and_no_leakage():
    X = np.arange(400.)[:, None]
    tr = m.c.Cohort(X, (X[:, 0] > 299.).astype(np.int8))
    spec = m.h.grid("standard")[0]
    batches = m.train(tr, spec, 17, budget=4)
    for models in batches.values():
        assert all(model.first_split() == 1 for model in models)
    errors = m.compare({"train": tr}, batches)
    assert max(a.max() for d in errors.values() for a in d.values()) <= m.ATOL


def test_bank_attempts_retained_and_gain_at_zero():
    fits, paths, grid, metrics, _ = m.measure(("bank", 3, 3))
    assert (len(fits), len(paths), len(grid), len(metrics)) == (10, 240, 40, 40)
    assert all(r["history"] == 3 for r in paths)
    assert paths[119]["history_trees"] == 1 and paths[-1]["history_trees"] == 120
    assert fits[0]["raw_gain_bound"] < 0 < fits[-1]["raw_gain_bound"]


def test_constant_score_and_single_class_period():
    b = m.c.Cohort(np.zeros((5, 1)), np.zeros(5))
    scores = m.scores(b, np.zeros(5))
    assert scores["auc"] is scores["slope"] is None
    assert scores["loss"] == pytest.approx(np.log(2.))
    assert scores["brier"] == .25


def test_aggregate_replay():
    folder = Path("results/042")
    if not (folder / "manifest.json").is_file():
        pytest.skip("Archive not yet generated")
    audit.verify(folder)
