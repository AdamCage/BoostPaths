"""Verify the frozen short-curve check and the effect tables without any mobility fits."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research.budget158 import run


@pytest.mark.parametrize("name", run.METHODS)
def test_short_control_against_original_fit(name):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((210, 8))
    y = (rng.normal(size=len(x))+x[:, 1]*x[:, 3] > 0).astype(np.int8)
    tr, val = np.arange(48, len(y)), np.arange(48)
    if name in run.LIBS:
        _, short = run.million.train(name, x, y, tr, val, run.SHORT)
    else:
        base = run.BranchTableBoost(random_state=run.SEED, n_estimators=run.SHORT, local=name == "local")
        base.fit(x, y, validation_indices=val)
        short = dict(rounds=base.rounds_.tolist(), weights=base.weights_.tolist(),
                     curves_hash=run.digest(*base.validation_curves_))
    model, curves, n, w = run.train(name, x, y, tr, val, run.LIMIT)
    d = run.diagnostics(curves, n, w, len(val))
    assert d["first_hash"] == short["curves_hash"]
    assert d["first_rounds"] == short["rounds"]
    assert d["first_weights"] == short["weights"]
    assert len(d["rounds"]) == len(d["evaluated"]) == 6
    assert all(1 <= i <= t <= run.LIMIT for i, t in zip(d["rounds"], d["evaluated"]))
    f = model.decision_function(x[:8])
    np.testing.assert_allclose(model.predict_proba(x[:8])[:, 1], expit(f), rtol=0., atol=1e-12)
    if name in run.ARMS:
        b, phi = model.explain(x[:8], reference=x[8], groups=np.arange(x.shape[1]))
        np.testing.assert_allclose(b+phi.sum(1), f, rtol=0., atol=1e-8)
        if name == "shared":
            assert run.branch.structure(model)["weighted"] == 0.


@pytest.fixture
def artificial(monkeypatch):
    refs, rows = {}, []
    for i, name in enumerate(run.METHODS):
        refs[name] = dict(model=name, curves_hash="a"*64, rounds=[45]*6, weights=[1/6]*6,
                          logloss=.5+i/100)
        r = dict(task=run.TASK, model=name, seed=run.SEED, design="d"*64, first_hash="a"*64,
                 first_rounds=[45]*6, first_weights=[1/6]*6, curves_hash="b"*64,
                 pred_hash="f"*64, raw_hash="c"*64, rounds=[100]*6, weights=[1/6]*6,
                 evaluated=[150]*6, best_rounds=[100]*6, min_loss=[.3]*6, rss=100.,
                 logloss=.4-i/100, auc=.8, brier=.15, cpu=90., predict=1.)
        if name in run.ARMS:
            r.update(error=1e-14, phi_hash="e"*64, weighted=0.,
                     structure=[dict(levels=200, continued=0, different=0) for _ in range(6)])
        rows.append(r)
    monkeypatch.setattr(run, "references", lambda: (refs, "d"*64))
    return rows


def test_signed_effects_and_ranks(artificial):
    tables = run.tables(artificial)
    assert len(tables["geometry"]) == 2 and len(tables["paths"]) == 30
    assert set(tables["means"].evaluated) == {900}
    assert set(tables["means"].steps) == {600}
    assert list(tables["means"].prior_rank) == [1, 2, 3, 4, 5]
    assert list(tables["means"]["rank"]) == [5, 4, 3, 2, 1]
    row = tables["effects"].set_index(["model", "reference"]).loc["shared", "catboost"]
    assert row.prior_delta == pytest.approx(.04)
    assert row.delta == pytest.approx(-.04)
    assert row["shift"] == pytest.approx(-.08)


@pytest.mark.parametrize("key", ["design", "first_hash", "first_rounds", "first_weights", "evaluated",
                                 "error", "structure"])
def test_reject_changed_design_or_fit(artificial, key):
    rows = deepcopy(artificial)
    r = next(x for x in rows if x["model"] == "shared")
    if key in ("design", "first_hash"):
        r[key] = "0"*64
    elif key == "error":
        r[key] = 1e-6
    elif key == "structure":
        r[key][2]["different"] = 1
    else:
        r[key][0] = 0
    with pytest.raises(ValueError):
        run.tables(rows)
