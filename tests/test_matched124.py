"""Algebra and archival controls only. Never train a library or open source rows."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.matched124 import run


def test_logit_average_and_four_distinct_inner_fits(monkeypatch):
    seed = run.SEEDS[1]
    x = np.random.default_rng(42).normal(size=(125, 5))
    y = (np.arange(125) % 2).astype(np.int8)
    test, yt, x, y = x[90:], y[90:], x[:90], y[:90]
    groups = np.arange(5)
    splits = {j: run.bench.previous.split(x, y, j) for j in run.seeds(seed)}
    called = []

    def stub(name, a, b, tr, val, j):
        assert name == "lightgbm" and a is x and b is y
        assert run.digest(tr, val) == run.digest(*splits[j])
        called.append(j)
        i = len(called)
        model = SimpleNamespace(decision_function=lambda z: i*z[:, 0])
        return model, dict(weights=[1/6]*6, rounds=[1]*6, evaluated=[10]*6, curves_hash="1"*64)

    monkeypatch.setattr(run.bench, "fit", stub)
    d = x, y, test, yt, groups, splits
    r = run.measure("toy", seed, "lightgbm", d)
    assert called == [seed+1000*i for i in range(4)]
    raw = np.mean([i*test[:, 0] for i in range(1, 5)], axis=0)
    assert r["raw_hash"] == run.digest(raw) == r["explain"]["raw_hash"]
    assert r["pred_hash"] == run.digest(expit(raw))
    assert r["explain"]["seed"] == seed
    assert not np.allclose(expit(raw), np.mean([expit(i*test[:, 0]) for i in range(1, 5)], axis=0))
    with pytest.raises(ValueError):
        run.Average([None]*3)


@pytest.fixture(scope="module")
def recorded():
    # Use archived explanations to exercise the exact 24/21 panels. The extra
    # components here are metadata fixtures, never presented as new predictions.
    _, _, registry, hashes, first, joint, previous = run.setup(False)
    own = run.archived(registry, joint, previous)
    rows = []
    for (task, s, m), ref in first.items():
        scores = dict(logloss=.5, auc=.6, brier=.2)
        parts = [dict({k:ref[k] for k in run.CHECK}, **scores, seed=j) for j in run.seeds(s)]
        for part in parts:
            part["split_hash"] = hashes[task][str(part["seed"])]
        rows.append(dict(task=task, seed=s, model=m, components=parts, cpu=1., **scores,
                         **{k:ref[k] for k in ("data_hash", "groups_hash", "explain", "raw_hash", "pred_hash")}))
    return rows, registry, hashes, first, own


def test_tasks_and_intervals(recorded):
    result = run.tables(*recorded)
    tasks, effects = result["tasks"], result["effects"]
    assert len(tasks) == 96 and tasks.eligible.sum() == 84
    assert len(effects) == 9 and set(effects.competitor) == set(run.LIBS)
    assert effects.family_pass.eq(effects.pass_3pp.all()).all()
    for e in effects.itertuples():
        scores = tasks[tasks.eligible].pivot(index="task", columns="model", values=e.metric)
        harm = (scores.averaged-scores[e.competitor])*(1 if e.metric == "fraction90" else -1)
        expected = harm.mean()+t.ppf(1-.05/9, 20)*harm.std(ddof=1)/np.sqrt(21)
        assert e.upper == pytest.approx(expected)
        assert e.pass_3pp == (expected < .03)
    loss = tasks[tasks.model == "averaged"].logloss-.5
    pred = result["predictive"]
    assert len(pred) == 3 and pred.tasks.eq(24).all()
    assert pred.iloc[0].high == pytest.approx(loss.mean()+t.ppf(1-.05/6, 23)*loss.std()/np.sqrt(24))


def test_require_all_components_and_first_fit_match(recorded):
    rows, registry, hashes, first, own = recorded
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            run.tables(bad, registry, hashes, first, own)
    for key in run.CHECK:
        bad = deepcopy(rows[0])
        bad["components"][0][key] = None
        with pytest.raises(ValueError, match="119"):
            run.tables([bad, *rows[1:]], registry, hashes, first, own)
    bad = deepcopy(rows[0])
    bad["components"][3]["split_hash"] = "0"*64
    with pytest.raises(ValueError, match="six-path"):
        run.tables([bad, *rows[1:]], registry, hashes, first, own)
