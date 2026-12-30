"""Fit on artificial inputs only. Read the parent archives for coverage checks."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import sys

import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.control108 import run
from research.sparse072.controls import _Control


def toy():
    rng = np.random.default_rng(108)
    x = rng.random((3000, 4))
    x[:, 2:] = np.floor(2*x[:, 2:])
    y = (np.sin(x[:, 0]*25)*np.sin(x[:, 1]*25) > 0).astype(np.int8)
    tr, val = np.arange(2200), np.arange(2200, 2700)
    return x[:2700], y[:2700], x[2700:], y[2700:], tr, val


@pytest.mark.parametrize("name", run.parent.LIBS)
def test_archived_lengths_and_separate_refits(name):
    inputs = toy()
    x, y, test, yt, tr, val = inputs
    settings = run.bench.configs(name, len(tr), 991)
    rounds = [1, 2, 3, 4, 5, 6]
    weights = [0., .1, .2, .1, .2, .4]
    key = "sim", 991, name
    row = run.measure(key, inputs, rounds, weights, "stamp")
    assert row["active"] and row["pairs"] == 1
    assert row["selected"]["pair"] == [0, 1]

    def control(ids):
        paths = [run.bench.baselines._train(name, p, x[ids], y[ids], n)[0]
                 for p, n in zip(settings, rounds, strict=True)]
        return _Control(name, tuple(paths), np.array(weights)).decision_function

    inner, full = control(tr), control(np.arange(len(y)))
    assert row["inner_hash"] == run.digest(inner(x[tr]), inner(x[val]))
    selected = run.choose([(0, 1)], x[tr], y[tr], inner(x[tr]), x[val], y[val], inner(x[val]))
    assert row["selected"] == json.loads(run.encode(selected))
    base = full(test)
    neighbors = run.Neighborhood(x[:, :2], y, full(x))
    raw = base+selected["multiplier"]*neighbors.evaluate(test[:, :2], [selected["k"]])[:, 0]
    assert row["raw_hash"] == run.digest(raw)
    assert row["logloss"] == run.bench.previous.metrics(raw, yt)["logloss"]
    ref = dict(raw_hash=run.digest(base), **run.bench.previous.metrics(base, yt),
               split_hash=run.digest(tr, val), data_hash=run.digest(x, y, test, yt), features=4)
    local = dict(pairs=1, n_inner=len(tr))
    run.validate(row, key, local, ref, "stamp")
    with pytest.raises(ValueError, match="original fit"):
        run.validate(row, key, local, dict(ref, raw_hash="0"*64), "stamp")


def test_test_labels_ignored_by_choice_and_prediction():
    x, y, test, yt, tr, val = toy()
    args = ([2]*6, [1/6]*6, "stamp")
    key = "sim", 991, "lightgbm"
    first = run.measure(key, (x, y, test, yt, tr, val), *args)
    second = run.measure(key, (x, y, test, 1-yt, tr, val), *args)
    for k in ("inner_hash", "selected", "active", "raw_hash", "pred_hash"):
        assert first[k] == second[k]
    assert first["logloss"] != second["logloss"]


@pytest.fixture(scope="module")
def archives():
    return run.archive(False)


def inactive(key, local, ref, stamp):
    selected = dict(pair=[0, 1], k=4, multiplier=0., bound=0., before=1., after=1.,
                    threshold=float(np.log(2*local["pairs"]*len(run.SIZES))))
    scores = {k: ref[k] for k in (*run.METRICS, "raw_hash", "pred_hash")}
    return dict(task=key[0], seed=key[1], model=key[2], n_inner=local["n_inner"],
                pairs=local["pairs"], selected=selected, active=False, cpu=1., protocol=stamp,
                data_hash=ref["data_hash"], split_hash=ref["split_hash"], inner_hash="a"*64,
                original=scores, **scores)


def test_coverage_inactive_and_validation(archives):
    records, ref = archives
    rows = [inactive(k, records[k[:2]], ref[k], "stamp") for k in run.jobs(records)]
    assert len(rows) == 48
    result = run.tables(rows, records, ref, "stamp")
    fits, tasks, means = (result[k] for k in run.TABLES)
    assert len(fits) == 84*4 and len(tasks) == 32*4 and len(means) == 5*4
    assert set(fits[fits.pairs > 0].task) == set(run.ELIGIBLE)
    assert (tasks[tasks.model != "local"].change == 0).all()
    assert (means[means.panel == "geo"].tasks == 6).all()
    assert (means[means.panel == "eligible"].splits == 16).all()
    assert (means[means.panel == "all"].tasks == 32).all()
    all_local = means[(means.panel == "all") & (means.model == "local")].iloc[0]
    assert all_local.logloss == pytest.approx(tasks[tasks.model == "local"].logloss.mean())
    with pytest.raises(ValueError, match="Missing"):
        run.audit(rows[:-1], records, ref, "stamp")
    with pytest.raises(ValueError, match="Duplicate"):
        run.audit(rows+rows[:1], records, ref, "stamp")
    bad = deepcopy(rows)
    bad[0]["selected"]["threshold"] = 0.
    with pytest.raises(ValueError, match="selection"):
        run.audit(bad, records, ref, "stamp")
    bad = deepcopy(rows)
    bad[0]["logloss"] += .001
    with pytest.raises(ValueError, match="corrected"):
        run.audit(bad, records, ref, "stamp")


def test_mocked_build_resume_replay_and_checksum(archives, monkeypatch, tmp_path):
    records, ref = archives
    monkeypatch.setattr(run, "OUT", tmp_path/"108")
    monkeypatch.setattr(run, "archive", lambda training: archives)
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run, "prepare", lambda *args: ())
    calls = []

    def fake(key, inputs, rounds, weights, stamp):
        assert ref[key]["rounds"] == rounds and ref[key]["weights"] == weights
        calls.append(key)
        return inactive(key, records[key[:2]], ref[key], stamp)

    monkeypatch.setattr(run, "measure", fake)
    monkeypatch.setattr(sys, "argv", ["prog", "--freeze"])
    run.main()
    stamp = run.locked(True)[2]
    k = run.jobs(records)[0]
    run.cache(k).write_bytes(run.encode(inactive(k, records[k[:2]], ref[k], stamp)))
    monkeypatch.setattr(sys, "argv", ["prog", "--build"])
    run.main()
    assert len(calls) == 47 and k not in calls
    monkeypatch.setattr(sys, "argv", ["prog"])
    run.main()
    assert len(calls) == 47
    monkeypatch.setattr(sys, "argv", ["prog", "--replay"])
    run.main()
    assert len(calls) == 95
    monkeypatch.setattr(run, "measure", lambda *args: dict(fake(*args), inner_hash="f"*64))
    with pytest.raises(ValueError, match="Replay mismatch"):
        run.main()
    (run.OUT/"means.csv").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed results"):
        run.main()
