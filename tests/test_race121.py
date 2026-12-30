"""Synthetic timing and integrity checks. No fitting on the development panel."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.race121 import run


class Analytic:
    """Linear test double with exact contributions and configurable path diagnostics."""

    def __init__(self, name, scale, events):
        self.scale = scale
        self.events = events
        self.name = name
        if name == "racing":
            self.rounds_ = np.array([4, 0, 0, 0, 0, 5])
            self.weights_ = np.array([.25, 0., 0., 0., 0., .75])
            self.evaluated_ = np.array([768, 48, 816, 48, 48, 120])
            self.retained_ = np.array([5, 0])
            self.local_ = True
            self.base_ = Analytic("base", .5, events)
        if name == "paired":
            self.rounds_ = np.arange(1, 7)
            self.weights_ = np.array([.2]*5+[0.])
            self.validation_curves_ = [.5+np.arange(100)/100 for _ in range(6)]

    def fit(self, x, y, *, validation_indices):
        self.events.append((self.name, x.shape, len(y), list(validation_indices)))
        return self

    def decision_function(self, x):
        return self.scale*x.sum(axis=1)

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1-p, p))

    def explain(self, x, *, reference, groups=None):
        if groups is not None:
            np.testing.assert_array_equal(groups, np.arange(x.shape[1]))
        return self.scale*reference.sum(), self.scale*(x-reference)


@pytest.fixture
def trial(monkeypatch, tmp_path):
    events = []
    rng = np.random.default_rng(21)
    m, n = 64, 18
    data = rng.normal(size=(m+n, 7))
    labels = (np.arange(m+n) % 2).astype(np.int8)
    x, y, test, yt = data[:m], labels[:m], data[m:], labels[m:]
    tr, val = np.arange(48), np.arange(48, m)
    meta = dict(data_hash=run.digest(x, y, test, yt), split_hash=run.digest(tr, val),
                n_inner=len(tr), n_train=len(x), n_test=len(test), features=x.shape[1])
    tasks = [f"task{i}" for i in range(6)]
    settings = dict(order=tasks, data={k: meta for k in tasks}, seed=run.SEED)
    monkeypatch.setattr(run, "ROOT", tmp_path/"trial")
    monkeypatch.setattr(run, "inputs", lambda *args: (x, y, test, yt, tr, val))
    monkeypatch.setattr(run, "estimator", lambda name, warm=False:
                        Analytic(name, .1 if name == "racing" else .25, events))
    monkeypatch.setattr(run, "timed", lambda f, *a, **kw: (f(*a, **kw), .01, .02))
    monkeypatch.setattr(run.large, "peak_mib", lambda: 25.)
    monkeypatch.setattr(run.gc, "collect", lambda: 0)
    monkeypatch.setattr(run, "environment", lambda: {"python": "test"})
    monkeypatch.setattr(run, "signature", lambda training: settings)
    paired = {k: run.measure(k, "paired", meta, "stamp", 6) for k in tasks}
    old = {(task, name): paired[task] for task in tasks for name in (*run.bench.METHODS, "local")}
    monkeypatch.setattr(run, "history", lambda: (settings["data"], paired, old))
    events.clear()
    return SimpleNamespace(meta=meta, tasks=tasks, settings=settings, reference=paired,
                           events=events, val=val, test=test, yt=yt)


def test_one_complete_fit_two_predictions_and_same_warmup(trial):
    t = trial.tasks[0]
    r = run.measure(t, "racing", trial.meta, "stamp", 6)
    p = run.measure(t, "paired", trial.meta, "stamp", 6)
    for row in (r, p):
        run.validate(row, trial.meta, "stamp", trial.reference[t])
    assert len(trial.events) == 6 and trial.events[:2] == trial.events[3:5]
    assert [s for _, s, _, _ in trial.events[:2]] == [(256, 16)]*2
    assert trial.events[2] == ("racing", (64, 7), 64, list(trial.val))
    assert trial.events[5] == ("paired", (64, 7), 64, list(trial.val))
    assert r["retained"] == [5, 0] and r["evaluated"][2] == 816
    assert "cpu" not in r["base"]
    for row, scale in ((r, .1), (r["base"], .5), (p, .25)):
        raw = scale*trial.test.sum(axis=1)
        assert row["raw_hash"] == run.digest(raw)
        assert row["logloss"] == pytest.approx((np.logaddexp(0., raw)-trial.yt*raw).mean())
        assert row["error"] < 1e-10
    assert p["weights"][-1] == 0 and p["rounds"][-1] > 0


def test_invalid_racing_rows_and_replay(trial):
    task = trial.tasks[0]
    r = run.measure(task, "racing", trial.meta, "stamp", 6)
    for edit in (dict(active=False), dict(weights=[1., 0., 0., 0., 0., 0.]),
                 dict(retained=[0, 0, 5]), dict(evaluated=[1]*6), dict(rounds=[0]*6),
                 dict(cpu=0.), dict(predict=np.nan), dict(peak_mib=2.), dict(error=.001),
                 dict(data_hash="0"*64), dict(protocol="other"), dict(split_hash="9"*64),
                 dict(base=dict(r["base"], proba_error=1e-4))):
        with pytest.raises(ValueError):
            run.validate(dict(r, **edit), trial.meta, "stamp", trial.reference[task])
    off = dict(r, active=False, **r["base"])
    run.validate(off, trial.meta, "stamp", trial.reference[task])
    rerun = dict(r, cpu=.6, predict=.5, peak_mib=26., base=dict(r["base"], predict=.4))
    run.verify_replay([rerun], [r])
    for edit in (dict(base=dict(r["base"], phi_hash="d"*64)), dict(raw_hash="0"*64),
                 dict(rounds=[4, 0, 0, 0, 0, 4])):
        with pytest.raises(ValueError, match="Replay mismatch"):
            run.verify_replay([dict(rerun, **edit)], [r])


def test_require_117_match_and_pair_coverage(trial):
    rows = [run.measure(task, name, trial.meta, "stamp", 6)
            for task in trial.tasks for name in run.METHODS]
    run.audit(rows, trial.settings, "stamp", trial.reference)
    for bad in (rows[:-1], [rows[0], *rows], [dict(rows[0], workers=4), *rows[1:]]):
        with pytest.raises(ValueError):
            run.audit(bad, trial.settings, "stamp", trial.reference)
    for field in run.REPRODUCE:
        old = deepcopy(trial.reference)
        old[trial.tasks[0]][field] = None
        with pytest.raises(ValueError, match="117"):
            run.audit(rows, trial.settings, "stamp", old)


def test_legacy_references_include_correct_base(monkeypatch):
    data, previous, controls = run.history()
    assert set(previous) == set(data) and len(controls) == 36
    assert all(controls[t, "local"]["base_hash"] == controls[t, "tail"]["raw_hash"] for t in data)
    read = run.read

    def altered(path):
        rows = read(path)
        if path == run.local.ARCHIVE:
            next(r for r in rows if r["series"] == 102)["base_hash"] = "0"*64
        return rows

    monkeypatch.setattr(run, "read", altered)
    with pytest.raises(ValueError, match="106"):
        run.history()


def test_worker_command_and_canonical_result(monkeypatch):
    calls = []

    def invoke(args, **kw):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout='message\n{"task": "toy"}\n')

    monkeypatch.setattr(run.subprocess, "run", invoke)
    assert run.isolated("toy", "racing", "stamp", 6) == {"task": "toy"}
    assert calls == [[sys.executable, "-m", "research.race121.run", "--single",
                      "toy", "racing", "stamp", "--workers", "6"]]


def test_synthetic_end_to_end_and_speed_ratios(trial, monkeypatch):
    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["test", *args, "--workers", "6"])
        run.main()

    def synthetic(t, m, stamp, workers):
        row = run.measure(t, m, trial.meta, stamp, workers)
        row["cpu"] = float(trial.tasks.index(t)+1 if m == "racing" else 4)
        return row

    monkeypatch.setattr(run, "isolated", synthetic)
    cli("--freeze")
    assert not trial.events
    with pytest.raises(FileExistsError):
        cli("--freeze")
    cli("--build")
    assert len([e for e in trial.events if e[2] == 64]) == 12
    assert len(run.read(run.ROOT / "runs.jsonl")) == 12
    assert run.checksums() == json.loads((run.ROOT / "checksums.json").read_bytes())
    summary = pd.read_csv(run.ROOT / "summary.csv").iloc[0]
    assert summary.cpu_speedup == pytest.approx(24/21)
    assert summary.median_speedup == pytest.approx(np.median(4./np.arange(1, 7)))
    assert summary.geometric_speedup == pytest.approx(np.prod(4./np.arange(1, 7))**(1/6))
    assert summary.faster == 3 and summary.active == 6
    means = pd.read_csv(run.ROOT / "means.csv").set_index("model")
    assert len(means) == 9
    assert means.loc[["base", "local", "catboost"], "cpu"].isna().all()
    assert len(pd.read_csv(run.ROOT / "paths.csv")) == 72
    with pytest.raises(FileExistsError):
        cli("--build")
    trial.events.clear()
    cli()
    assert not trial.events
    cli("--replay")
    assert len([e for e in trial.events if e[2] == 64]) == 12
    (run.ROOT / "summary.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="hashes"):
        cli()
