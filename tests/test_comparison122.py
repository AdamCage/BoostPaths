"""Synthetic-only training and stand-alone checks of the retrospective comparison."""
from copy import deepcopy
from functools import partial
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.comparison122 import run


def test_real_path_hooks_on_synthetic_rows(monkeypatch):
    seed = run.bench.SEEDS[0]
    x = np.random.default_rng(42).normal(size=(140, 6))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(np.int8)
    test, yt, x, y = x[-40:], y[-40:], x[:100], y[:100]
    tr, val = run.bench.previous.split(x, y, seed)
    groups = np.arange(6)
    meta = dict(task="synthetic", seed=seed, n_train=len(x), n_test=len(test), categorical=0,
                n_inner=len(tr), n_valid=len(val), groups=6, features=6, rows_hash="1"*64,
                native_hash="2"*64, split_hash=run.digest(tr, val), groups_hash=run.digest(groups),
                data_hash=run.digest(x, y, test, yt))
    inputs = x, y, test, yt, tr, val, groups, None
    monkeypatch.setattr(run.bench, "prepare", lambda *args: (meta, inputs, None))
    cls = partial(run.PairedTableBoost, n_estimators=5)
    monkeypatch.setattr(run, "PairedTableBoost", cls)
    joint = cls(random_state=seed).fit(x, y, validation_indices=val)
    rows = run.measure(meta, "stamp")
    assert [r["model"] for r in rows] == list(run.MODES)
    for r in rows:
        assert r["unchanged"] == run.digest(*(joint.validation_curves_[i] for i in run.KEEP))
        assert all(r["rounds"][i] == joint.rounds_[i] for i in run.KEEP)
        assert r["evaluated"] == [5]*6
    probe = cls(random_state=seed)
    run.observed_fit(probe, x, y, val)
    assert "_path" not in vars(probe)
    np.testing.assert_array_equal(joint.decision_function(test), probe.decision_function(test))


@pytest.fixture
def trial():
    p = dict(tasks=[f"s{i}" for i in range(24)], splits={})
    first, rows = {}, []
    for i, task in enumerate(p["tasks"]):
        p["splits"][task] = {}
        for seed in run.bench.SEEDS:
            meta = dict(task=task, seed=seed, n_train=80, n_test=20, categorical=0,
                        features=6, groups=6, n_inner=64, n_valid=16,
                        **{k: "a"*64 for k in run.bench.IDENTITY})
            p["splits"][task][str(seed)] = meta
            ref = dict(**meta, protocol="original", model="joint", rounds=[2]*6,
                       evaluated=[60]*6, weights=[1/6]*6, logloss=.53+.001*(seed-118011),
                       brier=.2, auc=.71, cpu=.4, predict=.02, pred_hash="1"*64,
                       raw_hash="2"*64, curves_hash="3"*64)
            first[task, seed] = ref
            for name in run.MODES:
                delta = dict(axis=-.01-.0001*i, greedy=.002, compact=0.)[name]
                rows.append(dict(ref, model=name, protocol="stamp", logloss=ref["logloss"]-delta,
                                 rounds=[2, 2, 1, 2, 2, 2], evaluated=[60, 60, 59, 60, 60, 60],
                                 raw_hash="4"*64 if delta else ref["raw_hash"],
                                 unchanged="5"*64, third_hash="6"*64))
    return p, rows, first


def test_paired_statistics(trial):
    p, rows, first = trial
    tables = run.tables(rows, p, "stamp", first)
    assert len(tables["fits"]) == 216 and len(tables["tasks"]) == 72
    effects = tables["effects"].set_index("reference")
    assert effects.tasks.eq(24).all() and effects.signed_wins.to_dict() == {
        "axis": 24, "greedy": -24, "compact": 0}
    assert effects.loc["compact", "changed_tasks"] == 0
    assert effects.loc["greedy", "changed_fits"] == 72
    d = -.01-.0001*np.arange(24)
    axis = effects.loc["axis"]
    assert axis.high == pytest.approx(d.mean()+t.ppf(1-.05/6, 23)*d.std(ddof=1)/np.sqrt(24))
    assert axis.loo_high == pytest.approx(d[:-1].mean())
    assert axis.sign_p_adjusted == pytest.approx(3*2**(-23))
    assert effects.loc["compact", "ties"] == 24
    assert effects.loc["compact", "sign_p_adjusted"] == 1


def test_reject_wrong_trace_or_design(trial):
    p, rows, first = trial
    edits = (dict(unchanged="d"*64), dict(third_hash="bad"), dict(groups_hash="7"*64),
             dict(rounds=[1]*6), dict(evaluated=[61]*6), dict(protocol="bad"))
    for edit in edits:
        with pytest.raises(ValueError):
            run.audit([dict(rows[0], **edit), *rows[1:]], p, "stamp", first)
    for bad in (rows[:-1], [rows[0], *rows]):
        with pytest.raises(ValueError):
            run.audit(bad, p, "stamp", first)
    changed = deepcopy(first)
    changed[rows[0]["task"], rows[0]["seed"]]["evaluated"][4] += 1
    with pytest.raises(ValueError, match="118"):
        run.audit(rows, p, "stamp", changed)


def test_synthetic_archive_and_replay(monkeypatch, tmp_path, trial):
    p, rows, first = trial
    monkeypatch.setattr(run, "ROOT", tmp_path/"test")
    monkeypatch.setattr(run, "setup", lambda training: ({"id": 12}, p, first))
    calls = []

    def fake(config, stamp, workers):
        calls.append(workers)
        return [dict(r, protocol=stamp, cpu=float(len(calls))) for r in rows]

    monkeypatch.setattr(run, "execute", fake)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["test", *args, "--workers", "12"])
        run.main()

    cli("--freeze")
    assert not calls
    cli("--build")
    cli()
    assert calls == [12]
    assert len(pd.read_csv(run.ROOT/"tasks.csv")) == 72
    cli("--replay")
    assert calls == [12, 12]
    rows[0]["raw_hash"] = "0"*64
    with pytest.raises(ValueError, match="Replay mismatch"):
        cli("--replay")
    with pytest.raises(FileExistsError):
        cli("--build")
