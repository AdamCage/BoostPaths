"""Synthetic archive checks for 146. No fitting and no access to the real 143 panel."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research import confirm143
from research.native146 import run


class Component:
    def __init__(self, value):
        self.value = value

    def decision_function(self, x):
        return x["a"].to_numpy()*self.value


@pytest.fixture
def trial(monkeypatch, tmp_path):
    rng = np.random.default_rng(16)
    n, m = 128, 88
    z = rng.normal(size=(n, 4))
    y = (np.arange(n) % 2).astype(np.int8)
    category = np.arange(n) % 3
    raw = pd.DataFrame(z, columns=list("abcd"))
    raw["category"] = category.astype(str)
    x = np.column_stack((z, np.eye(3)[category]))
    d = SimpleNamespace(x=x[:m], test=x[m:], y=y[:m], yt=y[m:],
                        native_train=raw.iloc[:m].reset_index(drop=True),
                        native_test=raw.iloc[m:].reset_index(drop=True),
                        cat_features=[4], groups=np.array([0, 1, 2, 3, 4, 4, 4]),
                        tr_rows=np.arange(m), test_rows=np.arange(m, n))
    tasks = ["a", "b"]
    panel = SimpleNamespace(load_design=lambda t, s: d, part=lambda t: t)
    monkeypatch.setattr(confirm143, "panel", panel, raising=False)
    designs = {t: run.bench.prepare(t, run.SEED, True) for t in tasks}
    cfg = dict(tasks=tasks+["numeric"], categorical_tasks=tasks,
               splits={t: {str(run.SEED): designs[t][0]} for t in tasks})
    monkeypatch.setattr(run.bench, "locked", lambda training: (cfg, "stamp"))
    monkeypatch.setattr(run, "ROOT", tmp_path/"146")
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run, "warm", lambda: None)
    monkeypatch.setattr(run.bench, "read", lambda: pytest.fail("Unexpected metric access"))
    requests = []

    def simulate(name, frame, target, tr, val, seed, *, cat_features):
        assert name == "catboost_native" and frame.equals(d.native_train)
        assert cat_features == [4] and np.array_equal(target, d.y)
        assert run.digest(tr, val) == designs["a"][0]["splits"][str(seed)]
        requests.append(seed)
        weight = (seed-run.SEED)//1000
        return Component(weight), dict(weights=[1/6]*6, rounds=[3]*6, evaluated=[10]*6, curves_hash="a"*64)

    monkeypatch.setattr(run.bench.origin, "fit", simulate)
    return SimpleNamespace(tasks=tasks, designs=designs, calls=requests)


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["test", "--workers", "2", *args])
    run.main()


def controls(rows):
    result = []
    for r in rows:
        result.append(dict(r, model=run.METHODS[0], logloss=r["logloss"]-.01))
        result.append(dict(r, model="catboost", logloss=r["logloss"]+.02))
        result.append(dict(r, model="catboost", seed=run.SEED+3))
    return result


def test_native_seeds_and_predictions(trial):
    meta, _, data = trial.designs["a"]
    r = run.measure(data, meta, "stamp")
    run.validate(r, meta, "stamp")
    assert trial.calls == [143011, 144011, 145011]
    expected = np.mean([data[2]["a"].to_numpy()*i for i in range(3)], axis=0)
    np.testing.assert_equal(r["raw_hash"], run.digest(expected))
    assert r["split_hash"] == meta["splits"]["143011"]
    assert run.signature()["tasks"] == trial.tasks
    for key in ("design_hash", "data_hash", "native_hash", "groups_hash", "split_hash", "rows_hash"):
        with pytest.raises(ValueError, match="Unpaired"):
            run.design_check(dict(r, **{key: "0"*64}), meta)
    r["components"][2]["seed"] = 145014
    with pytest.raises(ValueError, match="internal split"):
        run.design_check(r, meta)


def test_paired_statistics(trial):
    p = run.signature()
    rows = [run.measure(data, meta, "stamp") for meta, _, data in trial.designs.values()]
    panel = controls(rows)
    result = run.tables(rows, panel, p)
    assert len(result["tasks"]) == 6 and len(result["means"]) == 3
    effects = result["effects"]
    np.testing.assert_allclose(effects.delta, [-.01, .02])
    assert list(effects.wins) == [2, 0]
    with pytest.raises(ValueError, match="Missing"):
        run.tables(rows, panel[1:], p)
    with pytest.raises(ValueError, match="Duplicate"):
        run.tables(rows, panel+[panel[0]], p)
    bad = deepcopy(panel)
    bad[0]["components"][2]["split_hash"] = "0"*64
    with pytest.raises(ValueError, match="internal"):
        run.tables(rows, bad, p)


def test_registration_build_replay_then_separate_report(trial, monkeypatch):
    command(monkeypatch, "--freeze")
    assert not trial.calls
    p, stamp = run.locked()
    meta, _, data = trial.designs["a"]
    r = run.measure(data, meta, stamp)
    run.bench.atomic(run.cache("a"), run.encode(dict(row=r, sha256=run.bench.checksum(r))))
    command(monkeypatch, "--build")
    assert len(trial.calls) == 6 and not run.cache("a").exists()
    command(monkeypatch, "--replay")
    command(monkeypatch)
    assert len(trial.calls) == 12
    monkeypatch.setattr(run.bench, "read", lambda: controls(run.read(p, stamp)))
    monkeypatch.setattr(run.bench, "checksums", lambda: {"protocol.json": "stamp"})
    command(monkeypatch, "--report")
    command(monkeypatch, "--check")
    with pytest.raises(FileExistsError):
        command(monkeypatch, "--build")
    with pytest.raises(FileExistsError):
        command(monkeypatch, "--report")
    (run.ROOT/"tasks.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed report"):
        command(monkeypatch, "--check")
