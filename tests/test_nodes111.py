"""Synthetic tests for the five one-path methods, heap counts and grouped games."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.nodes111 import run


def toy(task, seed, categorical):
    rng = np.random.default_rng(42 if task == "one" else 115)
    x = rng.normal(size=(350, 6))
    y = (x[:, 0]*x[:, 1]+.2*rng.normal(size=len(x)) > 0).astype(np.int8)
    x, y, test, yt = x[:300], y[:300], x[300:], y[300:]
    groups = np.array([0, 1, 2, 3, 4, 0])
    tr, val = run.bench.previous.split(x, y, seed)
    meta = dict(data_hash=run.digest(x, y, test, yt), split_hash=run.digest(tr, val),
                groups_hash=run.digest(groups), seed=seed, task=task, groups=5, n_train=len(x),
                n_test=len(test), features=6, categorical=0, rows_hash="0"*64, native_hash="1"*64)
    return meta, (x, y, test, yt, tr, val, groups, None), None


def test_settings_and_archived_matches():
    p = run.signature(False)
    archive = run.reference(p)
    assert len(archive) == 26*4
    assert all(r["seed"] == 100011 for r in archive.values())
    settings = p["settings"]
    assert settings["geo_all"]["families"] == "all"
    assert settings["geo_axis"]["families"] == "axis"
    assert settings["geo_terminal"]["terminal"]
    for spec in settings.values():
        assert spec["depth"] == 3 and spec["n_estimators"] == 160
    for name in run.METHODS[3:]:
        spec = settings[name]
        assert spec["hybrid"] == (name == "compact_hybrid")
        assert (spec["learning_rate"], spec["l2"], spec["max_bins"]) == (.10, 3., 64)


def fake_tree(kind):
    arity = np.minimum(kind, 2)
    return SimpleNamespace(kind=np.array(kind), arity=arity, columns=np.tile(np.arange(4), (7, 1)))


def test_terminal_and_same_field_indicators():
    model = SimpleNamespace(estimators_=[fake_tree([1, 2, 5, 0, 0, 0, 0]), fake_tree([0]*7)])
    stats = run.node_stats(model, "geo_terminal", np.array([0, 0, 1, 2]))
    assert stats["nodes"] == 3 and stats["multivariate"] == 2 and stats["multivariate_trees"] == 1
    assert sum(r["multi_field"] for r in stats["levels"]) == 0
    assert sum(r["terminal"] for r in stats["levels"]) == 2
    assert sum(r["arity2"] for r in stats["levels"]) == 2
    with pytest.raises(ValueError):
        run.node_stats(model, "geo_axis", np.arange(4))


@pytest.mark.parametrize("kind", [[0, 1], [1, 2, 1, 1], [1, 6], [1]*8, [-1]])
def test_invalid_heaps(kind):
    model = SimpleNamespace(estimators_=[fake_tree(kind)])
    with pytest.raises(ValueError):
        run.node_stats(model, "geo_terminal", np.arange(4))


@pytest.fixture(scope="module")
def synthetic():
    priors, rows = {}, {}
    p = dict(tasks=["one", "two"], categorical_tasks=[])
    original = run.estimator
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "estimator", lambda name, seed, length=8: original(name, seed, length))
        for task in p["tasks"]:
            meta, inputs, _ = toy(task, run.SEED, False)
            for name in run.PRIOR:
                priors[task, name] = dict(**meta, model=name, logloss=.55, auc=.68, brier=.21,
                                          cpu=.2, predict=.001)
            for name in run.METHODS:
                row = run.measure(name, inputs, meta, "stamp")
                run.validate(row, (task, name), meta, "stamp")
                rows[task, name] = row
    return p, priors, rows


def test_validation_explanations_and_summary(synthetic):
    p, ref, records = synthetic
    rows = list(records.values())
    run.audit(rows, p, ref, "stamp")
    for r in rows:
        assert r["rounds"] <= r["evaluated"] == 8
        assert r["explain"]["checked"] == 32
        assert max(r["explain"][k] for k in ("error", "merged_error", "fields_error")) <= 1e-8
    result = run.summarize(rows, ref)
    assert len(result["tasks"]) == 2*9 and len(result["means"]) == 9
    assert result["effects"].family.value_counts().to_dict() == {"single": 4, "archive": 4}
    assert len(result["nodes"]) == 2*3*3*5
    assert len(result["usage"]) == 3*3*5
    assert len(result["explanations"]) == 2*5
    assert result["tasks"].groupby("task")["rank"].sum().eq(15).all()
    with pytest.raises(ValueError, match="Incomplete"):
        run.audit(rows[:-1], p, ref, "stamp")
    damaged = deepcopy(rows)
    damaged[0]["explain"].pop("merged_error")
    with pytest.raises(ValueError, match="full-game"):
        run.audit(damaged, p, ref, "stamp")
    damaged = deepcopy(rows)
    damaged[0]["split_hash"] = "b"*64
    with pytest.raises(ValueError, match="mismatch"):
        run.audit(damaged, p, ref, "stamp")
    damaged = deepcopy(rows)
    damaged[0]["structure"]["nodes"] += 1
    with pytest.raises(ValueError, match="node"):
        run.audit(damaged, p, ref, "stamp")


def test_cached_build_replay_and_reference(synthetic, tmp_path, monkeypatch):
    p, ref, rows = synthetic
    monkeypatch.setattr(run, "OUT", tmp_path/"111")
    monkeypatch.setattr(run, "signature", lambda training: p)
    monkeypatch.setattr(run, "reference", lambda _: ref)
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run.bench, "prepare", toy)
    monkeypatch.setattr(run, "warm", lambda: None)
    calls = []

    def fake(name, inputs, meta, stamp):
        key = meta["task"], name
        calls.append(key)
        return dict(rows[key], protocol=stamp, cpu=float(len(calls)))

    monkeypatch.setattr(run, "measure", fake)
    run.freeze()
    _, stamp = run.locked(True)
    k = run.keys(p)[0]
    run.cache(k).write_bytes(run.encode(dict(rows[k], protocol=stamp)))
    monkeypatch.setattr(sys, "argv", ["prog", "--build"])
    run.main()
    assert len(calls) == 9 and k not in calls
    monkeypatch.setattr(sys, "argv", ["prog", "--replay"])
    run.main()
    assert len(calls) == 19
    monkeypatch.setattr(run, "measure", lambda *args: dict(fake(*args), raw_hash="4"*64))
    with pytest.raises(ValueError, match="Replay mismatch"):
        run.main()
    (run.OUT/"means.csv").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed results"):
        run.main()
