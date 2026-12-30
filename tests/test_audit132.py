"""Use synthetic inputs, analytic explanations and a temporary reference archive."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research import holdout131
from research.audit132 import run
from research.holdout131 import bench


TASKS = ("wide", "grouped", "few", "short")


def toy(task, seed):
    rng = np.random.default_rng(seed)
    m = 88
    n = m + (19 if task == "short" else 38)
    x = rng.normal(size=(n, 3 if task == "few" else 4))
    y = (np.arange(n) % 2).astype(np.int8)
    native = pd.DataFrame(x.copy(), columns=list("ABCD")[:x.shape[1]])
    groups, cats = np.arange(x.shape[1]), []
    if task == "grouped":
        cats = [1]
        ids = np.arange(n) % 3
        native.insert(1, "type", np.array(["a", "b", "c"])[ids])
        x = np.column_stack((x, np.eye(3)[ids]))
        groups = np.array([0, 2, 3, 4, 1, 1, 1])
    return SimpleNamespace(x=x[:m], y=y[:m], test=x[m:], yt=y[m:],
                           native_train=native.iloc[:m].copy(),
                           native_test=native.iloc[m:].reset_index(drop=True),
                           groups=groups, cat_features=cats, tr_rows=np.arange(m), test_rows=np.arange(m, n))


class Analytic:
    def __init__(self, name, seed, width):
        self.weights = np.arange(1, width+1)/width
        if seed == 131014 and name == "adaptive":
            self.weights = self.weights[::-1]
        if name == "xgboost":
            self.weights *= 0.

    def decision_function(self, x):
        if isinstance(x, pd.DataFrame):
            return x.iloc[:, 0].to_numpy()
        return (x*self.weights).sum(axis=1)

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1-p, p))

    def explain(self, x, *, reference, groups=None):
        effects = (x-reference)*self.weights
        if groups is not None:
            grouped = np.zeros((len(x), groups.max()+1))
            np.add.at(grouped.T, groups, effects.T)
            effects = grouped
        return float(np.sum(reference*self.weights)), effects


def cli(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", ["test", *args, "--workers", "2"])
    module.main()


@pytest.fixture
def panel(monkeypatch, tmp_path):
    calls = []

    def fit(name, x, y, tr, val, seed, *, cat_features=None):
        assert name in (*run.MODELS, bench.NATIVE)
        assert seed in (*bench.SEEDS, run.SEEDS[1])
        assert len(y) == len(x) == 88  # No test rows sent to fit.
        assert np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))
        calls.append((name, seed, run.digest(tr, val)))
        extra = {"conditional_hash": "7"*64} if name == "adaptive" else {}
        return (Analytic(name, seed, x.shape[1]),
                dict(**extra, rounds=[1]*6, weights=[1/6]*6, evaluated=[50]*6,
                     curves_hash=run.digest(tr, val, np.array([seed]))))

    toy_panel = SimpleNamespace(tasks=lambda: list(TASKS), categorical_tasks=lambda: ["grouped"],
                                load_design=toy, metadata=lambda task: dict(rows=107 if task=="short" else 126))
    monkeypatch.setattr(holdout131, "panel", toy_panel, raising=False)
    monkeypatch.setattr(bench.previous, "_source_hash", lambda f: "1"*64)
    monkeypatch.setattr(bench, "environment", lambda: {})
    monkeypatch.setattr(bench, "fit", fit)
    monkeypatch.setattr(bench, "adaptive_class", lambda: bench.PairedTableBoost)
    monkeypatch.setattr(bench, "warm", lambda: None)
    for module, name in ((bench, "primary"), (run, "audit")):
        monkeypatch.setattr(module, "ROOT", tmp_path/name)
        monkeypatch.setattr(module, "ProcessPoolExecutor", ThreadPoolExecutor)
    return calls


@pytest.fixture
def locked(panel):
    bench.freeze()
    run.freeze()
    assert not panel
    return run.locked(True)


def test_order_of_registrations(panel):
    with pytest.raises(FileNotFoundError):
        run.freeze()
    bench.freeze()
    (bench.ROOT / "interrupted.part").write_bytes(b"partial")
    with pytest.raises(FileExistsError):
        run.freeze()
    assert not panel and not run.ROOT.exists()


@pytest.mark.parametrize("name", ["adaptive", "paired", *bench.run.BASELINES])
def test_real_adapters_reproduce_first_fit_on_synthetic_rows(monkeypatch, name):
    task, seed = "grouped", run.SEEDS[0]
    monkeypatch.setattr(holdout131, "panel", SimpleNamespace(load_design=toy), raising=False)
    monkeypatch.setattr(bench, "PairedTableBoost", partial(bench.PairedTableBoost, n_estimators=5))
    if name == "adaptive":
        cls = bench.adaptive_class()
        monkeypatch.setattr(bench, "adaptive_class", lambda: partial(cls, n_estimators=5))
    base, numeric, _ = bench.prepare(task, seed, True)
    config = dict(splits={task: {str(seed): base}}, categorical_tasks=[task])
    meta, inputs = run.prepared(task, config)
    one = bench.measure(name, numeric, base, "test")
    bench.validate(one, "test")
    key = task, seed, name
    two = run.measure(key, inputs, meta, "stamp")
    run.validate(two, key, meta, "stamp", {(task, name): one})
    assert two["explain"]["method"] == name
    assert two["explain"]["eligible"]
    if name in run.OWN:
        e = two["explain"]
        assert e["group_error"] <= 1e-8
        assert all(r["error"] <= 1e-8 for r in e["oracle"].values())
    if name == "adaptive":
        assert one["conditional_hash"] == two["conditional_hash"]
        with pytest.raises(ValueError, match="131"):
            run.validate(two, key, meta, "stamp", {(task, name): dict(one, conditional_hash="a"*64)})


def test_design_and_reconstruction(locked, panel):
    config, registry, stamp, prior = locked
    assert {task for task in registry if registry[task]["eligible"]} == {"wide", "grouped"}
    assert registry["short"]["n"] == 19 and registry["few"]["groups"] == 3
    task, seed, name = key = ("grouped", 131011, "adaptive")
    meta, inputs = run.prepared(task, config)
    assert registry[task] == meta and meta["groups"] == 5 and meta["features"] == 7
    x, y, test, groups, splits = inputs
    assert set(splits) == {131011, 131014}
    for s, (tr, val) in splits.items():
        assert meta["splits"][str(s)] == run.digest(tr, val)
        assert meta["counts"][str(s)] == [len(tr), len(val)]
    assert len(set(meta["splits"].values())) == 2
    base, numeric, _ = bench.prepare(task, seed, True)
    first = {(task, name): bench.measure(name, numeric, base, prior)}
    for s in run.SEEDS:
        key = (task, s, name)
        row = run.measure(key, inputs, meta, stamp)
        run.validate(row, key, meta, stamp, first)
        e = row["explain"]
        assert (e["method"], e["seed"]) == (name, s)
        assert e["group_error"] < 1e-10 and e["column_gap"] < 1e-10
        assert all(r["error"] < 1e-10 for r in e["oracle"].values())
        assert "tail" not in run.encode(row).decode()
        assert not {"x", "test", "yt", "test_rows", "values", "predictions"} & row.keys()
        assert panel[-1] == (name, s, meta["splits"][str(s)])
    broken = deepcopy(registry)
    broken[task]["splits"]["131011"] = "0"*64
    with pytest.raises(ValueError):
        run.validate_registry(config, broken)
    broken = deepcopy(registry)
    broken["few"]["eligible"] = True
    with pytest.raises(ValueError):
        run.validate_registry(config, broken)


def test_first_fit_comparison_and_wrong_pairs(locked):
    config, registry, stamp, prior = locked
    task, seed, name = key = ("wide", 131011, "lightgbm")
    meta, data = run.prepared(task, config)
    base, inputs, _ = bench.prepare(task, seed, False)
    reference = bench.measure(name, inputs, base, prior)
    row = run.measure(key, data, meta, stamp)
    first = {(task, name): reference}
    run.validate(row, key, meta, stamp, first)
    for edit in (dict(raw_hash="1"*64), dict(pred_hash="2"*64), dict(curves_hash="3"*64),
                 dict(rounds=[2]*6), dict(weights=[.5, .5, 0., 0., 0., 0.]), dict(evaluated=[100]*6)):
        with pytest.raises(ValueError, match="131"):
            run.validate(row, key, meta, stamp, {(task, name): dict(reference, **edit)})
    for edit in (dict(protocol="1"*64), dict(split_hash="2"*64), dict(seed=131014), dict(model="adaptive"),
                 dict(explain=dict(row["explain"], seed=100011)),
                 dict(explain=dict(row["explain"], design_hash="3"*64))):
        with pytest.raises(ValueError):
            run.validate(dict(row, **edit), key, meta, stamp, first)
    run.save(key, row)
    changed = json.loads(run.cache(key).read_bytes())
    changed["row"]["rounds"][0] += 1
    run.cache(key).write_bytes(run.encode(changed))
    with pytest.raises(ValueError, match="cache"):
        run.resume(key)


def test_simulated_archive_resume_and_replay(locked, panel, monkeypatch):
    config, registry, stamp, prior = locked
    with pytest.raises(FileNotFoundError):
        cli(monkeypatch, run, "--build")
    cli(monkeypatch, bench, "--build")
    first = run.first_rows(config, prior)
    assert len(first) == 20
    panel.clear()
    key = run.keys(registry)[0]
    meta, data = run.prepared(key[0], config)
    run.save(key, run.measure(key, data, meta, stamp))
    cli(monkeypatch, run, "--build")
    assert len(panel) == 40 and not list(run.ROOT.glob("*.part"))
    assert set(s for _, s, _ in panel) == {131011, 131014}
    assert set(m for m, _, _ in panel) == set(run.MODELS)
    with gzip.open(run.ROOT / "runs.jsonl.gz", "rt") as file:
        rows = list(map(json.loads, file))
    assert len(rows) == 40
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            run.tables(bad, registry, stamp, first)
    result = run.tables(rows, registry, stamp, first)
    for table in ("summary", "tasks"):
        assert set(result[table].model) == set(run.MODELS)
    coalitions = result["coalitions"]
    assert len(coalitions) == 32 and coalitions.checked.all()
    assert set(coalitions.seed) == set(run.SEEDS) and set(coalitions.model) == set(run.OWN)
    tasks, effects = result["tasks"], result["effects"]
    zero = tasks[(tasks.model == "xgboost") & tasks.eligible]
    assert zero.fraction90.eq(1).all() and zero.top3.eq(0).all() and zero.mask_win.eq(.5).all()
    assert len(effects) == 12 and effects.tasks.eq(2).all() and effects.model.eq("adaptive").all()
    assert set(effects[effects.family == "internal"].competitor) == {"paired"}
    assert set(effects[effects.family == "libraries"].competitor) == set(bench.run.BASELINES)
    assert "compact_six" not in run.encode(rows).decode()
    for row in effects.itertuples():
        m = 3 if row.competitor == "paired" else 9
        pivot = tasks[tasks.eligible].pivot(index="task", columns="model", values=row.metric)
        harm = (pivot.adaptive-pivot[row.competitor])*(1 if row.metric == "fraction90" else -1)
        limit = harm.mean() + t.ppf(1-.05/m, 1)*harm.std(ddof=1)/np.sqrt(2)
        assert row.upper == pytest.approx(limit)
        assert row.pass_3pp == (limit < .03)
        assert row.family_pass == effects[effects.family == row.family].pass_3pp.all()
    cli(monkeypatch, run)
    assert len(panel) == 40
    cli(monkeypatch, run, "--replay")
    assert len(panel) == 80
    with pytest.raises(FileExistsError):
        cli(monkeypatch, run, "--build")
    original = run.measure

    def altered(*args):
        row = original(*args)
        row["explain"]["scores_hash"] = "f"*64
        return row

    monkeypatch.setattr(run, "measure", altered)
    with pytest.raises(ValueError, match="Replay mismatch"):
        cli(monkeypatch, run, "--replay")
    (run.ROOT / "tasks.csv").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="audit files"):
        cli(monkeypatch, run)
    (bench.ROOT / "tasks.csv").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="131 inputs"):
        cli(monkeypatch, run)
