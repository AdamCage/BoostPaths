"""Verify the paired design and the archive using only synthetic rows and test doubles."""
from concurrent.futures import ThreadPoolExecutor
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
from research.holdout131 import bench


N = {"mixed": 96, "edge": 2000, "large": 2001}
SEED = 131011


def design(task, seed):
    m = N[task]
    n = m + 34
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    x[1] = x[0]  # A repeated training profile with conflicting labels.
    y = (np.arange(n) % 2).astype(np.int8)
    native = pd.DataFrame(x.copy(), columns=list("abc"))
    groups, cats = np.arange(3), []
    if task == "mixed":
        ids = np.arange(n) % 3
        ids[1], ids[-1] = 0, 3
        native.insert(1, "field", np.array(["a", "b", "c", "unknown"])[ids])
        x = np.column_stack((x, np.eye(4)[ids, :3]))
        groups, cats = np.array([0, 2, 3, 1, 1, 1]), [1]
    return SimpleNamespace(x=x[:m], y=y[:m], test=x[m:], yt=y[m:],
                           native_train=native.iloc[:m].copy(),
                           native_test=native.iloc[m:].reset_index(drop=True),
                           groups=groups, cat_features=cats,
                           tr_rows=np.arange(m), test_rows=np.arange(m, n))


class FixtureModel:
    def __init__(self, *, random_state=0):
        self.seed = random_state

    def get_params(self):
        return dict(n_estimators=768, patience=50, random_state=self.seed)

    def fit(self, x, y, *, validation_indices):
        self.training = x, y, validation_indices
        self.validation_curves_ = [np.array([.6, .59]) for _ in range(6)]
        self.rounds_ = np.array([1, 2, 1, 2, 1, 2])
        self.weights_ = np.array([.25, .25, .25, .25, 0., 0.])
        self.conditional_ = [np.ones(n)/n for n in self.rounds_]
        return self

    def decision_function(self, x):
        return np.asarray(x)[:, 0].astype(float) * .1

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1-p, p])


@pytest.fixture
def panel(tmp_path, monkeypatch):
    data = SimpleNamespace(tasks=lambda: list(N), categorical_tasks=lambda: ["mixed"],
                           metadata=lambda task: dict(rows=N[task]+34), load_design=design)
    monkeypatch.setattr(holdout131, "panel", data, raising=False)
    monkeypatch.setattr(bench, "ROOT", tmp_path / "synthetic")
    monkeypatch.setattr(bench, "adaptive_class", lambda: FixtureModel)
    monkeypatch.setattr(bench, "PairedTableBoost", FixtureModel)
    monkeypatch.setattr(bench.previous, "_source_hash", lambda f: "a"*64)
    monkeypatch.setattr(bench, "warm", lambda: None)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    return data


def test_adaptive_and_132_adapter(panel, monkeypatch):
    meta, inputs, native = bench.prepare("mixed", SEED, True)
    x, y, test, yt, tr, val, groups, _ = inputs
    assert (0 in val) == (1 in val)
    assert not test[-1, groups == 1].any()
    assert native[0].shape[1] == meta["groups"] == 4 and native[-1] == [1]
    assert meta["split_hash"] == bench.digest(tr, val) == bench.digest(*native[4:6])
    for model in ("adaptive", "paired"):
        row = bench.measure(model, inputs, meta, "stamp")
        bench.validate(row, "stamp")
        raw = .1 * test[:, 0]
        assert row["raw_hash"] == bench.digest(raw)
        assert row["weights"] == [.25]*4 + [0.]*2
        assert ("conditional_hash" in row) == (model == "adaptive")
        assert row["logloss"] == pytest.approx((np.logaddexp(0, raw)-yt*raw).mean())
        assert "test_rows" not in row and "unknown" not in bench.encode(row).decode()
    tr2, val2 = bench.previous.split(x, y, 131014)
    model, details = bench.fit("adaptive", x, y, tr2, val2, 131014)
    assert model.seed == 131014 and model.training[0] is x and model.training[1] is y
    assert np.array_equal(model.training[2], val2) and not np.array_equal(val, val2)
    assert details["curves_hash"] == bench.digest(*model.validation_curves_)
    with pytest.raises(ValueError):
        bench.fit("adaptive", x, y, tr, val2, SEED)
    with pytest.raises(ValueError):
        bench.fit("adaptive", x, y, tr, val, SEED, cat_features=[1])
    monkeypatch.setattr(FixtureModel, "predict_proba", lambda self, x: np.zeros((len(x), 2)))
    with pytest.raises(AssertionError):
        bench.measure("adaptive", inputs, meta, "stamp")


def test_method_dispatch_and_role_labels(panel, monkeypatch):
    class Adaptive(FixtureModel):
        pass

    class Paired(FixtureModel):
        pass

    monkeypatch.setattr(bench, "adaptive_class", lambda: Adaptive)
    monkeypatch.setattr(bench, "PairedTableBoost", Paired)
    x, y, _, _, tr, val, _, _ = bench.prepare("mixed", SEED, True)[1]
    for name, cls in (("adaptive", Adaptive), ("paired", Paired)):
        model, _ = bench.fit(name, x, y, tr, val, SEED)
        assert type(model) is cls and model.seed == SEED
    for old in ("joint", "compact_six"):
        with pytest.raises(ValueError):
            bench.fit(old, x, y, tr, val, SEED)


def test_conditional_mixture_fingerprint():
    v = [np.array([.15, .85])]*6
    assert bench.conditional_hash(v, [2]*6) == bench.digest(*v)
    assert bench.conditional_hash([v[0][::-1], *v[1:]], [2]*6) != bench.digest(*v)
    for bad in ([.2, .7], [np.nan, 0.], [1.01, -.01], [1.]):
        with pytest.raises(ValueError, match="prefix"):
            bench.conditional_hash([bad, *v[1:]], [2]*6)
    with pytest.raises(ValueError, match="prefix"):
        bench.conditional_hash(v[:5], [2]*6)


@pytest.mark.parametrize("name", [*bench.run.BASELINES, bench.NATIVE])
def test_library_six_validation_paths_and_six_refits(panel, monkeypatch, name):
    meta, numeric, native = bench.prepare("mixed", SEED, True)
    inputs = native if name == bench.NATIVE else numeric
    x, y, test, yt, tr, val, _, cats = inputs
    library = "catboost" if cats else name
    calls = []

    def training(lib, cfg, a, b, steps, valid=None):
        assert lib == library and cfg.get("cat_features") == cats
        calls.append((cfg, steps))
        if valid is not None:
            assert steps == 768 and len(calls) <= 6
            np.testing.assert_array_equal(a, np.asarray(x)[tr])
            np.testing.assert_array_equal(b, y[tr])
            np.testing.assert_array_equal(valid[0], np.asarray(x)[val])
            np.testing.assert_array_equal(valid[1], y[val])
            return None, [.6, .55 + .001*len(calls)]
        assert a is x and b is y and len(calls) > 6

        def raw(data, **kwargs):
            assert data is test
            return np.zeros(len(data))

        return SimpleNamespace(predict=raw, inplace_predict=raw), None

    monkeypatch.setattr(bench.matched.baselines, "_train", training)
    row = bench.measure(name, inputs, meta, "stamp")
    bench.validate(row, "stamp")
    assert len(calls) == 12
    assert [cfg for cfg, _ in calls[:6]] == [cfg for cfg, _ in calls[6:]]
    assert row["rounds"] == [n for _, n in calls[6:]]
    assert row["logloss"] == pytest.approx(np.log(2.))


def test_native_catboost_reuses_118_fitting_rule_on_synthetic_rows(panel, monkeypatch):
    monkeypatch.setattr(bench.matched.baselines, "MAX_ROUNDS", 5)
    meta, _, inputs = bench.prepare("mixed", SEED, True)
    x, y, test, _, tr, val, _, cats = inputs
    expected, details = bench.origin.fit(bench.NATIVE, x, y, tr, val, SEED, cat_features=cats)
    row = bench.measure(bench.NATIVE, inputs, meta, "stamp")
    bench.validate(row, "stamp")
    assert all(m.get_cat_feature_indices() == cats for m in expected.models)
    assert row["raw_hash"] == bench.digest(expected.decision_function(test))
    assert all(row[k] == value for k, value in details.items())


@pytest.mark.parametrize("bad", ["row", "field", "groups", "category", "profile", "labels", "registry"])
def test_bad_input(panel, bad):
    d = design("mixed", SEED)
    if bad == "row":
        d.test_rows[0] = d.tr_rows[-1]
    elif bad == "field":
        d.native_train.iloc[0, 0] += .2
    elif bad == "groups":
        d.groups[1] = 99
    elif bad == "category":
        d.native_test.loc[len(d.test)-1, "field"] = "a"
    elif bad == "profile":
        d.test[0] = d.x[0]
        d.native_test.iloc[0] = d.native_train.iloc[0]
    elif bad == "labels":
        d.yt[:] = 0
    panel.load_design = lambda *args: d
    with pytest.raises(ValueError):
        bench.prepare("mixed", SEED, bad != "registry")


def result(name, inputs, meta, stamp):
    i = list(N).index(meta["task"])
    gain = {"adaptive": 0., "paired": -.01, "catboost": .1+i*.001,
            "lightgbm": .04, "xgboost": .05, bench.NATIVE: -.02}[name]
    base = .45 + (meta["seed"]-SEED) * .005
    extra = {"conditional_hash": "9"*64} if name == "adaptive" else {}
    return dict(**meta, **extra, model=name, protocol=stamp, cpu=.4, predict=.02,
                logloss=base+gain, brier=.1, auc=.6, rounds=[1]*6,
                weights=[1/6]*6, evaluated=[100]*6,
                raw_hash="1"*64, pred_hash="2"*64, curves_hash="3"*64)


@pytest.fixture
def synthetic(panel):
    bench.freeze()
    p, stamp = bench.locked(True)
    rows = [result(m, None, p["splits"][t][str(s)], stamp) for t, s, m in bench.keys(p)]
    return p, stamp, rows


def test_by_task_and_separate_comparisons(synthetic):
    p, stamp, rows = synthetic
    assert len(rows) == 48
    assert set(p["defaults"]) == {"adaptive", "paired"}
    for m in ("adaptive_table", "adaptive_paths", "adaptive_kernel", "adaptive_split",
              "paired", "joint_six", "tail_tree"):
        assert f"src/boostpaths/{m}.py" in p["files"]
    assert "research/holdout118/bench.py" in p["files"]
    bench.audit(rows, p, stamp)
    summary = bench.summarize(rows, p)
    effects = summary["effects"].set_index("reference")
    assert effects.loc["paired", "level"] == .95
    assert not effects.loc["paired", "confirmed"]
    libs = effects.loc[list(bench.run.BASELINES)]
    assert len(libs) == 3 and libs.family_pass.all() and libs.tasks.eq(3).all()
    cat = libs.loc["catboost"]
    d = np.array([-.10, -.101, -.102])
    assert cat.level == pytest.approx(1-.05/3)
    assert cat.high == pytest.approx(d.mean()+t.ppf(1-.05/6, 2)*d.std(ddof=1)/np.sqrt(3))
    assert cat.loo_high == pytest.approx(-.1005)
    assert summary["strata"].groupby("group").tasks.first().to_dict() == {"small": 2, "large": 1}
    assert len(summary["means"]) == 5
    assert set(summary["means"].model) == set(bench.METHODS)
    assert set(summary["strata"].reference) == set(bench.METHODS[1:])
    assert "adaptive_loss" in summary["strata"]
    assert set(summary["native"].model) == {"adaptive", "catboost"}
    assert summary["means"].set_index("model").loc["adaptive", "rank"] == 2
    native = summary["native"]
    assert native.native_fits.eq(3).all() and native.iloc[:2].high.isna().all()
    assert native.iloc[-1].delta == pytest.approx((.02-.101-.102)/3.)
    for r in rows:
        if r["model"] == "catboost" and r["task"] == "edge":
            r["logloss"] = .01
    adverse = bench.summarize(rows, p)["effects"]
    assert not adverse[adverse.family == "libraries"].family_pass.any()
    assert adverse[adverse.reference == "catboost"].iloc[0].losses == 1


def test_frozen_design_and_diagnostics(synthetic):
    p, stamp, rows = synthetic
    for broken in (rows[1:], rows+[rows[0]], [r for r in rows if r["model"] != bench.NATIVE]):
        with pytest.raises(ValueError):
            bench.audit(broken, p, stamp)
    edits = [{k: "4"*64} for k in (*bench.IDENTITY, "protocol")]
    edits += [dict(n_train=999), dict(raw_hash="missing"), dict(cpu=-.1), dict(extra="private"),
              dict(weights=[.3]*6), dict(rounds=[101]*6), dict(evaluated=[769]*6),
              dict(auc=np.nan), dict(logloss=np.inf), dict(rounds=[1]*5)]
    for edit in edits:
        with pytest.raises(ValueError):
            bench.audit([dict(rows[0], **edit), *rows[1:]], p, stamp)
    key = bench.keys(p)[0]
    bench.checkpoint(key, rows[0])
    path = bench.cache(key)
    corrupt = json.loads(path.read_bytes())
    corrupt["row"]["cpu"] += 1
    path.write_bytes(bench.encode(corrupt))
    with pytest.raises(ValueError, match="cached"):
        bench.resume(key, p, stamp)
    bench.checkpoint(key, dict(rows[0], split_hash="4"*64))
    with pytest.raises(ValueError, match="frozen"):
        bench.resume(key, p, stamp)


def test_coverage_without_categorical_inputs(panel):
    panel.tasks = lambda: ["edge", "large"]
    panel.categorical_tasks = lambda: []
    bench.freeze()
    p, stamp = bench.locked(False)
    rows = [result(m, None, p["splits"][t][str(s)], stamp) for t, s, m in bench.keys(p)]
    bench.audit(rows, p, stamp)
    tables = bench.summarize(rows, p)
    native = tables["native"]
    assert native.tasks.tolist() == [0, 0, 2]
    assert native.native_fits.eq(0).all() and native.iloc[:2].delta.isna().all()
    assert native.iloc[-1].delta == pytest.approx(-.1015)


def test_registry_count_mismatch(panel):
    panel.metadata = lambda task: dict(rows=N[task]+35)
    with pytest.raises(ValueError, match="frozen split"):
        bench.freeze()
    assert not (bench.ROOT / "protocol.json").exists()


def test_resume_verify_and_full_replay(synthetic, panel, monkeypatch):
    p, stamp, rows = synthetic
    calls = []
    loads = []

    def record(name, inputs, meta, stamp):
        assert isinstance(inputs[0], pd.DataFrame) == (name == bench.NATIVE)
        calls.append((meta["task"], meta["seed"], name))
        return dict(result(name, inputs, meta, stamp), cpu=.6+len(calls)*.01)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["bench", *args, "--workers", "2"])
        bench.main()

    def load(task, seed):
        loads.append((task, seed))
        return design(task, seed)

    panel.load_design = load
    monkeypatch.setattr(bench, "measure", record)
    with pytest.raises(FileExistsError):
        cli("--freeze")
    key = bench.keys(p)[0]
    bench.checkpoint(key, rows[0])
    cli("--build")
    assert len(loads) == 9 and loads[0][0] == "large"
    assert len(calls) == 47 and key not in calls
    assert not list(bench.ROOT.glob("*.part"))
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt") as file:
        assert list(map(json.loads, file))[0] == rows[0]
    cli()
    assert len(calls) == 47 and len(loads) == 9
    with pytest.raises(FileExistsError):
        cli("--build")
    cli("--replay")
    assert len(calls) == 95 and len(loads) == 18
    monkeypatch.setattr(bench, "measure", lambda *args: dict(record(*args), curves_hash="0"*64))
    with pytest.raises(ValueError, match="Replay mismatch"):
        cli("--replay")
    (bench.ROOT / "tasks.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed result"):
        cli()


def test_changes_before_restart(synthetic, panel, monkeypatch):
    p, stamp, rows = synthetic
    panel.load_design = lambda task, seed: design(task, seed+1)
    with pytest.raises(ValueError, match="frozen design"):
        bench.execute(p, stamp, 2)
    monkeypatch.setattr(bench, "environment", lambda: {})
    with pytest.raises(ValueError, match="environment"):
        bench.locked(True)
    assert bench.locked(False) == (p, stamp)
    monkeypatch.setattr(bench.previous, "_source_hash", lambda f: "b"*64)
    with pytest.raises(ValueError, match="sources"):
        bench.locked(False)
