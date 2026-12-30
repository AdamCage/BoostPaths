"""Synthetic inputs only. Never invoke a held-out task or its registry."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research import holdout100
from research.holdout100 import bench
from research.search090 import run as wider


def toy(task, seed):
    """Include a native category unseen in training and nonconsecutive field IDs."""
    rng = np.random.default_rng(seed)
    m, n = 96, 130
    data = rng.normal(size=(n, 4))
    y = (rng.random(n) < .45).astype(np.int8)
    frame = pd.DataFrame(data, columns=["one", "two", "three", "four"])
    groups = np.arange(4)
    cats = []
    if task == "mixed":
        ids = rng.integers(3, size=n)
        ids[-1] = 3
        frame.insert(1, "code", np.array(["a", "b", "c", "unknown"])[ids])
        data = np.column_stack((data, np.eye(4)[ids, :3]))
        groups = np.array([0, 2, 3, 4, 1, 1, 1])
        cats = [1]
    return SimpleNamespace(x=data[:m], y=y[:m], test=data[m:], yt=y[m:],
                           native_train=frame.iloc[:m].copy(),
                           native_test=frame.iloc[m:].reset_index(drop=True),
                           groups=groups, cat_features=cats, tr_rows=np.arange(m), test_rows=np.arange(m, n))


@pytest.fixture
def fake_panel(monkeypatch, tmp_path):
    toy_panel = SimpleNamespace(tasks=lambda: ["numeric", "mixed"], categorical_tasks=lambda: ["mixed"],
                                metadata=lambda t: dict(rows=140 if t == "mixed" else 130),
                                load_design=toy)
    monkeypatch.setattr(holdout100, "panel", toy_panel, raising=False)
    monkeypatch.setattr(bench, "ROOT", tmp_path / "out")
    return toy_panel


def test_six_real_adapters_on_synthetic_training_rows(fake_panel):
    seed = bench.SEEDS[0]
    bench.warm()
    meta, numeric, native = bench.prepare("mixed", seed, True)
    x, y, test, yt, tr, val, groups, _ = numeric
    assert np.array_equal(test[-1, groups == 1], np.zeros(3))
    rows = []
    for name in (*bench.METHODS, bench.NATIVE):
        inputs = native if name == bench.NATIVE else numeric
        row = bench.measure(name, inputs, meta, "stamp")
        bench.validate(row, "stamp")
        assert len(row["weights"]) == len(row["rounds"]) == len(row["evaluated"]) == 6
        assert "test_logits" not in row and "tr_rows" not in row and "sample_y" not in row
        assert "unknown" not in bench.previous._json(row).decode()
        if name == bench.NATIVE:
            model, _ = bench.fit(name, native[0], y, tr, val, seed, cat_features=[1])
            assert all(path.get_cat_feature_indices() == [1] for path in model.models)
            assert "explain" not in row
        else:
            assert row["explain"]["raw_hash"] == row["raw_hash"]
            if name == "tail":
                assert len(row["tail_hash"]) == 64 and row["gap"] >= 0
            else:
                # The earlier six-path logit must be recovered without a second prediction pass.
                old_name = "compact" if name == "compact_six" else name
                predict, earlier = wider.candidate(old_name, x, y, tr, val, seed)
                assert row["raw_hash"] == bench.run.digest(predict(test)[1])
                assert row["rounds"] == earlier["rounds"]
                assert row["weights"] == earlier["weights"]
        rows.append(row)
    assert len({r["explain"]["design_hash"] for r in rows[:-1]}) == 1
    assert len({r["split_hash"] for r in rows}) == 1


@pytest.mark.parametrize("kind", ["row", "field", "groups", "category", "registry", "profile"])
def test_reject_unpaired_inputs(fake_panel, kind):
    d = toy("mixed", 919)
    if kind == "row":
        d.test_rows[0] = d.tr_rows[-1]
    if kind == "field":
        d.native_train.iloc[0, 0] += .2
    if kind == "groups":
        d.groups[1] = 99
    if kind == "category":
        d.native_test.loc[len(d.test)-1, "code"] = "a"
    if kind == "profile":
        d.test[0] = d.x[0]
        d.native_test.iloc[0] = d.native_train.iloc[0]
    fake_panel.load_design = lambda *args: d
    with pytest.raises(ValueError):
        bench.prepare("mixed", 919, kind != "registry")


def fake_measure(name, inputs, meta, stamp):
    category = meta["categorical"] > 0
    assert (inputs[-1] is not None) == (category and name == bench.NATIVE)
    loss = {"tail": .4, "compact_six": .41, "catboost": .5, "lightgbm": .42, "xgboost": .43,
            bench.NATIVE: .38}[name]
    h = "a"*64
    extra = {}
    if name == "tail":
        extra.update(tail_hash=h, gap=0., iterations=12)
    if meta["seed"] == bench.SEEDS[0] and name in bench.METHODS:
        extra["explain"] = dict(method=name, seed=meta["seed"], design_hash=h,
                                raw_hash=h, groups=meta["groups"])
    return dict(**meta, model=name, protocol=stamp, cpu=.1, predict=.001, logloss=loss,
                auc=.5, brier=.1, pred_hash=h, raw_hash=h, curves_hash=h,
                weights=[1., 0., 0., 0., 0., 0.], rounds=[1]*6, evaluated=[23]*6, **extra)


def toy_rows():
    protocol = dict(tasks=["numeric", "mixed"], categorical_tasks=["mixed"],
                    rows={"numeric": 130, "mixed": 140})
    rows = [fake_measure(key[2], inputs, meta, "stub") for key, inputs, meta in bench.jobs(protocol)]
    return rows, protocol


def test_explicit_category_coverage_and_reuse_of_numeric_catboost(fake_panel):
    rows, protocol = toy_rows()
    bench.audit(rows, protocol, "stub")
    assert len(rows) == 33 and rows[0]["task"] == "mixed"
    assert sum("explain" in r for r in rows) == 10
    tables = bench.summarize(rows, protocol)
    native = tables["native"]
    matched = native.query("group == 'categorical' and model == 'tail'").iloc[0]
    assert matched.native_tasks == 1 and matched.native_fits == 3
    assert matched.delta == pytest.approx(.02) and np.isnan(matched.high)
    common = native.query("group == 'all'").iloc[0]
    assert common.tasks == 2 and common.reference_loss == pytest.approx((.38+.5)/2)
    assert common.delta == pytest.approx(-.04)
    assert len(tables["means"]) == 5
    assert tables["tasks"].query("model == 'catboost_native'")["rank"].isna().all()
    assert tables["strata"].query("group == 'large'").delta.isna().all()
    with pytest.raises(ValueError, match="Missing"):
        bench.audit([r for r in rows if r["model"] != bench.NATIVE], protocol, "stub")


@pytest.mark.parametrize("issue", ["split_hash", "groups_hash", "native_hash", "rows_hash",
                                   "data_hash", "weights", "rounds", "explain", "design", "order"])
def test_audit_and_replay_reject_corruption(fake_panel, issue):
    rows, protocol = toy_rows()
    row = next(r for r in rows if r["model"] == "tail")
    original = deepcopy(row)
    bench.verify_replay(dict(original, cpu=8., predict=5.), original)
    if issue.endswith("_hash"):
        row[issue] = "f"*64
    elif issue == "weights":
        row["weights"] = [.2]*6
    elif issue == "rounds":
        row["rounds"][0] = 769
    elif issue == "order":
        row["model"] = "compact_six"
        row["explain"]["method"] = "compact_six"
    elif issue == "explain":
        del row["explain"]
    else:
        row["explain"]["design_hash"] = "f"*64
    with pytest.raises(ValueError):
        bench.audit(rows, protocol, "stub")
    with pytest.raises(ValueError, match="Replay"):
        bench.verify_replay(row, original)


def test_primary_levels_and_task_based_size_groups(fake_panel):
    template, _ = toy_rows()
    rows = []
    gaps = np.array([-.02, -.03, .04, -.01, -.04])
    for i, gap in enumerate(gaps):
        for r in template:
            if r["task"] == "numeric":
                rows.append(dict(r, task=str(i), n_test=(10 if i == 2 else 10000),
                                 n_train=(2000 if i < 2 else 2001)+r["seed"]-100012,
                                 logloss=.5 + (gap if r["model"] == "tail" else 0)))
    tables = bench.summarize(rows, {"categorical_tasks": []})
    effects = tables["effects"].set_index("reference")
    for name in ("catboost", "lightgbm", "xgboost"):
        assert effects.loc[name, "delta"] == pytest.approx(gaps.mean())
        assert effects.loc[name, "high"] == pytest.approx(
            gaps.mean()+t.ppf(1-.05/6, 4)*gaps.std(ddof=1)/np.sqrt(5))
        assert not effects.loc[name, "family_pass"]
    assert effects.loc["compact_six", "level"] == pytest.approx(.95)
    strata = tables["strata"].query("reference == 'catboost'").set_index("group")
    assert strata.loc["small", "delta"] == pytest.approx(gaps[:2].mean())
    assert strata.loc["large", "delta"] == pytest.approx(gaps[2:].mean())


def test_frozen_cli_on_mock_panel_only(fake_panel, monkeypatch):
    loads, fits = [], []

    def load(task, seed):
        loads.append((task, seed))
        return toy(task, seed)

    def measure(name, inputs, meta, stamp):
        fits.append(name)
        return fake_measure(name, inputs, meta, stamp)

    fake_panel.load_design = load
    monkeypatch.setattr(bench.previous, "_source_hash", lambda path: "f"*64)
    monkeypatch.setattr(bench.previous, "environment", lambda: dict(python="toy"))
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench, "warm", lambda: None)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["bench", "--workers", "2", *args])
        bench.main()

    cli("--freeze")
    assert not loads and not fits
    frozen = json.loads((bench.ROOT / "protocol.json").read_bytes())
    assert {"src/boostpaths/tail.py", "src/boostpaths/tail_tree.py", "src/boostpaths/retention.py",
            "research/holdout100/panel.py", "research/holdout100/bench.py",
            "research/external101/run.py", "research/external101/plan.md"} <= frozen["files"].keys()
    with pytest.raises(FileExistsError):
        cli("--freeze")
    cli("--build")
    assert len(set(loads)) == len(loads) == 6 and len(fits) == 33
    assert not list(bench.ROOT.glob("*.part"))
    with gzip.open(bench.ROOT/"runs.jsonl.gz", "rt") as file:
        assert len(list(map(json.loads, file))) == 33
    cli()
    assert len(loads) == 6 and len(fits) == 33
    cli("--replay")
    assert len(loads) == 12 and len(fits) == 66
    (bench.ROOT / "strata.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed result"):
        cli()
    monkeypatch.setattr(bench.previous, "_source_hash", lambda path: "e"*64)
    with pytest.raises(ValueError, match="sources"):
        cli()
