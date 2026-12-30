"""Synthetic-only tests for registration, public fits, exact games and resumption."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research import confirm143
from research.confirm143 import bench


def toy():
    rng = np.random.default_rng(411)
    z = rng.normal(size=(152, 4))
    level = np.arange(len(z)) % 3
    labels = (z[:, 0]*z[:, 2]+level-1+rng.normal(size=len(z)) > 0).astype(np.int8)
    raw = pd.DataFrame(z)
    raw.insert(1, "level", level.astype(str))
    x = np.column_stack((z, np.eye(3)[level]))
    cut = 112
    return SimpleNamespace(x=x[:cut], y=labels[:cut], test=x[cut:], yt=labels[cut:],
                           native_train=raw.iloc[:cut].reset_index(drop=True),
                           native_test=raw.iloc[cut:].reset_index(drop=True), cat_features=[1],
                           groups=np.array([0, 2, 3, 4, 1, 1, 1]), tr_rows=np.arange(cut),
                           test_rows=np.arange(cut, len(x)))


def fake_panel(design, calls):
    def load(task, outer):
        calls.append((task, outer))
        return design

    return SimpleNamespace(tasks=lambda: ["one", "two"], categorical_tasks=lambda: ["one", "two"],
                           metadata=lambda t: dict(rows=152), part=lambda t: {"one": "a", "two": "b"}[t],
                           load_design=load)


@pytest.fixture(scope="module")
def synthetic():
    design = toy()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(confirm143, "panel", fake_panel(design, []), raising=False)
        patch.setattr(bench, "files", lambda: [Path("research/confirm143/bench.py")])
        protocol = bench.signature()
        outer = bench.OUTERS[0]
        meta, numeric, native = bench.prepare("one", outer, True)
        bench.validate_design(meta, "one", outer, protocol)
        assert native[4] == [1] and native[5] is numeric[5]
        assert len(meta["splits"]) == 6 and meta["groups"] == 5
        protocol["splits"] = {"one": {str(outer): meta}}
        original = bench.classifier
        patch.setattr(bench, "classifier", lambda s: original(s, n_estimators=5))
        records = {}
        for name in bench.METHODS:
            key = "one", outer, outer, name
            r = bench.measure(key, numeric, meta, "stamp")
            bench.check_row(r, key, protocol, "stamp")
            records[name] = r
    return protocol, meta, records


def test_real_synthetic_fit_and_group_games(synthetic):
    _, meta, records = synthetic
    for name, row in records.items():
        assert row["explain"]["method"] == name
        assert row["seed"] == row["explain"]["seed"] == 143011
        assert row["design_hash"] == meta["design_hash"]
        assert row["permutation_cpu"] <= row["explain_cpu"]
        assert row["explain"]["error"] < 1e-8
        assert [c["seed"] for c in row["components"]] == [143011, 144011, 145011]
        assert all(len(c["weights"]) == len(c["rounds"]) == 6 for c in row["components"])
        if name == bench.OWN:
            assert len(row["keep"]) == 5 and row["exact_cpu"] >= 0
            assert row["explain"]["group_error"] < 1e-8
            for unit in ("groups", "columns"):
                assert row["explain"]["oracle"][unit]["error"] < 1e-8
        else:
            assert "exact_cpu" not in row and "keep" not in row


def update(row):
    row.update(bench.hashes(row["components"], row["explain"]))
    row["run_hash"] = bench.checksum(bench.stable(row))
    return row


def relabel(records, key, data, d, stamp):
    """Cheap copy of a real synthetic record for the scheduler and archive tests."""
    task, outer, seed, name = key
    r = deepcopy(records[name])
    r.update({k: d[k] for k in bench.SHARED})
    r.update(seed=seed, protocol=stamp, split_hash=d["splits"][str(seed)])
    r["explain"].update(seed=seed, design_hash=d["design_hash"])
    for j, p in zip(bench.seeds(seed), r["components"], strict=True):
        n, m = d["counts"][str(j)]
        p.update(seed=j, n_inner=n, n_valid=m, split_hash=d["splits"][str(j)])
    return update(r)


def test_pair_and_replay(synthetic):
    _, meta, records = synthetic
    for name, r in records.items():
        key = ("one", 143011, 143014, name)
        b = relabel(records, key, None, meta, "stamp")
        pair = bench.pair(r, b)
        assert pair["model"] == name and ("exact_top3" in pair) == (name == bench.OWN)
        with pytest.raises(ValueError):
            bench.pair(b, r)
        with pytest.raises(ValueError):
            bench.pair(r, dict(b, groups_hash="0"*64))
        bench.verify_replay(r, dict(r, cpu=99., predict_cpu=1., permutation_cpu=5.))
        with pytest.raises(ValueError, match="Replay mismatch"):
            bench.verify_replay(r, dict(r, explain=dict(r["explain"], error=1e-11)))


@pytest.mark.parametrize("kind", ["split", "weights", "curves", "raw", "design", "slot", "oracle", "keep"])
def test_corrupt_rows_even_after_checksum_update(synthetic, kind):
    p, _, records = synthetic
    r = deepcopy(records[bench.OWN])
    if kind == "split":
        r["components"][1]["split_hash"] = "0"*64
    elif kind == "weights":
        r["components"][2]["weights"] = [0.]*6
    elif kind == "curves":
        r["components"][1]["curves_hash"] = "-"
    elif kind == "raw":
        r["raw_hash"] = "d"*64
    elif kind == "design":
        r["explain"]["design_hash"] = "0"*64
    elif kind == "slot":
        r["explain"]["seed"] = 100011
    elif kind == "oracle":
        r["explain"]["oracle"]["groups"]["error"] = 1e-4
    else:
        r["keep"][2] = 1.01
    with pytest.raises(ValueError):
        bench.check_row(update(r), ("one", 143011, 143011, bench.OWN), p, "stamp")


def test_protocol_resume_and_full_replay(tmp_path, monkeypatch, synthetic):
    _, _, records = synthetic
    calls = []
    monkeypatch.setattr(confirm143, "panel", fake_panel(toy(), calls), raising=False)
    monkeypatch.setattr(bench, "files", lambda: [Path("research/confirm143/bench.py")])
    monkeypatch.setattr(bench, "ROOT", tmp_path/"output")
    monkeypatch.setattr(bench, "warm", lambda: None)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    fits = []

    def one(*args):
        fits.append(args[0])
        return relabel(records, *args)

    def command(*args):
        monkeypatch.setattr(sys, "argv", ["test", "--workers", "2", *args])
        bench.main()

    monkeypatch.setattr(bench, "measure", one)
    command("--freeze")
    assert len(calls) == 6 and not fits
    protocol, stamp = bench.locked()
    key = bench.keys(protocol)[0]
    r = relabel(records, key, None, protocol["splits"]["one"]["143011"], stamp)
    bench.checkpoint(key, r)
    calls.clear()
    command("--build")
    assert len(calls) == 6 and len(fits) == 47 and key not in fits
    assert not list(bench.ROOT.glob("*.part"))
    assert {f.name for f in bench.ROOT.iterdir()} == {*bench.ARTIFACTS, "checksums.json"}
    archived = bench.read()
    assert len(archived) == 48
    from research.confirm143 import stats

    tables = stats.tables(archived, protocol["tasks"])
    assert len(tables["predictive"]) == 3 and len(tables["effects"]) == 9
    assert tables["decision"].complete.item()
    command()
    command("--replay")
    assert len(calls) == 12 and len(fits) == 95
    with pytest.raises(FileExistsError):
        command("--build")
    with pytest.raises(FileExistsError):
        command("--freeze")
    (bench.ROOT/"runs.jsonl.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed result hashes"):
        bench.read()


def test_no_overlapping_data(monkeypatch):
    data = toy()
    monkeypatch.setattr(confirm143, "panel", fake_panel(data, []), raising=False)
    data.test_rows[0] = data.tr_rows[0]
    with pytest.raises(ValueError, match="Overlapping"):
        bench.prepare("one", 143011, True)
