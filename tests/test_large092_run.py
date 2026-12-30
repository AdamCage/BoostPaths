"""Read the published 092 archive. Fault injection uses copies, never fits models."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "092"
HASHES = {
    "means.csv": "d292bc0928fd9cfc0787632532a3a83d4c2ea7fd2fb28917e99802d456dd7d4b",
    "protocol.json": "2b4912a31f1492ed2c85694c5cc82776a478991b3f4459652d346b8242c4e9a6",
    "runs.jsonl": "535376ef0044989005bf74aa1e9e8318127cb4a56d84d6eba1473ec0bbf043db",
    "tasks.csv": "234f20baacc4d039192b16434333c0d8d3c7ff167d07bb92660782f38c42c13c",
}


@pytest.fixture
def saved():
    rows = [json.loads(line) for line in (OUT / "runs.jsonl").read_bytes().splitlines()]
    return rows, json.loads((OUT / "protocol.json").read_bytes())


@pytest.fixture
def runner(monkeypatch):
    for package in ("lightgbm", "xgboost", "numba"):
        pytest.importorskip(package)
    from research.large092 import run

    monkeypatch.chdir(ROOT)
    return run


def test_published_archive_and_paths(saved):
    for name, digest in HASHES.items():
        assert sha256((OUT / name).read_bytes()).hexdigest() == digest
    rows, protocol = saved
    assert protocol["setup"]["seed"] == 92011
    data = protocol["data"]
    assert sum(s["n_train"] for s in data.values()) == 282411
    assert sum(s["n_test"] for s in data.values()) == 94112
    assert len(rows) == 20
    assert sum(sum(r["evaluated"]) for r in rows) == 40489
    assert sum(sum(r["rounds"]) for r in rows) == 35186
    assert sum(r["cpu"] for r in rows) == pytest.approx(641.96875)
    for row in rows:
        assert row["peak_mib"] >= row["pre_peak_mib"] > 0
        assert all(type(n) is int for k in ("rounds", "evaluated") for n in row[k])
        for key, n in (("weights", 6), ("prior_weights", 2)):
            w = np.asarray(row[key])
            assert w.shape == (n,) and np.all(np.isfinite(w)) and np.all(w >= 0)
            np.testing.assert_allclose(w.sum(), 1, atol=1e-10, rtol=0)
        pair = np.asarray(row["weights"][:2])
        np.testing.assert_allclose(pair / pair.sum(), row["prior_weights"], atol=1e-10, rtol=0)
    losses = {(r["task"], r["model"]): r["six"]["logloss"] for r in rows}
    assert [min(protocol["setup"]["paths"]["models"], key=lambda m: losses[t, m])
            for t in ("vehicleloan", "airservice", "kickfund", "motorcycle")] == [
                "catboost", "catboost", "catboost", "compact"]


def test_protocol_and_both_tables(runner, saved, monkeypatch, tmp_path):
    rows, settings = saved
    assert runner.signature(False) == settings["setup"]
    runner.report(rows, settings, False)
    monkeypatch.setattr(runner, "OUT", tmp_path)
    for table in ("means", "tasks"):
        runner.report(rows, settings, True)
        (tmp_path / (table + ".csv")).write_bytes(b"edited")
        with pytest.raises(ValueError, match="Changed table " + table):
            runner.report(rows, settings, False)


def test_missing_duplicate_and_damaged_entries(runner, saved):
    rows, settings = saved
    with pytest.raises(ValueError, match="Missing fits"):
        runner.audit(rows[:-1], settings)
    with pytest.raises(KeyError):
        runner.audit(rows + rows[:1], settings)
    edits = [
        {"data_hash": "0"*64}, {"split_hash": "1"*64}, {"cpu": -1},
        {"peak_mib": np.inf}, {"predict": np.nan}, {"raw_hash": "short"},
        {"weights": [0.2]*6}, {"weights": [1.01, -0.01, 0, 0, 0, 0]},
        {"rounds": [0]*6}, {"evaluated": [769]*6}, {"evaluated": [768]*5},
        {"rounds": [10]*6, "evaluated": [9]*6},
    ]
    for stage in ("two", "six"):
        for key, value in [("pred_hash", ""), ("auc", 1.1), ("brier", -0.1), ("logloss", np.nan)]:
            edits.append({stage: {**rows[0][stage], key: value}})
    for edit in edits:
        with pytest.raises(ValueError):
            runner.audit([{**rows[0], **edit}, *rows[1:]], settings)


def test_replay_checks_everything_except_timings(runner, saved, monkeypatch, capsys):
    rows, settings = saved
    recorded = {(r["task"], r["model"]): deepcopy(r) for r in rows}
    for row in recorded.values():
        for key in runner.TIMING:
            row[key] += 1
    monkeypatch.setattr(sys, "argv", ["run", "--replay", "--workers", "1"])
    monkeypatch.setattr(runner, "signature", lambda _: settings["setup"])
    monkeypatch.setattr(runner, "prepare", lambda: settings["data"])
    monkeypatch.setattr(runner, "isolated", recorded.__getitem__)
    runner.main()
    assert "Verified 20 fits" in capsys.readouterr().out
    # Valid-looking but different predictions and paths must still fail replay.
    row = recorded["vehicleloan", "compact"]
    for field in ("raw_hash", "rounds", "prior_weights", "six"):
        with monkeypatch.context() as patch:
            value = {"raw_hash": "0"*64, "rounds": [1]*6, "prior_weights": [0.4, 0.6],
                     "six": {**row["six"], "pred_hash": "f"*64}}[field]
            patch.setitem(row, field, value)
            with pytest.raises(ValueError, match="Replay mismatch"):
                runner.main()
    monkeypatch.setattr(runner, "prepare", lambda: {})
    with pytest.raises(ValueError, match="Data changed"):
        runner.main()
    monkeypatch.setattr(runner, "signature", lambda _: {})
    with pytest.raises(ValueError, match="Protocol changed"):
        runner.main()
