"""Table and replay checks on engineering examples only. No 055 study samples."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from boostpaths import trace_study as study
from boostpaths.trace_capture import Config, has_trace


def _examples():
    # Symmetric duplicate columns and an exact tie at the root.
    x = np.repeat([-1., 0., 1.], 32)
    X = np.column_stack((x, x))
    y = np.zeros(96, dtype=int)
    y[:8] = y[32:56] = y[64:72] = 1
    yield dict(world="tie", repeat=0, source="standard"), X, y, Config(rounds=2, penalty=0., leaves=2)
    # A two-tree fit with a third, rejected attempt.
    X = np.repeat([0., 1.], 250)[:, None]
    y = np.zeros(500, dtype=int)
    y[:3] = y[-7:] = 1
    cfg = Config(history="zero", l2=0., min_data=1)
    yield dict(world="stop", repeat=0, source="zero"), X, y, cfg


def test_fixed_design_without_drawing_study_data(monkeypatch):
    from boostpaths import mechanism_design
    def stub(world, repeat):
        return np.ones((128, 8)), np.arange(128) % 2, None, None
    monkeypatch.setattr(mechanism_design, "sample", stub)
    cases = list(study._cases())
    assert len(cases) == 32
    for meta, _, _, cfg in cases:
        assert cfg.rounds == 12 and cfg.leaves == 5 and cfg.depth == 3 and cfg.bins == 12
        assert cfg.min_data == 10 and cfg.min_hess == 1.
        assert cfg.seed == 55000 + meta["repeat"]
        assert cfg.penalty == (0. if meta["source"] == "standard" else .5)


def test_emit_and_replay_engineering_examples(tmp_path, monkeypatch):
    try:
        ready = has_trace()
    except ImportError:
        ready = False
    if not ready:
        if os.environ.get("BOOSTPATHS_REQUIRE_TRACE") == "1":
            pytest.fail("Missing trace ABI 1")
        pytest.skip("Missing trace ABI 1")
    monkeypatch.setattr(study, "_cases", _examples)
    study.run(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == set(study.FILES)
    with pytest.raises(FileExistsError):
        study.run(tmp_path)
    with (tmp_path / "trace_fits.csv").open() as f:
        tie, stop = csv.DictReader(f)
    assert int(tie["tied_states"]) >= 1 and tie["first_tie_tree"] == "1"
    assert (stop["attempts"], stop["trees"], stop["leaves"]) == ("3", "2", "4")
    with (tmp_path / "trace_world_source_policy.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    tie, stop = [r for r in rows if r["policy"] == "zero"]
    assert tie["states"] == "0" and tie["change_rate"] == "" and tie["first_roots"] == "1"
    assert stop["states"] == stop["stop"] == stop["within_stop"] == stop["states_rejected_tree"] == "1"
    assert stop["roots"] == stop["common_splits"] == "0" and stop["raw_gap_mean"] == ""
    with gzip.open(tmp_path / study.RAW, "rt") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 2 and records[1]["events"].endswith("D,1\n")
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    study.verify(tmp_path)
    with (tmp_path / "trace_policy.csv").open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="trace_policy.csv"):
        study.verify(tmp_path)


def _recorded():
    folder = Path(os.environ.get("BOOSTPATHS_TRACE_RESULTS", "results/055"))
    if not (folder / study.RAW).is_file():
        pytest.skip("Requires the numerical trace release, or BOOSTPATHS_TRACE_RESULTS")
    return folder


def test_055_empty_zero_bin_double_order():
    """Regression for the first stopped verification, even on a machine without ABI 1."""
    with gzip.open(_recorded() / study.RAW, "rt") as stream:
        rec = json.loads(next(stream))
    assert (rec["world"], rec["repeat"], rec["source"]) == ("regular", 0, "standard")
    args = (rec["X"], rec["y"], Config(**rec["config"]))
    edges, decisions = study.replay_case(*args, rec["events"].encode(), rec["trees"])
    pair = {e["bin_id"]: e for e in edges if e["tree"] == 10 and e["state"] == 1
            and e["leaf"] == 1 and e["feature"] == 5}
    a, b = pair[4], pair[5]
    assert (a["n_left"], b["n_left"], a["n_right"], b["n_right"]) == (31, 31, 35, 35)
    assert a["threshold"] == -b["threshold"] == -float(np.float32(1e-35))
    assert a["direct_net"] == b["direct_net"] == 1.2628713054923741
    assert a["actual_net"] == a["recorded_net"] == 1.2628713054923777
    assert b["actual_net"] == b["recorded_net"] == 1.2628713054923759
    winner = next(r for r in decisions if (r["tree"], r["state"], r["policy"]) == (10, 1, "standard"))
    assert (winner["feature"], winner["bin_id"]) == (5, 4)
    # Reverse the priority with a tiny change still well inside 1e-10. This
    # must never be treated as an acceptable near-tie by the verifier.
    prefix = "C,5,35,8.2011418342590332,pass,1.2628713054923759,0,"
    old = prefix + "1.2628713054923759\n"
    assert rec["events"].count(old) == 1
    altered = rec["events"].replace(old, prefix + "1.262871305492378\n")
    with pytest.raises(AssertionError, match="native double order"):
        study.replay_case(*args, altered.encode(), rec["trees"])


def test_055_recorded_arithmetic_audit():
    """These counts describe the archived CPU build, including its shuffle."""
    with (_recorded() / "trace_fits.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    assert sum(int(r["node_order_changes"]) > 0 for r in rows) == 20
    for key, n in dict(scored=78261, positive_nodes=1360, node_order_changes=193,
                       same_partition=193, symmetric_cuts=193, direct_equal=193,
                       queue_positive=1936, queue_order_changes=383, splits=1269,
                       state_order_changes=187, tied_states=457).items():
        assert sum(int(r[key]) for r in rows) == n
    assert max(float(r["max_arithmetic_error"]) for r in rows) == 0.
    assert max(float(r["max_error"]) for r in rows) == 1.4210854715202004e-14
