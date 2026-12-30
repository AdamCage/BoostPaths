"""Post hoc scenario integrity. No estimators are trained by these tests."""
import json
import sys

from research.sensitivity153 import run as s
import numpy as np
import pandas as pd
import pytest


HEADER = b"municipality,year,expenditures,revenues,grants\n"


def test_decimal_labels_use_next_calendar_year_with_original_index():
    raw = (HEADER + b"A,1980,0.0158357,0.011933,0.0039027\n"
           b"B,1980,0.0210087,0.0161303,0.0048784\n"
           b"A,1979,10,1,1\nB,1979,20,1,2\nA,1982,3,1,1\nA,1983,4,0,1\n")
    assert 0.0158357 > 0.011933+0.0039027
    assert 0.0210087 > 0.0161303+0.0048784
    assert s.exact_labels(raw) == {2: 0, 3: 0, 4: 1}


@pytest.mark.parametrize("data", [b"A,1979,1,2,3\nA,1979,4,5,6\n", b"A,1979,NaN,2,3\n"])
def test_reject_ambiguous_source(data):
    with pytest.raises(ValueError):
        s.exact_labels(HEADER+data)


def test_reject_wrong_correction():
    ids = np.arange(2120)
    exact = {int(i): int(i < 876) for i in ids}
    old = np.array(list(exact.values()), dtype=np.int8)
    old[list(s.CHANGED)] = 1
    ok = s.compare_labels(ids, old, exact)
    assert ok.sum() == 876 and old.sum() == 878
    with pytest.raises(ValueError, match="Unexpected decimal"):
        s.compare_labels(ids, ok, exact)
    with pytest.raises(ValueError, match="row IDs"):
        s.compare_labels(ids[:-1], old[:-1], exact)


def test_replacement_is_local_and_checked():
    tasks = ["demo", s.TASK, "more"]
    original = [dict(task=t, outer=o, seed=j, model=m, value=0)
                for t, o, j, m in s.bench.keys(dict(tasks=tasks))]
    changed = [dict(r, value=1) for r in original if r["task"] == s.TASK]
    new = s.replace_task(original, changed, tasks)
    assert len(changed) == 24 and sum(r["value"] for r in new) == 24
    assert not any(r["value"] for r in original)
    assert all((a is b) == (a["task"] != s.TASK) for a, b in zip(original, new, strict=True))
    for bad in (changed[1:], changed[::-1], changed+[changed[0]]):
        with pytest.raises(ValueError, match="Incomplete"):
            s.replace_task(original, bad, tasks)


def test_freeze_is_exclusive(monkeypatch, tmp_path):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sensitivity153", "--freeze"])
    (tmp_path/s.PROTOCOL).write_bytes(b"locked")
    with pytest.raises(FileExistsError):
        s.main()
    assert (tmp_path/s.PROTOCOL).read_bytes() == b"locked"


@pytest.mark.skipif(not (s.ROOT/s.CHECKS).exists(), reason="Requires completed 153 archive")
def test_both_label_versions_and_all_comparisons():
    p = json.loads((s.ROOT/s.PROTOCOL).read_bytes())
    assert s.hashes() == json.loads((s.ROOT/s.CHECKS).read_bytes())
    assert p["parent"] == s.bench.checksums()
    assert p["corrected_source_indices"] == [909, 1765]
    assert p["excluded"] == list(s.OMIT) and len(set(p["excluded"])) == 16
    assert [r["test_changes"] for r in p["labels"].values()] == [0, 0, 1]
    for outer, change in p["labels"].items():
        assert change["before"] != change["after"]
        assert change["train_changes"] + change["test_changes"] == 2
        assert change["split_changes"] == 0
        assert change["rows_hash"] == p["splits"][s.TASK][outer]["rows_hash"]
    for name, count in (("predictive", 3), ("effects", 9), ("decision", 1)):
        table = pd.read_csv(s.ROOT/f"{name}.csv")
        for case, n in (("original", 34), ("decimal", 34), ("restricted", 18)):
            part = table.loc[table.scenario == case]
            assert len(part) == count and part.tasks.eq(n).all()
            if name == "decision":
                assert part.complete.all()
            elif name == "effects":
                assert not part.duplicated(["rival", "metric"]).any()
                assert part.passed.eq(part.upper < .03).all()
            else:
                assert part.passed.eq((part.high < 0) & (part.loo_high < 0)).all()
        expected = pd.read_csv(s.bench.ROOT/f"{name}.csv")
        pd.testing.assert_frame_equal(table[table.scenario == "original"].drop(columns="scenario"),
                                      expected)
