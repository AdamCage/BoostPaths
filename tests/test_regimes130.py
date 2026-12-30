"""Use the archived CompactBoostSix records as both sides of a negative control."""
import gzip
import json
import sys

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("numba")
from research.regimes130 import run


@pytest.fixture(scope="module")
def archive():
    history = run.history()
    initial = run.match.first_rows(run.match.locked(False)[-1])
    fits = {}
    for panel, source in ((100, run.match), (118, run.audit)):
        with gzip.open(source.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
            data = list(map(json.loads, file))
        for r in data + (initial if panel == 100 else []):
            if r["model"] != "compact_six":
                continue
            seed = run.match.SEEDS[int(r["seed"] % 100 == 14)]
            e = dict(r["explain"], seed=seed, method="tail")
            fits[panel, r["task"], r["seed"]] = dict(r, explain=e)
    rows = []
    for key, ref in history[1].items():
        panel, task, seed = key
        dummy = dict(raw_hash="d"*64, rounds=[1]*6, evaluated=[10]*6, weights=[1/6]*6, explain=None)
        rows.append(dict(fits.get(key, dummy), **ref, panel=panel, task=task, seed=seed))
    return rows, history


def test_pooled_zero_differences(archive):
    rows, history = archive
    data = run.tables(reversed(rows), *history)
    assert [len(data[k]) for k in run.TABLES] == [250, 15, 36, 200]
    effects = data["effects"]
    assert set(effects.tasks) == {26, 21, 47}
    pairs = effects[effects.competitor == "compact_six"]
    assert len(pairs) == 9 and pairs.family_pass.all()
    np.testing.assert_array_equal(pairs[["harm", "upper", "better", "worse"]], 0.)
    assert len(effects[effects.family == "libraries"]) == 27


@pytest.mark.parametrize("field", ["split_hash", "groups_hash", "data_hash", "raw_hash", "explain"])
def test_fourth_slot(archive, field):
    rows, history = archive
    row = next(r for r in rows if r["seed"] == 118014)
    invalid = dict(row, **{field: None if field == "explain" else "0"*64})
    with pytest.raises(ValueError, match="Unpaired|Different explanation"):
        run.tables([invalid if entry is row else entry for entry in rows], *history)


def test_missing_or_duplicate(archive):
    rows, history = archive
    with pytest.raises(ValueError, match="duplicate"):
        run.tables([rows[0], *rows], *history)
    with pytest.raises(ValueError, match="Missing"):
        run.tables(rows[:-1], *history)


def test_cli(archive, tmp_path, monkeypatch):
    rows, history = archive
    monkeypatch.setattr(run, "history", lambda: history)
    monkeypatch.setattr(run, "ROOT", tmp_path/"130")
    monkeypatch.setattr(run, "PRIOR", tmp_path/"129")
    run.PRIOR.mkdir()
    (run.PRIOR/"protocol.json").write_bytes(b"{}")
    journal = run.PRIOR/"runs.jsonl"
    journal.write_bytes(b"".join(map(run.encode, rows)))
    for args in (["--freeze"], ["--build"], ["--replay"], []):
        monkeypatch.setattr(sys, "argv", ["test", *args])
        run.main()
    journal.write_bytes(b"")
    with pytest.raises(ValueError, match="Changed results"):
        run.main()
