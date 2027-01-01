"""Audit the published selection, paired tests, aggregation and common designs."""
from copy import deepcopy
from statistics import mean

import pytest

from research.carte258 import ledger as l, tables, verify


def test_rebuild_every_decision():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    lock = l.decisions(doc, trials)
    assert l.encode(lock) == l.LOCK.read_bytes()
    assert len(trials) == 150
    for (task, j, m), row in trials.items():
        minima = []
        for path in row["paths"]:
            loss = min(path["curve"])
            assert path["best"] == loss and path["rounds"] == path["curve"].index(loss)+1
            minima.append(loss)
        assert lock["choices"][task][j][m]["best"] == [minima.index(min(minima))]


def test_broken_prefix_rejected():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    trials[l.keys()[0]]["paths"][0]["rounds"] += 1
    with pytest.raises(ValueError, match="prefix"):
        l.decisions(doc, trials)


def test_paired_contrasts_and_sign_floor():
    rows = verify.rows("by_task.csv")
    losses = {(r["task"], r["method"]): float(r["loss"]) for r in rows if r["rule"] == "mean"}
    for row in verify.rows("paired.csv"):
        if row["rule"] != "mean":
            continue
        d = [losses[t, "loom"]-losses[t, row["rival"]] for t in l.TASKS]
        assert float(row["delta"]) == mean(d)
        assert float(row["low1"]) == mean(sorted(d)[:-1])
        assert float(row["high1"]) == mean(sorted(d)[1:])
        assert float(row["removed"]) == mean(d[1:-1])
        assert float(row["joined"]) == mean(d[1:-1]+[(d[0]+d[-1])/2])
        assert float(row["p"]) >= 2./32
        if row["rival"] in l.LIBS:
            assert float(row["holm3"]) >= 6./32


def test_changed_reference_set_rejected():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    fits = l.read(l.FITS)
    lock = l.decisions(doc, trials)
    broken = deepcopy(fits[l.keys()[1]])
    broken["results"]["mean"]["display"]["design"] = "0"*64
    fits[l.keys()[1]] = broken
    with pytest.raises(ValueError, match="Explanation"):
        list(tables.fold_rows(doc, trials, lock, fits))


def test_published_shift_covers_screen():
    assert verify.shift() == 81
