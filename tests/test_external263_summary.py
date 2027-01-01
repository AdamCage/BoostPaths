"""Cross-check study 263 aggregation, unit counts and source sensitivity."""
from itertools import combinations
from math import comb
from statistics import mean

import pytest

from research.external263 import ledger as l, checks, tables


def test_frozen_sources_and_prior_settings():
    doc = l.plan()
    checks.source(doc)
    assert len(l.keys(doc["meta"])) == 105
    for task, folds in doc["grid"].items():
        for settings in folds:
            assert settings["weave"] == doc["grid"]["ttc"][0]["weave"]
            assert settings["strand"] == doc["grid"]["ttc"][0]["strand"]
            for i, leaf in enumerate(settings["lightgbm"]):
                assert leaf["seed"] == 257011+i and leaf["num_threads"] == 1
            assert [v["kappa"] for v in settings["weave"]] == [.45, .45, 0., 0., 0., 0.]
            assert all(v["min_leaf"] == 3 for v in settings["weave"]+settings["strand"])


def test_unit_and_fold_means_are_distinct():
    records = []
    for model in l.METHODS:
        for index, n in enumerate((2, 1, 7)):
            base = .1*(index+1)
            records.append(dict(task="musk", method=model, rows=100, units=n, pooled_loss=base,
                           **dict.fromkeys((*tables.QUALITY, *tables.ROWS, *tables.ATTR), base),
                           equal_block_loss="", series9="", series10=""))
    out = tables.by_task({"musk": [0, 1, 2]}, records)["musk", "weave"]
    assert out["units"] == 10 and out["rows"] == 300
    for key in ("loss", "brier", "auc", "pooled_loss"):
        assert out[key] == pytest.approx(.25)
    for key in (*tables.ROWS, *tables.ATTR):
        assert out[key] == pytest.approx(.2)


def test_linked_toronto_and_exact_sign_probabilities():
    meta = l.plan()["meta"]
    diffs = dict(ttc=.07, shelter=-.01, gas=-.003, mice=-.029, parkinson=-.004,
                 icu=-.003, musk=-.016, circor=-.014, trans=-.033)
    stats = {}
    for task in meta:
        for method in l.METHODS:
            value = .4
            if method == "catboost":
                value -= diffs[task]
            if method in ("xgboost", "lightgbm"):
                value += .1
            stats[task, method] = dict.fromkeys((*tables.QUALITY, *tables.ROWS, *tables.ATTR), value)
    _, pairs = tables.comparisons(meta, stats)
    common = [v for v in pairs if v["metric"] == "loss"]
    for panel, deltas in [("all", list(diffs.values())),
                          ("toronto_once", list(diffs.values())[2:]+[.03])]:
        row, = [r for r in common if r["rival"] == "catboost" and r["panel"] == panel]
        n = len(deltas)
        assert row["delta"] == pytest.approx(mean(deltas))
        assert row["wins"] == n-1 and row["losses"] == 1
        assert row["p"] == 2*(comb(n, 1)+1)/2**n
        for k in (1, 2):
            removed = list(map(mean, combinations(deltas, n-k)))
            assert row[f"low{k}"] == pytest.approx(min(removed))
            assert row[f"high{k}"] == pytest.approx(max(removed))
        assert row["holm3"] == (.0390625 if panel == "all" else "")
    assert sorted(v["holm3"] for v in common if v["panel"] == "all" and v["rival"] in l.LIBS
                  ) == [3/256, 3/256, .0390625]


def test_gate_on_zero_degenerate_contrasts_and_losses():
    info = dict(n=[12, 8, 10], units=[10, 5, 6])
    values = dict(loss=.2, brier=.15, auc=.7, row_loss=.4, row_brier=.3, row_auc=.6, rows=10,
                  units=6, digest="1"*64, pooled_loss=.2)
    assert tables.fold_metrics("musk", 0, "test", info, values)["row_loss"] == .4
    for patch in (dict(units=10), dict(pooled_loss=.21), dict(auc=float("nan")), dict(row_brier=2)):
        with pytest.raises(ValueError):
            tables.fold_metrics("musk", 0, "test", info, dict(values, **patch))
    with pytest.raises(ValueError):
        tables.fold_metrics("gas", 0, "test", info, dict(values, units=10))
