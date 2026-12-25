"""Confirm path effects and summaries straight from released per-calendar means."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path("results/053")


def read(name):
    with open(ROOT / (name + ".csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_calendar_gates_and_psi_groups():
    data = {(r["source"], int(r["window"]), r["n"], r["mode"], r["method"]): r
            for r in read("windows")}
    psi = {int(r["window"]): float(r["psi_mean"]) for r in read("drift")
           if r["source"] == "sba" and r["period"] == "holdout"}
    ranking = sorted(psi, key=lambda w: (psi[w], w))
    groups = {"sba": range(14), "prosper": range(2), "low": ranking[:7], "high": ranking[7:]}
    all_rows = read("effects") + read("by_drift")
    main = {}
    assert {(r["source"], r["n"], r["mode"]) for r in all_rows} == set(product(
        groups, ("1000", "3000", "5000", "10000"), ("fixed", "selected")))
    for r in all_rows:
        name = r["source"]
        source = "prosper" if name == "prosper" else "sba"
        keys = [(source, w, r["n"], r["mode"]) for w in groups[name]]
        if name in ("high", "low"):
            np.testing.assert_allclose(float(r["psi_mean"]), mean(psi[w] for w in groups[name]))
        for metric in ("S", "D", "holdout_loss", "holdout_auc", "holdout_C", "future",
                       "auc_gap", "S_vs_zero", "S_vs_shuffle"):
            field, _, method = metric.partition("_vs_")
            values = [float(data[key + ("path",)][field]) -
                      float(data[key + (method or "lightgbm",)][field]) for key in keys]
            np.testing.assert_allclose(float(r[metric]), mean(values), rtol=0, atol=1e-12)
            if metric + "_wins" in r:
                assert int(r[metric + "_wins"]) == sum((v > 0 if field == "holdout_auc" else v < 0)
                                                       for v in values)
        if name == source and r["n"] == "1000" and r["mode"] == "fixed":
            main[name] = (float(r["S"]) < 0 and float(r["D"]) <= 0 and
                          float(r["holdout_loss"]) <= .001 and float(r["holdout_auc"]) >= -.005)
    summary = json.loads((ROOT / "summary.json").read_bytes())
    assert main == {s: v["stable"] for s, v in summary["checks"].items()}
    assert summary["stable"] == all(main.values())
    assert main == {"sba": True, "prosper": False}
