"""Audit training, ablation identities and weighted validation without external data."""
from math import isclose

from research.cohort264 import ledger as l, native_checks
from research.cohort264.ledger import require
from research.external263 import checks as old

PROTOCOL = "21c760ef2730d44e232f380c1ca9cd464e5953bba2e8c812f3a989c8786f6c01"


def same_fit(fit, parent):
    for k in ("training", "fold", "dictionary", "outputs", "deployed"):
        require(fit[k] == parent[k], "WeaveBoost deployment drift "+k)
    for h, prev in zip(fit["halves"], parent["halves"], strict=True):
        require({k: v for k, v in h.items() if k != "weight_hashes"} == prev, "Validation drift")
    for tree, prev in zip(fit["structure"], parent["structure"], strict=True):
        require(all(tree["parent_levels" if k == "levels" else k] == v for k, v in prev.items()),
                "WeaveBoost growth drift")


def factor(tree, info, task, method):
    n, changed = tree["nodes"], tree["reduced"]
    low, total, raw, adjusted = (tree[k] for k in ("minimum", "amount", "raw", "adjusted"))
    require(0 <= changed <= n and 0. < low <= 1. and low*n <= total+1.e-7 and total <= n
            and 0. <= adjusted <= raw < float("inf") and (n == 0) == (raw == 0.)
            and len(tree["parent_levels"]) == 64, "Invalid information factors")
    if n == 0:
        require(low == 1. and total == 0., "Empty path")
        return
    ratio = info["units"][0]/info["n"][0] if task in l.ACTIVE else 1.
    if method != "row_local":
        require(low >= ratio-1.e-8, "Cauchy lower bound")
    if method in ("replica", "balanced") or task not in l.ACTIVE:
        require(total == n and low == 1. and changed == 0 and adjusted == raw, "Unadjusted path")
    if method == "global":
        require(low == ratio and isclose(total, n*ratio) and changed == n and isclose(adjusted, raw*ratio),
                "Global information")


def fits():
    require(l.hash_file(l.PLAN) == PROTOCOL, "Changed protocol")
    doc = l.locked()
    rows, parent = l.read(l.FIT), l.read(l.prev.FIT)
    meta = doc["meta"]
    require(list(rows) == l.keys(meta), "Incomplete fits")
    for key, row in rows.items():
        t, j, m = key
        fit, baseline = row["fit"], parent[t, j, "weave"]["fit"]
        info, grid = meta[t][j], doc["grid"][t][str(j)][m]
        variable = t in l.VARIABLE and m not in ("replica", "row_local")
        reference = rows if variable else parent
        native = reference[t, j, "catboost"]["fit"]
        require(fit["fold"] == baseline["fold"] and row["cpu"] >= 0, "Group assignment")
        if m in l.LIBS:
            native_checks.validate(key, fit, grid, info)
            traces = fit["traces"]
        else:
            old.paths(fit, info, native)
            require(fit["training"] == baseline["training"] and fit["dictionary"] == baseline["dictionary"]
                    and all(fit["outputs"][mode]["tables"] == baseline["outputs"][mode]["tables"]
                            for mode in old.FAMILY), "Match table drift")
            for tree, params in zip(fit["structure"], grid, strict=True):
                old.growth(tree, params)
                factor(tree, info, t, m)
            if t not in l.ACTIVE or m == "replica":
                same_fit(fit, baseline)
            traces = fit["halves"]
        for i, (tr, ref) in enumerate(zip(traces, native["traces"], strict=True)):
            require(all(tr[k] == ref[k] for k in ("stop", "calibrate", "groups")), "Validation role")
            weights = tr["weight_hashes"]
            require(weights["calibrate"] == traces[1-i]["weight_hashes"]["stop"]
                    and weights["train"] == traces[1-i]["weight_hashes"]["train"]
                    and all(len(h) == 64 for h in weights.values()), "Half weight mismatch")
            if variable:
                require(weights == ref["weight_hashes"], "Unmatched library weights")
            if m in l.LIBS:
                require(tr["effective"] == ref["effective"], "Effective group size")
            else:
                peer = "cohort" if m != "row_local" and m != "replica" else "replica"
                require(weights == rows[t, j, peer]["fit"]["halves"][i]["weight_hashes"], "Control weights")
    return doc, rows
