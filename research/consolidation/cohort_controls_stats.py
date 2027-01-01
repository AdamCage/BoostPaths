"""Prespecified 264 contrasts on row-weighted and unit-weighted fold summaries."""
from __future__ import annotations

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import cohort_controls as c
from . import statistics as stats


# Only contrasts whose intervention changes the model can contribute a vote.
# +1 is the candidate and -1 the paired reference, in loss units.
CONTRASTS = [
    ("balanced-weave", True, {"balanced": 1, "weave": -1}),
    ("cohort-row_local", True, {"cohort": 1, "row_local": -1}),
    ("cohort-balanced", False, {"cohort": 1, "balanced": -1}),
    ("cohort-global", False, {"cohort": 1, "global": -1}),
    ("row_local-weave", False, {"row_local": 1, "weave": -1}),
    ("weights*local", True, {"cohort": 1, "balanced": -1, "row_local": -1, "weave": 1}),
    ("cohort-weave", False, {"cohort": 1, "weave": -1}),
]
for rival in c.adapters.RIVALS:
    a, b = rival+"_balanced", rival+"_row"
    CONTRASTS.extend([(a+"-"+b, True, {a: 1, b: -1}),
                      ("cohort-"+a, False, {"cohort": 1, a: -1}),
                      ("weave-"+b, False, {"weave": 1, b: -1})])


def contrasts(tasks):
    pairs, detail = [], []
    for metric in ("loss", "unit_loss"):
        for name, changes_only, coeff in CONTRASTS:
            names, delta = [], []
            for source, members in sorted(tasks.items()):
                eligible = not (changes_only and members["weave"]["uniform"])
                value = sum(sign*members[k][metric] for k, sign in coeff.items())
                if not eligible and abs(value) > stats.TIE:
                    raise ValueError(("Supposed identity differs", source, metric, name, value))
                if eligible:
                    names.append(source)
                    delta.append(value)
                detail.append(dict(metric=metric, contrast=name, family=source,
                                   identity=not eligible, delta=value))
            d = np.asarray(delta)
            if not len(d):
                raise ValueError("No informative families")
            lo, hi = np.nan, np.nan
            if len(d) > 1:
                with threadpool_limits(limits=1):
                    lo, hi = np.quantile(stats._frequency_matrix(len(d)) @ d, [.025, .975])
            pairs.append(dict(metric=metric, contrast=name, families=len(names),
                              excluded=len(tasks)-len(names), mean=d.mean(), median=np.median(d),
                              low=lo, high=hi, **stats._signs(d), **stats._sensitivity(d, names)))
    return pairs, detail


def summaries(folds, records, ledger):
    pending = {(r["task"], int(r["fold"]), r["method"]): r for r in ledger}
    if not pending or len(pending) != len(ledger):
        raise ValueError("No unique cohort receipts")
    groups = {}
    for score in folds:
        key = (score["task"], int(score["fold"]), score["method"])
        source = pending.pop(key)
        if any(source[k] != score[k] for k in ("family", "status", "sha256")):
            raise ValueError("Score and receipt mismatch")
        if not all(0 <= float(score[k]) < np.inf for k in ("loss", "unit_loss")):
            raise ValueError("Invalid loss")
        groups.setdefault(key[:2], {})[key[-1]] = dict(source, loss=float(score["loss"]),
                                                       unit_loss=float(score["unit_loss"]))
    if pending:
        raise ValueError("Incomplete scores")
    prices, sizes, test, geometry = [], [], [], []
    for info in records:
        meta = {k: info[k] for k in ("task", "family", "fold")}
        prices.append(dict(meta, repeated=info["repeated"], full_cpu=info["full_cpu"]))
        if not info["repeated"]:
            check = info["identity"]
            test.append(dict(meta, temporal=check["temporal"], path_parity=check["identical"],
                             ensemble_parity=check.get("ensemble"), train=check["train"],
                             stop=check["stop"]))
            continue
        scores = groups.pop((meta["task"], meta["fold"]))
        if (set(scores) != set(c.ARMS) or not info["replica"]
                or any(r["entry"] != info["sha256"] or r["family"] != meta["family"]
                       for r in scores.values())):
            raise ValueError("Cohort decisions and scores disagree")
        if info["uniform"]:
            c.require_equal({k: scores[k]["sha256"] for k in scores})
        for method, row in info["models"].items():
            score = scores[method]
            sizes.append(dict(meta, method=method, uniform=info["uniform"], trees=row["trees"],
                              **{k: score[k] for k in ("loss", "unit_loss", "cpu", "wall", "p95", "rss")}))
            if method in c.MODES:
                geometry.append(dict(meta, method=method, **{k: row[k] for k in
                                     ("splits", "reduced", "factor_sum", "curvature", "adjusted")}))
    if groups:
        raise ValueError("Unexpected external predictions on singleton tasks")
    fields = ("trees", "loss", "unit_loss", "cpu", "wall", "p95", "rss")
    tasks, factors = {}, []
    for family, members in stats._groups(sizes, "family").items():
        if len({r["task"] for r in members}) != 1 or len({r["uniform"] for r in members}) != 1:
            raise ValueError("Repeated-unit panel must have one stable task per family")
        tasks[family] = {}
        for arm, rows in stats._groups(members, "method").items():
            tasks[family][arm] = dict(family=family, method=arm, folds=len(rows),
                                      uniform=rows[0]["uniform"], **stats._aggregate(rows, fields))
    for family, members in stats._groups(geometry, "family").items():
        for arm, rows in stats._groups(members, "method").items():
            total = {k: sum(r[k] for r in rows) for k in
                     ("splits", "reduced", "factor_sum", "curvature", "adjusted")}
            n = total["splits"]
            factors.append(dict(family=family, method=arm, **total,
                                share_reduced=total["reduced"]/n if n else np.nan,
                                mean_factor=total["factor_sum"]/n if n else np.nan,
                                retained=total["adjusted"]/total["curvature"]
                                if total["curvature"] else np.nan))
    pairs, detail = contrasts(tasks)
    return dict(control_sources=[r for values in tasks.values() for r in values.values()],
                contrast_sources=detail, controls=pairs, curvature=factors, identity=test, checks_cpu=prices)


def main():
    directory = c.OUT / "cohort_controls"
    c.verify()
    with (directory/"folds.csv").open(encoding="utf-8-sig", newline="") as stream:
        folds = list(csv.DictReader(stream))
    ledger = [json.loads(line) for line in c.LEDGER.read_bytes().splitlines()]
    records = json.loads(c.LOCK.read_bytes())["records"]
    for table, rows in summaries(folds, records, ledger).items():
        stats._write(directory, table+".csv", rows, "D")
        print(table, len(rows))


if __name__ == "__main__":
    main()
