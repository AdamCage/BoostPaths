"""Prespecified controls for 243/245, 248 and 252. Scores only, no label access."""

from __future__ import annotations

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import statistics as stats
from . import tree_controls as tc

CONTRASTS = (
    ("jump245", "axis243"), ("local248", "shared248"),
    ("local248_nodes", "shared248_nodes"), ("local248_cpu", "shared248_cpu"),
    ("free252", "shared248"), ("prior252", "free252"),
    ("prior_fixed", "free252"), ("prior252", "prior_fixed"),
)
GEOMETRY = ("rounds", "splits", "max_depth", "magnitude", "cpu_raw", "cpu", "wall_raw", "wall")


def matching(models, measure):
    shared, local = (models[a+"_"+measure] for a in tc.PAIR)
    if shared["target"] != local["target"]:
        raise ValueError("Inconsistent target")
    a, b = shared["actual"], local["actual"]
    ratio = abs(b-a)/max(a, b) if max(a, b) else np.nan
    reliable = measure != "cpu" or min(models[k]["profile"]["total_cpu"] for k in tc.PAIR) >= .1
    close = (shared["target"] > 0 and shared["max_depth"] == local["max_depth"]
             and reliable and ratio <= .05)
    return dict(metric=measure, target=shared["target"], shared=a, local=b, gap=ratio,
                shared_depth=shared["max_depth"], local_depth=local["max_depth"],
                shared_splits=shared["splits"], local_splits=local["splits"],
                shared_rounds=shared["rounds"], local_rounds=local["rounds"],
                shared_fit_cpu=shared["cpu_raw"], local_fit_cpu=local["cpu_raw"],
                reliable=reliable, close=close)


def _families(rows, fields):
    tasks = []
    for _, folds in stats._groups(rows, "task").items():
        if len({r["family"] for r in folds}) != 1:
            raise ValueError("Inconsistent task family")
        tasks.append(dict(family=folds[0]["family"], **stats._aggregate(folds, fields)))
    return {f: stats._aggregate(values, fields) for f, values in stats._groups(tasks, "family").items()}


def _sensitivity(data, candidate, reference, suffix, subset):
    family = _families(data, ("delta", "diff_splits", "diff_cpu"))
    keys = sorted(family)
    d = np.array([family[k]["delta"] for k in keys])
    lo, hi = np.nan, np.nan
    if len(d) > 1:
        with threadpool_limits(limits=1):
            lo, hi = np.quantile(stats._frequency_matrix(len(d)) @ d, [.025, .975])
    return dict(candidate=candidate, reference=reference, suffix=suffix, subset=subset,
                families=len(d), tasks=len({r["task"] for r in data}), folds=len(data),
                mean=d.mean() if len(d) else np.nan, median=np.median(d) if len(d) else np.nan,
                low=lo, high=hi, **stats._signs(d),
                diff_splits=stats._mean(r["diff_splits"] for r in family.values()),
                diff_cpu=stats._mean(r["diff_cpu"] for r in family.values()),
                failure_pairs=sum(r["failure"] for r in data),
                **(stats._sensitivity(d, keys) if len(d) else {}))


def summaries(folds, records, ledger):
    pending = {(r["task"], int(r["fold"]), r["method"]): r for r in ledger}
    if not pending or len(pending) != len(ledger):
        raise ValueError("Missing or repeated tree receipt")
    groups = {}
    for score in folds:
        key = (score["task"], int(score["fold"]), score["method"])
        source = pending.pop(key)
        if any(source[k] != score[k] for k in ("family", "status", "sha256")):
            raise ValueError("Score and receipt mismatch")
        if not (0 <= float(score["loss"]) < np.inf):
            raise ValueError("Invalid loss")
        groups.setdefault(key[:2], {})[key[-1]] = dict(source, loss=float(score["loss"]))
    if pending or len(groups) != len(records):
        raise ValueError("Incomplete scores")
    matches, identity, pairs, geometry = [], [], [], []
    paired = []
    for record in records:
        row = {k: record[k] for k in ("task", "family", "fold")}
        group = groups.pop((row["task"], row["fold"]))
        models = record["models"]
        if any(r["entry"] != record["sha256"] or r["family"] != row["family"]
               for r in group.values()):
            raise ValueError("Models and receipts disagree")
        close = {}
        for metric in ("nodes", "cpu"):
            m = matching(models, metric)
            matches.append(dict(row, **m))
            close[metric] = m["close"]
        for a, b in (("free252", "shared248"), ("jump245", "local248"),
                     ("prior_fixed", "free252"), ("prior252", "prior_fixed")):
            identity.append(dict(row, candidate=a, reference=b,
                                 same_rules=models[a]["rule_hash"] == models[b]["rule_hash"],
                                 same_raw=group[a+"_raw"]["sha256"] == group[b+"_raw"]["sha256"],
                                 same_cal=group[a+"_cal"]["sha256"] == group[b+"_cal"]["sha256"]))
        paired.append((row, group, models, close))
    for arm in tc.ARMS:
        members = [dict(row, **models[arm]) for row, _, models, _ in paired]
        summaries = _families(members, GEOMETRY)
        geometry.append(dict(method=arm, families=len(summaries), folds=len(members),
                             **stats._aggregate(summaries.values(), GEOMETRY)))
    for candidate, reference in CONTRASTS:
        metric = candidate.rsplit("_", 1)[-1]
        for suffix in tc.SUFFIXES:
            data = []
            for row, group, models, close in paired:
                a, b = group[candidate+"_"+suffix], group[reference+"_"+suffix]
                data.append(dict(row, delta=a["loss"]-b["loss"], diff_cpu=a["cpu"]-b["cpu"],
                                 diff_splits=models[candidate]["splits"]-models[reference]["splits"],
                                 failure=a["status"] != "ok" or b["status"] != "ok",
                                 close=close.get(metric, False)))
            pairs.append(_sensitivity(data, candidate, reference, suffix, "all"))
            if metric in {"cpu", "nodes"}:
                pairs.append(_sensitivity([x for x in data if x["close"]], candidate,
                                          reference, suffix, "close"))
    return dict(matching=matches, identity=identity, geometry=geometry, controls=pairs)


def main():
    directory = tc.OUT / "tree_controls"
    tc.verify()
    with (directory/"folds.csv").open(encoding="utf-8-sig", newline="") as stream:
        folds = list(csv.DictReader(stream))
    ledger = [json.loads(line) for line in tc.LEDGER.read_bytes().splitlines()]
    records = json.loads(tc.LOCK.read_bytes())["records"]
    for table, rows in summaries(folds, records, ledger).items():
        stats._write(directory, table+".csv", rows, "D")
        print(table, len(rows))


if __name__ == "__main__":
    main()
