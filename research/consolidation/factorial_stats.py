"""Descriptive B versus A sensitivity using only the locked geometry and fold scores."""
from __future__ import annotations

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import factorial as f
from . import statistics as stats


def _groups(rows, key):
    return stats._groups(rows, key)


FIELDS = ("trees", "nodes", "splits", "wait_events", "wait_nodes", "resumed", "resumed_share",
          "resumed_visits", "hit_row_trees", "row_mass", "row_depth", "max_depth", "cpu", "loss")


def _aggregate(rows):
    return {k:stats._mean(stats._number(r[k]) for r in rows) for k in FIELDS}


def _summaries(rows):
    tasks = []
    for task, folds in _groups(rows, "task").items():
        members = {r["family"] for r in folds}
        if len(members) != 1:
            raise ValueError("A task cannot belong to multiple families")
        tasks.append(dict(task=task, family=members.pop(), **_aggregate(folds)))
    return {family:_aggregate(items) for family,items in _groups(tasks, "family").items()}


def summaries(folds, ledger):
    """Align A and B including explicit budget failures, preserve every diagnostic pair."""
    journal = {}
    for r in ledger:
        key = (r["task"], int(r["fold"]), r["method"])
        if key in journal:
            raise ValueError("Duplicate diagnostic entry")
        journal[key] = r
    rows = {}
    for item in folds:
        name = item["method"]
        task, fold = item["task"], int(item["fold"])
        receipt = journal.pop((task,fold,name))
        if (receipt["family"] != item["family"] or receipt["sha256"] != item["sha256"]
                or receipt["status"] != item["status"]):
            raise ValueError("Score and ledger do not describe the same prediction")
        loss = float(item["loss"])
        if not np.isfinite(loss) or loss < 0:
            raise ValueError("Invalid loss")
        rows.setdefault((task,fold),{})[name] = dict(
            task=task, fold=fold, family=item["family"], status=item["status"], loss=loss,
            cpu=receipt["cpu"], **{k:v for k,v in receipt["growth"].items() if k != "paths"})
    if journal or not rows or any(set(group) != set(f.EXPECTED) for group in rows.values()):
        raise ValueError("Incomplete diagnostic analysis")
    audit, timing = [], []
    for (task,fold),group in sorted(rows.items()):
        a, b = group["A_nodes"],group["B_nodes"]
        ratio = abs(b["nodes"]-a["nodes"])/max(a["nodes"],b["nodes"])
        audit.append(dict(task=task, fold=fold, family=a["family"], a_nodes=a["nodes"], b_nodes=b["nodes"],
                          a_depth=a["max_depth"], b_depth=b["max_depth"], relative_gap=ratio,
                          close=ratio <= .05 and a["max_depth"] == b["max_depth"],
                          cpu_ok=all(group[k]["status"] == "ok" for k in ("A_cpu", "B_cpu")),
                          delta_nodes=b["loss"]-a["loss"], delta=group["B"]["loss"]-group["A"]["loss"]))
        # Extra descriptive slice after observing runtimes. This is separate
        # from the registered common-budget eligibility comparison.
        u, v = group["A"]["cpu"], group["B"]["cpu"]
        gap = abs(u-v)/max(u,v) if max(u,v) > 0 else np.nan
        timing.append(dict(task=task, fold=fold, family=a["family"], a_cpu=u, b_cpu=v, gap=gap,
                           cpu_close=min(u,v) >= .1 and gap <= .05 and audit[-1]["cpu_ok"]))
    structure = []
    for name in f.EXPECTED:
        observed = [group[name] for group in rows.values()]
        good = [r for r in observed if r["status"]=="ok"]
        families = _summaries(good)
        # No successful-fit architecture is imputed to a fallback prediction.
        structure.append(dict(method=name, families=len(families), folds=len(good),
                              failures=len(observed)-len(good),
                              defined_share=sum(r["resumed_share"] is not None for r in good),
                              **_aggregate(list(families.values()))))
    sensitivity, extra = [], []
    for suffix, subset in [("", "all"),("_nodes", "all"),("_nodes", "close"),
                           ("_cpu", "all"),("_cpu", "cpu_ok"),("", "cpu_close")]:
        target = timing if subset=="cpu_close" else audit
        selected = [rows[a["task"],a["fold"]] for a in target if subset=="all" or a[subset]]
        a, b = "A"+suffix, "B"+suffix
        left,right = [_summaries([r[k] for r in selected]) for k in (a,b)]
        names = sorted(left)
        if names != sorted(right):
            raise ValueError("Non-paired analysis")
        n = len(names)
        d = np.array([right[k]["loss"]-left[k]["loss"] for k in names])
        if n>1:
            with threadpool_limits(limits=1):
                lo,hi = np.quantile(stats._frequency_matrix(n) @ d,[.025,.975])
        else:
            lo,hi = np.nan,np.nan
        output = extra if subset=="cpu_close" else sensitivity
        output.append(dict(contrast=b+"-"+a, subset=subset, families=n,
                                tasks=len({r[a]["task"] for r in selected}), folds=len(selected),
                                failed_a=sum(r[a]["status"]!="ok" for r in selected),
                                failed_b=sum(r[b]["status"]!="ok" for r in selected),
                                mean=d.mean() if n else np.nan, median=np.median(d) if n else np.nan,
                                low=lo, high=hi, **stats._signs(d),
                                **(stats._sensitivity(d,names) if n else {})))
    return dict(node_audit=audit, growth=structure, ba_sensitivity=sensitivity,
                cpu_audit=timing, cpu_sensitivity_posthoc=extra)


def main():
    directory = f.OUT / "factorial"
    f.verify(files=False)
    with (directory/"folds.csv").open(encoding="utf-8-sig",newline="") as stream:
        folds = list(csv.DictReader(stream))
    ledger = [json.loads(line) for line in f.LEDGER.read_bytes().splitlines()]
    for table, rows in summaries(folds, ledger).items():
        stats._write(directory, table+".csv", rows, "D")
        print(table, len(rows))


if __name__ == "__main__":
    main()
