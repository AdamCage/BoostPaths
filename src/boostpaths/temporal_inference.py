"""Reconstruct selected models, matched pairs and contrasts without retraining."""
from itertools import combinations
from collections import defaultdict

import numpy as np

from . import temporal_core as c


def average(rows):
    if not rows:
        raise ValueError("Empty group")
    return dict(zip(rows[0], np.array([list(r.values()) for r in rows]).mean(axis=0), strict=True))


def minus(a, b):
    return {k:a[k]-b[k] for k in a}


def read(folder, file, index):
    values = {}
    for row in c.table(folder/file):
        key = tuple(row.pop(i) for i in index)
        if key in values:
            raise ValueError(f"Duplicate record {key}")
        values[key] = {k:float(v) for k,v in row.items()}
        if not np.isfinite(list(values[key].values())).all():
            raise ValueError("Nonfinite metrics")
    return values


def panel(stage, folder):
    keys = ("world", "rep", "method", "start")
    scores = read(folder, "metrics.csv.gz", keys+("period",))
    gaps = read(folder, "gaps.csv.gz", keys+("horizon",))
    results = defaultdict(lambda: defaultdict(list))
    for (*idx, horizon), g in gaps.items():
        w, r, m, start = idx
        periods = {k:scores[(*idx,k)] for k in (*c.PERIODS, horizon)}
        rebuilt = c.differences(periods, horizon)
        if g != rebuilt:
            raise ValueError("Gap differs from period data")
        x = periods["train"]
        row = {k:x[k] for k in ("C","A","energy","relative","Cpi","leaves","trees")}
        for label, p in zip((*c.PERIODS,"holdout"), periods.values(), strict=True):
            row[label] = p["loss"]
            for k in ("auc","gini","brier","calibration","slope","rate","predicted","excess","risk","ideal"):
                row[label+"_"+k] = p[k]
        entries = results[(w,int(r),horizon)][m]
        if len(entries) != int(start):
            raise ValueError("Unexpected start order")
        entries.append(dict(**row, **g))
    n = len(c.WORLDS)*c.REPS
    if len(results) != n*len(c.OUTCOMES[stage]):
        raise ValueError("Incomplete panel")
    return results


def stats(stage, records):
    """One vector per independent history. Keep worlds equally represented."""
    rng = np.random.default_rng(stage*1000+1)
    summary = np.zeros(20000)
    worlds = {}
    for w in c.WORLDS:
        a = np.array([v for (u,r), v in sorted(records.items()) if u == w])
        if not len(a):
            raise ValueError("No matching histories in one world")
        summary += a[rng.integers(len(a), size=(20000,len(a)))].mean(axis=1)/len(c.WORLDS)
        worlds[w] = a.mean()
    low, high = np.quantile(summary, [.025,.975])
    return dict(mean=np.mean(list(worlds.values())), low=low, high=high,
                n=len(records), positive=sum(float(v)>0 for v in records.values()), worlds=worlds)


def contrast(stage, data, fields):
    return {k:stats(stage, {key:r[k] for key,r in data.items()}) for k in fields}


def matches(models):
    deltas = []
    count = 0
    for group in models.values():
        pairs = []
        for a,b in combinations(group,2):
            if (abs(a["train"]-b["train"]) <= .006 and
                    abs(a["validation"]-b["validation"]) <= .010 and a["C"] != b["C"]):
                pairs.append(minus(a,b) if a["C"]>b["C"] else minus(b,a))
        if pairs:
            count += len(pairs)
            deltas.append(average(pairs))
    return (average(deltas) if deltas else None), count, len(deltas)


def matched(stage, data):
    effects, rows = {}, []
    comparisons = {}
    for h in c.OUTCOMES[stage]:
        deltas = {}
        for (w,r,k), models in data.items():
            if k != h:
                continue
            delta, n, groups = matches(models)
            if delta is not None:
                rows.append(dict(world=w, rep=r, horizon=h, pairs=n, profiles=groups, **delta))
                deltas[(w,r)] = delta
        effects[h] = deltas
        summary = contrast(stage,deltas,("train","validation","test","holdout","C","A",
                                         "fit","optimism","total","absolute","future","spread",
                                         "excess_change","auc_drop","brier_change"))
        change = {idx:minus(v,effects["h0"][idx]) for idx,v in deltas.items()}
        summary["vs_h0"] = contrast(stage, change, ("future","absolute","spread","auc_drop","excess_change"))
        comparisons[h] = summary
    primary = comparisons["h0"]["optimism"] if stage == 36 else comparisons["x15"]["vs_h0"]["future"]
    counts = [row for row in rows if row["horizon"]=="h0"]
    return dict(primary=primary, contrasts=comparisons, pairs=sum(i["pairs"] for i in counts),
                groups=sum(i["profiles"] for i in counts)), {"pairs.csv":c.csv_bytes(rows)}


def treatments(stage, data):
    methods = (("history","standard"),("history","zero"),("zero","standard")) if stage == 39 else (
        ("one","avg64"),("gaussian","expected"),("one","standard"),("one","zero"),
        ("one","history"),("gaussian","standard"),("one","lightgbm"))
    comparisons = {}
    rows = []
    for a,b in methods:
        results = {}
        for h in c.OUTCOMES[stage]:
            contrasts = {}
            for (w,r,k), models in data.items():
                if k != h:
                    continue
                delta = minus(average(models[a]),average(models[b]))
                contrasts[(w,r)] = delta
                rows.append(dict(world=w, rep=r, horizon=h, first=a, second=b, **delta))
            results[h] = contrast(stage, contrasts, ("spread","absolute","test","holdout","C","A",
                                  "train","validation","optimism","fit","total","future","span",
                                  "worst","auc_drop","excess_change","brier_change","bias_change"))
        comparisons[a+"_minus_"+b] = results
    primary = next(iter(comparisons.values()))["x15"]
    passed = all(primary[k]["high"] < (0 if k in ("spread","absolute") else .002)
                 for k in ("spread","absolute","test","holdout"))
    return dict(primary={k:primary[k] for k in ("spread","absolute","test","holdout")},
                passed=passed, contrasts=comparisons), {"contrasts.csv.gz": c.packed(rows)}


def analyze(stage, folder):
    data = panel(stage, folder)
    if stage in (36,37):
        result, extra = matched(stage, data)
    elif stage == 38:
        from .temporal_meta import prediction
        result, extra = prediction(stage, data)
    else:
        result, extra = treatments(stage, data)
    chosen = []
    grouped = defaultdict(list)
    for (world,r,horizon), models in data.items():
        for method, candidates in models.items():
            if stage <= 38:
                selected = min(range(len(candidates)), key=lambda j:candidates[j]["validation"])
                row = candidates[selected]
            else:
                selected, row = -1, average(candidates)
            chosen.append(dict(world=world, rep=r, horizon=horizon, method=method, selected=selected, **row))
            grouped[(horizon,method)].append(row)
    summary = [dict(horizon=h, method=m, **average(rows)) for (h,m), rows in grouped.items()]
    return {"summary.json":c.encode(result), "means.csv":c.csv_bytes(summary),
            "histories.csv.gz":c.packed(chosen), **extra}
