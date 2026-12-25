"""Paired effects, calendar-balanced summaries and preregistered gates."""
from collections import defaultdict
import numpy as np

from . import temporal_core as c

KEY = ("source", "horizon", "n", "mode", "method")
METRICS = ("S", "D", "holdout_loss", "holdout_auc", "holdout_C")
CONTRASTS = (*METRICS, "S_vs_zero", "S_vs_shuffle", "S_1k_minus_10k")


def means(rows, keys):
    fields = [k for k in rows[0] if k not in (*KEY, "window", "repeat")]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append([float(r[k]) for k in fields])
    return [{**dict(zip(keys, key, strict=True)),
             **dict(zip(fields, np.mean(block, axis=0), strict=True))}
            for key, block in groups.items()]


def paired(rows):
    data = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("source", "window", "horizon", "n", "mode"))
        if r["method"] in data[key]:
            raise ValueError(f"Duplicate row for {key}")
        data[key][r["method"]] = r
    result = []
    for (source, window, h, n, mode), methods in data.items():
        path, base = methods["path"], methods["lightgbm"]
        delta = {k: float(path[k]) - float(base[k])
                 for k in (*METRICS, "train_loss", "validation_loss", "test_loss", "auc_gap",
                           "auc_sd", "holdout_brier", "future")}
        for ctrl in ("zero", "shuffle", "weak", "l2"):
            delta["S_vs_" + ctrl] = float(path["S"]) - float(methods[ctrl]["S"])
        result.append(dict(source=source, window=window, horizon=h, n=n, mode=mode, **delta))
    return result


def pooled_pairs(pairs):
    groups = defaultdict(list)
    for r in pairs:
        groups[r["source"], r["horizon"], r["n"], r["mode"]].append(r)
    result = []
    for (src, h, n, mode), records in groups.items():
        values = {k: np.mean([r[k] for r in records]) for k in records[0]
                  if k not in (*KEY, "window")}
        wins = {k + "_wins": sum(sign * r[k] < 0 for r in records)
                for k, sign in zip(METRICS, (1, 1, 1, -1, 1), strict=True)}
        result.append(dict(source=src, horizon=h, n=n, mode=mode,
                           units=len(records), **values, **wins))
    return result


def select_primary(pairs):
    return [p for p in pairs if p["mode"] == "fixed" and p["n"] == "1000"
            and p["horizon"] in ("shift", "real")]


def intervals(pairs):
    from .penalty_trials import REPS
    rng = np.random.default_rng(520051)
    lookup = {(r["source"], int(r["window"]), int(r["n"])): r
              for r in pairs if r["mode"] == "fixed" and r["horizon"] == "shift"}
    draws, values = [], []
    for src in c.WORLDS:
        a = [lookup[src, i, 1000] for i in range(REPS)]
        delta = np.asarray([[r[k] for k in CONTRASTS[:-1]] +
                            [r["S"] - lookup[src, i, 10000]["S"]]
                            for i, r in enumerate(a)])
        idx = rng.integers(REPS, size=(20000, REPS))
        counts = np.zeros((len(idx), REPS))
        np.add.at(counts, (np.arange(len(idx))[:, None], idx), 1)
        draws.append(counts @ delta / REPS)
        values.append(delta.mean(axis=0))
    tail = .05 / (2 * len(CONTRASTS))
    lower, upper = np.quantile(np.mean(draws, axis=0), [tail, 1-tail], axis=0)
    return [dict(contrast=k, delta=point, lower=lo, upper=hi)
            for k, point, lo, hi in zip(CONTRASTS, np.mean(values, axis=0), lower, upper, strict=True)]


def gates(worst):
    gates = dict(spread=bool(worst["S"] < 0), future=bool(worst["D"] <= 0),
                 loss=bool(worst["holdout_loss"] <= .001), auc=bool(worst["holdout_auc"] >= -.005),
                 zero=bool(worst["S_vs_zero"] < 0), shuffle=bool(worst["S_vs_shuffle"] < 0))
    gates["stable"] = all(gates[k] for k in ("spread", "future", "loss", "auc"))
    gates["specific"] = gates["stable"] and gates["zero"] and gates["shuffle"]
    return gates


def analyze(stage, folder):
    rows = c.table(folder / "runs.csv.gz")
    out = {}
    if stage == 52:
        units = rows
        out["worlds.csv"] = c.csv_bytes(means(rows, KEY))
        summary = means([dict(r, source="sim") for r in rows], KEY)
    else:
        units = means(rows, ("source", "window", *KEY[1:]))
        out["windows.csv"] = c.csv_bytes(units)
        summary = means(units, KEY)
    out["means.csv"] = c.csv_bytes(summary)
    comparisons = paired(units)
    out["paired.csv"] = c.csv_bytes(comparisons)
    effects = pooled_pairs(comparisons if stage == 53 else
                           [dict(r, source="sim") for r in comparisons])
    out["effects.csv"] = c.csv_bytes(effects)
    if stage == 52:
        ci = intervals(comparisons)
        out["intervals.csv"] = c.csv_bytes(ci)
        checks = {"sim": gates({r["contrast"]: r["lower" if r["contrast"] == "holdout_auc"
                                                      else "upper"] for r in ci})}
    else:
        checks = {r["source"]: gates(r) for r in select_primary(effects)}
        psi = {r["window"]: float(r["psi_mean"]) for r in c.table(folder / "drift.csv")
               if r["source"] == "sba" and r["period"] == "holdout"}
        low = sorted(psi, key=lambda w: (psi[w], int(w)))[:7]
        split = [dict(p, source="low" if p["window"] in low else "high",
                      psi_mean=psi[p["window"]]) for p in comparisons if p["source"] == "sba"]
        out["by_drift.csv"] = c.csv_bytes(pooled_pairs(split))
    out["summary.json"] = c.encode(dict(stage=stage, records=len(rows),
                                         fits=len(rows) // (6 if stage == 52 else 2),
                                         primary=select_primary(effects), checks=checks,
                                         stable=all(g["stable"] for g in checks.values()),
                                         specific=all(g["specific"] for g in checks.values())))
    return out
