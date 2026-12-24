"""Validation and paired, equally weighted summaries for experiment 005."""
import csv
from io import StringIO
from itertools import groupby

import numpy as np
from scipy.stats import spearmanr

from . import cohorts
from .metrics import recall
from .transfer import HEADER, KEYS, METHODS, dispersion, panel_file, panels, ranked_blocks, sampling

CONTRASTS = (("support", "base"), ("full", "support"), ("full", "permuted"))


def evaluate(cfg, out):
    design = panels(cfg)
    if set((out / "panels").glob("*.npz")) != {panel_file(out, k) for k in design}:
        raise ValueError("Incomplete or unexpected panel files")
    totals = {d: len(cohorts.load(d)[0]) for d in cfg["datasets"]}
    records = []
    with (out / "scores.csv").open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Invalid columns")
        groups = groupby(reader, lambda row: (row[0], row[1], int(row[2]), int(row[3])))
        for expected, (key, rows) in zip(design, groups, strict=True):
            batch = list(rows)
            q = cfg["queries"]
            if (expected != key or any(len(row) != len(HEADER) for row in batch)
                    or [int(row[4]) for row in batch] != list(range(q))):
                raise ValueError(f"Incorrect panel or row order {key}")
            values = np.asarray([row[5:] for row in batch], float)
            if (not np.isfinite(values).all() or (values < 0).any() or (values[:, 1:] > 1).any()):
                raise ValueError(f"Invalid values {key}")
            sd = values[:, 0]
            tr, te, *_ = sampling(cfg, key, totals[key[0]])
            with np.load(panel_file(out, key), allow_pickle=False) as data:
                if not np.array_equal(data["train"], tr) or not np.array_equal(data["query"], te):
                    raise ValueError("Invalid split")
                ranked_blocks(data, q)
                logits = data["logits"]
                if not np.array_equal(sd, dispersion(cfg, logits)):
                    raise ValueError("Target differs from saved reference")
            first, second = np.split(logits, 2)
            result = dict(zip(KEYS, key, strict=True))
            result["half_overlap"] = recall(first.std(0, ddof=1), second.std(0, ddof=1))
            for name, prediction in zip(METHODS, values[:, 1:].T, strict=True):
                result[name] = recall(sd, prediction)
                result["rho_" + name] = (float(spearmanr(sd, prediction).statistic)
                                        if np.ptp(sd) and np.ptp(prediction) else None)
            for a, b in CONTRASTS:
                result[f"{a}_minus_{b}"] = round((result[a] - result[b]) * (q // 10)) / (q // 10)
            records.append(result)
    return records


def write_metrics(records, out, *, check=False):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    target = out / "metrics.csv"
    if check:
        if target.read_bytes() != buffer.getvalue().encode():
            raise ValueError("Panel metrics differ from recomputed results")
    else:
        target.write_bytes(buffer.getvalue().encode())


def _summary(rows, k):
    data = {"groups": len(rows), "recall": {}, "spearman": {}, "differences": {}}
    data["half_overlap"] = float(np.mean([r["half_overlap"] for r in rows]))
    for name in METHODS:
        data["recall"][name] = float(np.mean([r[name] for r in rows]))
        corr = [r["rho_" + name] for r in rows if r["rho_" + name] is not None]
        data["spearman"][name] = float(np.mean(corr)) if corr else None
    for a, b in CONTRASTS:
        col = f"{a}_minus_{b}"
        hits = np.rint([r[col] * k for r in rows]).astype(int)
        data["differences"][col] = dict(
            mean=int(hits.sum()) / (len(rows) * k), net_hits=int(hits.sum()),
            positive=int((hits > 0).sum()), equal=int((hits == 0).sum()),
            negative=int((hits < 0).sum()))
    return data


def summarize(cfg, rows):
    if [tuple(r[k] for k in KEYS) for r in rows] != panels(cfg):
        raise ValueError("Incomplete panel design")
    k = cfg["queries"] // 10
    result = _summary(rows, k)
    for field in KEYS[:3]:
        result["by_" + field] = {
            str(v): _summary([r for r in rows if r[field] == v], k)
            for v in sorted({r[field] for r in rows})}
    result["excluding"] = {d: _summary([r for r in rows if r["dataset"] != d], k)
                           for d in cfg["datasets"]}

    def gain(summary):
        return summary["differences"]["support_minus_base"]["mean"]

    passed = (gain(result) >= cfg["min_gain"]
              and sum(gain(s) > 0 for s in result["by_dataset"].values()) >= 3
              and all(gain(s) > 0 for s in result["by_algorithm"].values()))
    result["decision"] = "advance" if passed else "criteria_not_met"
    return result
