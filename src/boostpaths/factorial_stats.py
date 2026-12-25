"""Paired whole-history inference and four-period summaries shared by 048–050."""
import numpy as np

from . import early_core as ec, factorial_core as fc, factorial_forecast as frozen


def weights(stage):
    n = len(fc.keys(stage)) // 3
    draws = np.random.default_rng(stage * 1000 + 1).integers(n, size=(20000, 3, n))
    counts = np.zeros((len(draws), n * 3), dtype=np.int16)
    for j in range(3):
        np.add.at(counts, (np.arange(len(draws))[:, None], n * j + draws[:, j]), 1)
    return np.vstack((np.ones(n * 3), counts)) / (n * 3)


def contrast(label, values, family):
    lo, low, high, hi = np.quantile(values[1:], [.025 / family, .025, .975, 1 - .025 / family])
    return dict(contrast=label, delta=values[0], lower=lo, low=low, high=high, upper=hi,
                sign=int(lo > 0) - int(hi < 0))


def average_metrics(scores, keys, sizes, profile, h):
    """Average row-level gaps across complete histories, not gaps of average losses."""
    results = []
    for key in keys:
        b = {period: {name: float(v) for name, v in scores[*key, *sizes, profile, period].items()
                      if name not in ("world", "rep", "profile", "period", *frozen.FACTORS)}
             for period in ("train", "within", "validation", "test", h)}
        row = ec.gap(b, h)
        row.update(auc_gap=b["train"]["auc"] - b[h]["auc"],
                   within_gap=b["within"]["loss"] - b["train"]["loss"],
                   auc_within_gap=b["train"]["auc"] - b["within"]["auc"])
        for period, r in b.items():
            label = "H" if period == h else period
            for field in ("auc", "loss", "brier", "calibration", "slope", "predicted", "rate",
                          "C", "Cpi", "C_relative", "A", "C_local"):
                row[label+"_"+field] = r[field]
        results.append(row)
    return {f: np.mean([r[f] for r in results]) for f in results[0]}


def means(scores, stage, horizons):
    keys = fc.keys(stage)
    unique = dict.fromkeys(c[:3] for c in fc.CELLS)
    if stage == 50:
        unique = {fc.CELLS[0][:3]: None}
    return [dict(**dict(zip(frozen.FACTORS[:3], sizes, strict=True)), horizon=h, profile=p,
                 **average_metrics(scores, keys, sizes, p, h))
            for sizes in unique for h in horizons for p in ec.PROFILES]
