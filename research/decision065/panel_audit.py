"""Describe label scarcity, dimensionality and potential dependencies without fitting."""

import csv
from math import comb

import numpy as np
import panel65


def describe():
    rows = []
    for (name, x, y), stats in panel65._load():
        n, p = x.shape
        k = int(np.bincount(y).min())
        constants = int((np.ptp(x, axis=0) == 0).sum())
        sentinels = int((x == panel65.MISSING).any(axis=1).sum())
        missing_only = 0
        if sentinels:
            for col in x.T:
                v = col[col != panel65.MISSING]
                if 0 < len(v) < len(col) and np.ptp(v) == 0:
                    missing_only += 1
        other = {
            "madelon": "artificial",
            "climate": "numerical",
            "miniboone": "physics",
        }
        sample = {
            "task": name,
            "origin": other.get(name, "application"),
            "group": ("bankruptcy" if name in {"poland", "twbank"} else name),
            "n": n,
            "p": p,
            "constant": constants,
            "possible_pairs": comb(p - constants, 2),
            "sentinel_rows": sentinels,
            "missing_only_columns": missing_only,
            "minority": k,
            "unique_share": round(stats["unique"] / stats["complete"], 8),
            "conflict_share": round(stats["conflicts"] / stats["unique"], 8),
        }
        for b in (64, 128):
            sample[f"mean_{b}"] = round(b * k / n, 8)
            sample[f"prob_le1_{b}"] = round(
                (comb(n - k, b) + k * comb(n - k, b - 1)) / comb(n, b), 8
            )
        rows.append(sample)
    return rows


if __name__ == "__main__":
    result = describe()
    with (panel65.HERE / "panel_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
