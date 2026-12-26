"""Planning diagnostics under an illustrative iid normal task model, not inference."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

OUT = Path(__file__).with_name("power.csv")
ALPHA = .025


def power(n, sd, margin):
    q = t.ppf(1-ALPHA, n-1)
    return nct.sf(q, n-1, np.sqrt(n)*margin/sd)


def required(sd, margin):
    lo, hi = 2, 4
    while power(hi, sd, margin) < .8:
        lo, hi = hi, 2*hi
    while hi-lo > 1:
        n = (hi+lo)//2
        if power(n, sd, margin) < .8:
            lo = n
        else:
            hi = n
    assert power(hi-1, sd, margin) < .8 <= power(hi, sd, margin)
    return hi


def main():
    with Path("results/054/tasks.csv").open(encoding="utf-8") as f:
        scores = {(r["task"], r["method"]): float(r["logloss"])
                  for r in csv.DictReader(f) if r["cap"] == "640"}
    tasks = sorted({k[0] for k in scores})
    assert len(tasks) == 42
    rows = []
    for a, b in (("path", "lgb"), ("path", "portfolio"), ("path", "cat_default"),
                 ("cat_default", "portfolio"), ("cat_default", "extra"), ("cat_random", "extra")):
        x = np.array([scores[k, a]-scores[k, b] for k in tasks])
        for scale in (1., .5):
            sd = x.std(ddof=1)*scale
            row = dict(a=a, b=b, scale=scale, sd=sd)
            for gap in (1, 2, 3, 5):
                row[f"k{gap}"] = required(sd, gap/1000)
            for n in (30, 50, 100):
                row[f"gap{n}"] = brentq(lambda g: power(n, sd, g)-.8, 0, .1)
            print(a, b, scale, round(sd, 6), list(row.values())[4:8], round(row["gap50"], 6))
            rows.append(row)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
