"""Planning scenarios only. Assumes iid families and independent splits conditional on a table."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import nct, t
from scipy.optimize import brentq

OUT = Path(__file__).parent


def power(k, sd, distance):
    return nct.sf(t.ppf(.975, k-1), k-1, np.sqrt(k)*distance/sd)


def required(sd, distance):
    lo, hi = 1, 4
    while power(hi, sd, distance) < .8:
        lo, hi = hi, 2*hi
    while hi-lo > 1:
        k = (lo+hi)//2
        if power(k, sd, distance) < .8:
            lo = k
        else:
            hi = k
    return hi


def evaluate(data, pairs):
    rows = []
    for left, right in pairs:
        d = (data[left]-data[right]).groupby(data.task)
        assert len(d) == 42 and (d.size() == 8).all()
        within = d.var().mean()
        total = d.mean().var()
        between = max(0., total-within/8)
        for repeats in (1, 4, 8, 16, 32):
            sd = np.sqrt(between+within/repeats)
            row = dict(left=left, right=right, repeats=repeats, observed_sd=total**.5,
                       within=within, between=between, sd=sd, mean=d.mean().mean())
            row.update({f"k_{gap}":required(sd, gap*.001) for gap in (1, 2, 3, 5)})
            row.update({f"mde_{k}":brentq(lambda g:power(k, sd, g)-.8, 0., 1.)
                        for k in (24, 40, 60, 100)})
            rows.append(row)
    return rows


if __name__ == "__main__":
    raw = pd.read_csv(OUT/"bridge_runs.csv")
    control = pd.read_csv("results/054/choices.csv").query("cap == 640 and draw == 0")
    c = control.pivot(index=["task", "repeat"], columns="method", values="logloss")
    d = raw.merge(c[["cat_default", "portfolio"]].reset_index(), validate="1:1")
    rows = evaluate(d, [("pilot_hard", "pilot_cv"), ("cat_hard", "cat_cv"),
                        ("cat_soft_local", "cat_soft"), ("cat_soft_local", "cat_default"),
                        ("portfolio", "cat_default")])
    v = pd.read_csv(OUT/"mixture_runs.csv")
    rows += evaluate(v, [("std_local", "std_soft"), ("std_local", "std_full"),
                         ("std_hard", "std_cv"), ("std_hard", "std_cal"), ("std_cv", "std_cal"),
                         ("std_bag", "std_full"), ("std_cal", "std_full")])
    p = pd.DataFrame(rows)
    p.to_csv(OUT/"power.csv", index=False, lineterminator="\n")
    print(p[p.repeats == 8].round(6).to_string(index=False))
