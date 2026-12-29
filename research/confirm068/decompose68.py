"""Descriptive decomposition after the primary analysis. No extra model fitting."""

import argparse
import itertools

import numpy as np
import pandas as pd
from analysis68 import HERE, compare, output
from scipy.stats import nct, t


def load(tag, b=0):
    frame = pd.read_csv(HERE / (tag + "_tasks.csv"))
    f = frame.query(
        "panel=='all' and scope=='normal' and rule=='cpu' and metric=='loss' and B==@b"
    )
    assert f.groupby("task").left.nunique().eq(1).all()
    z = f.pivot(index="task", columns="other", values="right")
    z["Blend"] = f.groupby("task").left.first()
    assert z.notna().all().all()
    return z


def contrasts(z):
    for ref in ["Gate", "GateFull", "CatWide", "CatPath"]:
        sequence = ["Blend", "Fresh", "Off", ref]
        diff = [(z[a] - z[b]) for a, b in itertools.pairwise(sequence)]
        np.testing.assert_allclose(sum(diff), z.Blend - z[ref], atol=1e-14)
        for a, b in [
            ("Blend", ref),
            ("Blend", "Fresh"),
            ("Fresh", "Off"),
            ("Off", ref),
            ("Blend", "Off"),
        ]:
            yield {"reference": ref, "left": a, "right": b, **compare(z[a], z[b])}


def influence(tag):
    """Post hoc deletion of two leading contributors, held fixed across sizes."""
    data = {b: load(tag, b) for b in (0, 64, 128)}
    x = data[0]
    np.testing.assert_allclose(x, (data[64] + data[128]) / 2)
    wins = [
        (z.Blend < z[method] - 1e-12)
        for b, z in data.items()
        if b
        for method in ("Gate", "CatWide")
    ]
    combined = int(pd.concat(wins, axis=1).all(axis=1).sum())
    for selector in ("Gate", "CatWide", "joint"):
        score = x[selector] if selector != "joint" else (x.Gate + x.CatWide) * 0.5
        top = (score - x.Blend).nlargest(2).index
        for b, z in data.items():
            for other in ("Gate", "CatWide"):
                remain = z.drop(index=top)
                diff = z[other] - z.Blend
                yield {
                    "selector": selector,
                    "first": top[0],
                    "second": top[1],
                    "B": b,
                    "other": other,
                    "both_sizes_both_controls": combined,
                    "share": float(diff.loc[top].sum() / diff.sum()),
                    **compare(remain.Blend, remain[other], 0.975),
                }


def required(sd, delta):
    # 90% marginal power gives a conservative 80% lower bound for both tests.
    for n in range(3, 20001):
        crit = t.ppf(0.9875, n - 1)
        power = nct.cdf(-crit, n - 1, -np.sqrt(n) * delta / sd)
        if power >= 0.9:
            return n
    return np.inf


def planning(z):
    for rival in ["Gate", "CatWide", "CatPath", "GateFull"]:
        d = z.Blend - z[rival]
        sd = d.std()
        for pct in (0.005, 0.01, 0.02):
            delta = pct * z[rival].mean()
            yield {
                "other": rival,
                "n": len(z),
                "sd": sd,
                "target_pct": pct * 100,
                "delta": delta,
                "reference": z[rival].mean(),
                "units": required(sd, delta),
                "units_wider": required(sd * 1.5, delta),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name in ("external",):
        x = load(name)
        output(pd.DataFrame(contrasts(x)), name + "_contributions", args.check)
        output(pd.DataFrame(planning(x)), name + "_planning", args.check)
        output(pd.DataFrame(influence(name)), name + "_influence", args.check)
