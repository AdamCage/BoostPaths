"""Additional pilot protecting the weight of the pair correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import marginal_run as m
import numpy as np
import pandas as pd
from marginal import fit
from scipy.special import expit
from scipy.stats import t

RAW = m.HERE / "marginal_extra.csv.gz"
STATS = m.HERE / "marginal_extra_summary.csv"
GRID = list(product(["mix", "anchor", "add"], [0, 0.5], [False, True]))
LABELS = [f"{name}_{tau:g}_{int(stable)}" for name, tau, stable in GRID]


def run(j):
    x, y, test, yt, folds, seed = m.unpack(j)
    _, _, cv, full, _, fb = m.read(j)
    row = dict(zip(m.KEY, j[:4], strict=True))
    if fb:
        row.update(dict.fromkeys(LABELS, m.risk(yt, m.baseline(y))))
        row["stable"] = 0.0
        return row
    with np.load(m.path(j), allow_pickle=False) as data:
        assert int(data["seed"]) == seed
        pair = data["pred"][:, :2]
    z, q = m.signal(y, cv, full, pair)
    w, _, _, rho, _ = m.calibration(y, cv[:, [2, 4, 5, 10, 11]])

    def anchor(v):
        return w[0] * (v[:, [2, 4]] @ [1 - rho, rho]) + w[1] * v[:, 5] + w[2]

    base = m.baseline(y)
    v = np.full_like(z, np.nan)
    f = fit(x, y)
    mass = f.mass.copy()
    for a, b in folds:
        sub = fit(x[a], y[a])
        mass = np.minimum(mass, sub.mass)
        v[b] = sub.margin(x[b]) - m.baseline(y[a]) + base
    assert np.isfinite(v).all()
    r = f.margin(test)
    row["stable"] = mass.max()
    ref = {"mix": (z, q), "anchor": (anchor(cv), anchor(full)), "add": (base, base)}
    for label, (name, tau, stable) in zip(LABELS, GRID, strict=True):
        tr, te = ref[name]
        d = v - tr
        s = d @ (y - expit(z))
        radius = 0.25 * (d @ d)
        step = min(0.75, max(0.0, s - tau * np.sqrt(radius)) / (radius + 4))
        if stable:
            step *= row["stable"]
        row[label] = m.risk(yt, q + step * (r - te))
    return row


def summary(df):
    u = df.query("panel!='sim'")
    v = df.query("panel=='sim'")
    groups = [
        ("all", u),
        *u.groupby("panel"),
        *v.groupby("task"),
        ("three", v[v.task.isin(["xor", "shift", "switch"])]),
    ]
    for name, g in groups:
        unit = "repeat" if g.panel.eq("sim").all() else "task"
        for b, f in [(0, g), *g.groupby("B")]:
            scores = f.groupby(unit)[["Signal", "Decision", *LABELS]].mean()
            n = len(scores)
            for k in LABELS:
                d = scores[k] - scores.Signal
                err = d.std() * t.ppf(0.975, n - 1) / np.sqrt(n)
                loo = (d.sum() - d) / (n - 1)
                yield {
                    "group": name,
                    "B": b,
                    "model": k,
                    "loss": scores[k].mean(),
                    "delta": d.mean(),
                    "lo": d.mean() - err,
                    "hi": d.mean() + err,
                    "wins": (d < -1.0e-12).sum(),
                    "loo_high": loo.max(),
                    "other": (scores[k] - scores.Decision).mean(),
                    "stable": f.stable.mean(),
                }


def main(args):
    if args.check:
        extra = pd.read_csv(RAW)
    else:
        jobs = [*m.cases("pilot"), *m.cases("synthetic")]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            extra = pd.DataFrame(pool.map(run, jobs, chunksize=4))
        extra.to_csv(RAW, index=False, compression={"method": "gzip", "mtime": 0})
    df = pd.read_csv(m.HERE / "marginal_rows.csv.gz").merge(
        extra, on=m.KEY, validate="1:1"
    )
    assert len(df) == len(extra) == 1016
    np.testing.assert_allclose(df["mix_0_0"], df.residual, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(df["mix_0.5_0"], df.guard, atol=1.0e-12, rtol=0.0)
    out = pd.DataFrame(summary(df))
    if args.check:
        pd.testing.assert_frame_equal(
            out, pd.read_csv(STATS), check_dtype=False, atol=1.0e-12, rtol=0.0
        )
    else:
        out.to_csv(STATS, index=False)
    print(out.query("group=='all' and B==0").round(6).to_string(index=False))
    print(
        out.query("group in ['all','noise','step','linear','three'] and B!=0")
        .pivot(index="model", columns=["group", "B"], values="delta")
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    main(p.parse_args())
