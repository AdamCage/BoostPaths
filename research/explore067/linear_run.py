"""Paired pilot with fixed Signal predictions and altered rank kernel weight."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import marginal_run as m
import numpy as np
import pandas as pd
from linear import fit, linear_weights, oof
from scipy.stats import t

RAW = m.HERE / "linear_rows.csv.gz"
STATS = m.HERE / "linear_summary.csv"
LABELS = [
    name + "_" + mode
    for name, mode in product(
        ("soft", "medium"), ("half", "full", "signal", "guard", "mix")
    )
]
ALL = ["Signal", "Decision", "linear", *LABELS]


def run(j):
    x, y, test, yt, folds, seed = m.unpack(j)
    y0, t0, cv, full, _, fb = m.read(j)
    assert np.array_equal(y, y0) and np.array_equal(yt, t0)
    assert bool(fb) == (not bool(folds))
    row = dict(
        zip(m.KEY, j[:4], strict=True), p=x.shape[1], test=len(yt), fallback=int(fb)
    )
    if fb:
        row.update(dict.fromkeys(ALL, m.risk(yt, m.baseline(y))))
        row.update(dict.fromkeys(["w_" + k for k in LABELS], 0.0))
        return {
            **row,
            "weak": 0.0,
            "mid": 0.0,
            "strong": 0.0,
            "agreement": 0.0,
            "fit_ms": 0.0,
            "predict_ms": 0.0,
        }
    with np.load(m.path(j), allow_pickle=False) as data:
        assert int(data["seed"]) == seed
        pair = data["pred"][:, :2]
    z, q = m.signal(y, cv, full, pair)
    w, _, s, _, _ = m.calibration(y, cv[:, [2, 4, 5, 10, 11]])
    row["Signal"] = m.risk(yt, q)
    row["Decision"] = m.risk(yt, m.archived(cv, full, y, "local"))
    start = time.perf_counter_ns()
    v, weights = oof(x, y, folds)
    alphas = linear_weights(y, z, v - cv[:, 5, None], w[1], s, weights)
    model, beta = fit(x, y)
    mid = time.perf_counter_ns()
    predictions = model.design(test) @ beta
    end = time.perf_counter_ns()
    base = m.baseline(y)
    soft = predictions @ weights
    row.update(
        weak=weights[0],
        mid=weights[1],
        strong=weights[2],
        agreement=s,
        fit_ms=(mid - start) / 1e6,
        predict_ms=(end - mid) / 1e6,
        linear=m.risk(yt, base + soft),
    )
    for k, a in alphas.items():
        row["w_" + k] = a
        h = soft if k.startswith("soft_") else predictions[:, 1]
        delta = h + base - q if k.endswith("_mix") else h - full[:, 5]
        row[k] = m.risk(yt, q + a * delta)
    return row


def summary(df, models=ALL):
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
            scores = f.groupby(unit)[models].mean()
            n = len(scores)
            for k in models:
                diff = scores[k] - scores.Signal
                err = diff.std() * t.ppf(0.975, n - 1) / np.sqrt(n)
                loo = (diff.sum() - diff) / (n - 1)
                yield {
                    "group": name,
                    "B": b,
                    "model": k,
                    "n": n,
                    "loss": scores[k].mean(),
                    "delta": diff.mean(),
                    "lo": diff.mean() - err,
                    "hi": diff.mean() + err,
                    "wins": (diff < -1e-12).sum(),
                    "losses": (diff > 1e-12).sum(),
                    "loo_high": loo.max(),
                    "other": (scores[k] - scores.Decision).mean(),
                    "w": f["w_" + k].mean() if k in LABELS else 0.0,
                }


def main(args):
    if args.check:
        df = pd.read_csv(RAW)
    else:
        jobs = [*m.cases("pilot"), *m.cases("synthetic")]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            df = pd.DataFrame(pool.map(run, jobs, chunksize=4))
        if args.replay:
            old = pd.read_csv(RAW)
            cols = [k for k in old if not k.endswith("_ms")]
            pd.testing.assert_frame_equal(
                df[cols], old[cols], rtol=0.0, atol=1.0e-12, check_dtype=False
            )
        else:
            df.to_csv(RAW, index=False, compression={"method": "gzip", "mtime": 0})
    prior = pd.read_csv(m.HERE / "marginal_rows.csv.gz")
    m.check(prior)
    observed = df.set_index(m.KEY)
    expected = prior.set_index(m.KEY)
    assert observed.index.is_unique and set(observed.index) == set(expected.index)
    for key in ["Signal", "Decision", "fallback", "p"]:
        np.testing.assert_allclose(
            observed[key], expected.loc[observed.index, key], rtol=0.0, atol=1.0e-12
        )
    assert np.isfinite(observed).all().all()
    assert df[df.fallback == 1][ALL].nunique(axis=1).eq(1).all()
    np.testing.assert_allclose(
        df[["weak", "mid", "strong"]].sum(axis=1),
        1.0 - df.fallback,
        atol=1.0e-12,
        rtol=0.0,
    )
    out = pd.DataFrame(summary(df))
    if args.check or args.replay:
        pd.testing.assert_frame_equal(
            out, pd.read_csv(STATS), check_dtype=False, rtol=0.0, atol=2e-12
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
    f = df.query("fallback==0")
    print(f.groupby([f.B, f.p > 64])[["fit_ms", "predict_ms"]].median())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    main(p.parse_args())
