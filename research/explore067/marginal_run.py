"""Paired one-split pilot 067 with cached 066 components."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
S66 = HERE.parent / "signal066"
sys.path.insert(0, str(S66))
for env in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[env + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from data66 import cases, unpack
from gain66 import path
from marginal import weights
from scale66 import KEY, archived, read, risk
from scipy.stats import t

from boostpaths.signalpair import baseline, calibration

MODELS = ["residual", "guard", "prior", "sparse", "top", "fixed"]
ALL = ["Signal", "Decision", "Stumps", *MODELS]


def signal(y, cv, full, pair):
    base, step, _, rho, _ = calibration(y, cv[:, [2, 4, 5, 10, 11]])

    def margin(m, a):
        g = m[:, [2, 4]] @ [1 - rho, rho]
        return (base[0] - step[0]) * g + base[1] * m[:, 5] + base[2] + a @ step

    return margin(cv, cv[:, 10:12]), margin(full, pair)


def run(j):
    x, y, test, yt, folds, seed = unpack(j)
    y0, t0, cv, full, _, fb = read(j)
    assert np.array_equal(y, y0) and np.array_equal(yt, t0)
    assert bool(fb) == (not bool(folds))
    row = dict(
        zip(KEY, j[:4], strict=True), p=x.shape[1], test=len(yt), fallback=int(fb)
    )
    if fb:
        row.update(dict.fromkeys(ALL, risk(yt, baseline(y))))
        row.update(dict.fromkeys(["w_" + m for m in MODELS], 0.0))
        return dict(**row, weight=0.0, leader=0.0, fit_ms=0.0, predict_ms=0.0)
    with np.load(path(j), allow_pickle=False) as data:
        assert int(data["seed"]) == seed
        pair = data["pred"][:, :2]
    z, q = signal(y, cv, full, pair)
    row["Signal"] = risk(yt, q)
    row["Decision"] = risk(yt, archived(cv, full, y, "local"))
    start = time.perf_counter_ns()
    model, alphas = weights(x, y, folds, z)
    mid = time.perf_counter_ns()
    m = model.margin(test)
    end = time.perf_counter_ns()
    row.update(
        weight=model.weight,
        leader=model.leader,
        fit_ms=(mid - start) / 1e6,
        predict_ms=(end - mid) / 1e6,
        Stumps=risk(yt, m),
    )
    for k, a in alphas.items():
        row["w_" + k] = a
        row[k] = risk(yt, q + a * (m - q))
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
            scores = f.groupby(unit)[ALL].mean()
            n = len(scores)
            for k in ALL:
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
                    "w": f["w_" + k].mean() if k in MODELS else 0.0,
                }


def check(df):
    for stage, index, n in [
        ("pilot", df.panel != "sim", 536),
        ("synthetic", df.panel == "sim", 480),
    ]:
        a = df[index].set_index(KEY)
        assert len(a) == n and a.index.is_unique
        assert np.isfinite(a).all().all()
        b = (
            pd.read_csv(S66 / f"refine_{stage}.csv.gz")
            .query("hi==1.125 and mode==3 and policy=='g2'")
            .set_index(KEY)
        )
        c = (
            pd.read_csv(S66 / f"step_{stage}.csv.gz")
            .query("policy=='v15' and label=='p0_t1_r4'")
            .set_index(KEY)
        )
        for obj, target, col in [(b, "loss", "Signal"), (c, "Decision65", "Decision")]:
            assert set(obj.index) == set(a.index)
            np.testing.assert_allclose(
                a[col],
                obj.loc[a.index, target],
                rtol=0.0,
                atol=1.0e-10,
            )
        fb = a[a.fallback == 1]
        assert len(fb) == (7 if stage == "pilot" else 0)
        assert (fb[ALL].nunique(axis=1) == 1).all()
    assert df.query("panel!='sim'").task.nunique() == 67
    assert set(df.query("panel=='sim'").repeat) == set(range(9000, 9040))


def main(args):
    raw = HERE / "marginal_rows.csv.gz"
    stats = HERE / "marginal_summary.csv"
    if args.check:
        df = pd.read_csv(raw)
    else:
        jobs = [*cases("pilot"), *cases("synthetic")]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            df = pd.DataFrame(pool.map(run, jobs, chunksize=4))
        df.to_csv(raw, index=False, compression={"method": "gzip", "mtime": 0})
    check(df)
    out = pd.DataFrame(summary(df))
    if args.check:
        pd.testing.assert_frame_equal(
            out, pd.read_csv(stats), check_dtype=False, rtol=0, atol=2e-12
        )
    else:
        out.to_csv(stats, index=False)
    print(out.query("group=='all' and B==0").round(6).to_string(index=False))
    print(
        out.query("B==0")
        .pivot(index="group", columns="model", values="delta")
        .round(6)
        .to_string()
    )
    f = df.query("panel!='sim' and fallback==0")
    print(
        f.groupby([f.B, f.p > 64])[["fit_ms", "predict_ms"]].agg(
            ["median", "mean", "max"]
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    main(p.parse_args())
