"""Additional pilot with shared rank transformations."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import linear_run as l
import numpy as np
import pandas as pd
from linear import SCALES, ridge
from marginal import weights as marginal_weights
from scipy.special import softmax

from boostpaths.decisionpair import WeightedRanks, _ranks

m = l.m
RAW = m.HERE / "linear_guard.csv.gz"
STATS = m.HERE / "linear_guard_summary.csv"
LABELS = ["half", "safe", "half_guard", "safe_guard"]


def reuse(x, y, kernel):
    ix = np.array([j for j, _ in kernel.columns])
    u = x[:, ix]
    scale = np.maximum(1.0e-100, np.abs(u).max(axis=0))
    u = u / scale
    centre = u.mean(axis=0)
    inv = 1.0 / np.maximum(u.std(axis=0), 1.0e-12)
    factor = kernel.factor / np.sqrt(1.35)

    def design(v, basis):
        with np.errstate(over="ignore"):
            raw = np.clip((v[:, ix] / scale - centre) * inv, -3.0, 3.0)
        z = 0.5 * (raw * factor + np.sqrt(3.0 / 1.35) * basis)
        return np.column_stack((z, np.ones(len(v))))

    z = design(x, kernel.basis)
    b = m.baseline(y)
    beta = np.column_stack([ridge(z, y, b, s) for s in SCALES])

    def predict(v):
        return design(v, _ranks(kernel.columns, v) * kernel.factor) @ beta

    return predict


def run(j):
    x, y, test, yt, folds, seed = m.unpack(j)
    _, _, cv, full, _, fb = m.read(j)
    row = dict(zip(m.KEY, j[:4], strict=True), p=x.shape[1], fallback=int(fb))
    if fb:
        row.update(
            dict.fromkeys([*LABELS, "Signal", "Decision"], m.risk(yt, m.baseline(y)))
        )
        return {**row, "fit_ms": 0.0, "predict_ms": 0.0}
    with np.load(m.path(j), allow_pickle=False) as data:
        assert int(data["seed"]) == seed
        pair = data["pred"][:, :2]
    z, q = m.signal(y, cv, full, pair)
    w, _, _, rho, _ = m.calibration(y, cv[:, [2, 4, 5, 10, 11]])
    row["Signal"] = m.risk(yt, q)
    row["Decision"] = m.risk(yt, m.archived(cv, full, y, "local"))
    kernels = [WeightedRanks.fit(x[a], y[a]) for a, _ in folds]
    kernel = WeightedRanks.fit(x, y)
    t0 = time.perf_counter_ns()
    v = np.full((len(y), 3), np.nan)
    for k, (a, b) in zip(kernels, folds, strict=True):
        v[b] = reuse(x[a], y[a], k)(x[b])
    zz = v + m.baseline(y)
    prob = softmax(
        np.log([0.25, 0.5, 0.25])
        - np.sum(np.logaddexp(0.0, zz) - y[:, None] * zz, axis=0) / 4.0
    )
    predict = reuse(x, y, kernel)
    t1 = time.perf_counter_ns()
    soft = predict(test) @ prob
    t2 = time.perf_counter_ns()
    row.update(fit_ms=(t1 - t0) / 1.0e6, predict_ms=(t2 - t1) / 1.0e6)
    d = 0.5 * w[1] * (soft - full[:, 5])
    model, g = marginal_weights(x, y, folds, z)
    a = g["guard"]
    stump = model.margin(test)
    for name, r in [("half", 1.0), ("safe", rho)]:
        u = q + r * d
        row[name] = m.risk(yt, u)
        row[name + "_guard"] = m.risk(yt, u + a * (stump - u))
    return row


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
    ref = pd.read_csv(l.RAW).set_index(m.KEY)
    assert len(df) == 1016
    f = df.set_index(m.KEY)
    np.testing.assert_allclose(
        f.half, ref.loc[f.index, "soft_half"], atol=1.0e-10, rtol=0.0
    )
    assert f.index.is_unique and set(f.index) == set(ref.index)
    for key in ["Signal", "Decision", "fallback", "p"]:
        np.testing.assert_allclose(
            f[key], ref.loc[f.index, key], rtol=0.0, atol=1.0e-12
        )
    assert np.isfinite(f).all().all()
    out = pd.DataFrame(l.summary(df, ["Signal", "Decision", *LABELS])).drop(columns="w")
    if args.check or args.replay:
        pd.testing.assert_frame_equal(
            out, pd.read_csv(STATS), check_dtype=False, rtol=0.0, atol=2e-12
        )
    else:
        out.to_csv(STATS, index=False)
    print(out.query("group=='all'").round(6).to_string(index=False))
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
