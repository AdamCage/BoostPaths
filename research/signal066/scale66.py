"""Cross-fitted reliability versus a ridge calibration. Pilot only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from data66 import HERE, cases, location
from scipy.special import expit
from scout66 import dp

KEY = ["panel", "task", "repeat", "B"]


def read(key):
    with np.load(location(key), allow_pickle=False) as data:
        if len(key) > 4:
            assert int(data["seed"]) == key[-1]
        return tuple(
            data[k] for k in ("y", "truth", "cv", "full", "counts", "fallback")
        )


def risk(y, z):
    return float((np.logaddexp(0, z) - y * z).mean())


def archived(cv, full, y, policy="off"):
    paired = policy != "off"
    i = {"local": 10, "fresh": 6, "always": 8, "off": 6}[policy]
    cols = [1, 4, i, i + 1, 5]
    train = cv[:, cols]
    prior = np.array([0.6, 0.2, 0.1, 0.2]) if paired else np.array([0.8, 0, 0, 0.2])
    s, rho = dp.agreement(y, dp.mix(train, 1.0) @ prior)
    b = dp.baseline(y)
    beta = dp.calibrate(
        dp.mix(train, rho), y, b, 0.5 + 0.5 * np.clip(s / 6, 0, 1), paired
    )
    return b + dp.mix(full[:, cols], rho) @ beta[:4] + beta[-1]


def settings():
    for k, shape, strength in product((0.15, 0.30, 0.45), range(5), (2, 8, 32)):
        yield k, shape, strength, 1, 0
    for j, f in product((0, 1, 2, 3), (1, 2, 3, 4)):
        yield 0.3, 2, 8, j, f


def keyname(cfg):
    k, shape, strength, early, mode = cfg
    return f"k{k}_s{shape}_r{strength}_e{early}_m{mode}"


def slopes(y, cv, k, shape, strength, early, mode):
    cv = cv[:, :6]
    b = dp.baseline(y)
    s, rho = dp.agreement(y, cv[:, 4:6] @ [0.7, 0.3])
    lo, hi = [(0.5, 1.0), (0.25, 1.25), (0.5, 1.25), (0.75, 1.25), (0.5, 1.5)][shape]
    alpha = lo + (hi - lo) * np.clip(s / 6.0, 0.0, 1.0)
    if mode == 1:
        rho = np.clip((s - 1.0) / 4.0, 0.0, 1.0)
    if mode == 2:
        k = np.clip(
            k + 0.12 * (dp.agreement(y, cv[:, 5])[0] - dp.agreement(y, cv[:, 4])[0]),
            0,
            0.7,
        )
    w = np.zeros(6)
    w[early] = 1.0 - rho
    w[4] = rho
    g = cv @ w
    u = cv[:, 5] - g
    c = np.column_stack([g, u, np.ones(len(y))])
    penalty = 2 * strength * np.array([1.0, 1.0, 1.0])
    center = np.array([alpha, k * alpha, 0.0])
    beta = center.copy()
    for _ in range(7):
        p = expit(b + c @ beta)
        grad = c.T @ (p - y) + penalty * (beta - center)
        if np.max(np.abs(grad)) < 1e-10:
            break
        hessian = c.T @ ((p * (1 - p))[:, None] * c) + np.diag(penalty)
        beta -= np.linalg.solve(hessian, grad)
    a, d, offset = beta
    result = w * max(a - d, 0.0)
    result[5] = max(d, 0.0)
    if mode == 3:
        offset -= float(((cv @ result) + offset).mean()) * 0.5
    return result, b + offset


def pilot(j):
    y, yt, cv, full, _, fallback = read(j)
    z0 = dp.baseline(y)
    ans = dict(zip(KEY, j[:4], strict=True))
    for label, mode in [
        ("Off65", "off"),
        ("Decision65", "local"),
        ("Fresh65", "fresh"),
        ("Always65", "always"),
    ]:
        ans[label] = risk(yt, z0 if fallback else archived(cv, full, y, mode))
    for cfg in settings():
        w, b = slopes(y, cv, *cfg)
        z = full[:, :6] @ w + b
        if cfg[-1] == 4:
            z = np.clip(z, -4, 4)
        ans[keyname(cfg)] = risk(yt, z if not fallback else z0)
    return ans


def results(d, base):
    f = d.set_index(KEY)
    unit = f.groupby(level="task").mean()
    delta = unit.sub(unit[base], axis=0)
    loo = (delta.sum() - delta) / (len(delta) - 1)
    return (
        pd.concat(
            [
                unit.mean().rename("mean"),
                f.groupby(level="B").mean().T,
                f.groupby(level="panel").mean().T,
                delta.mean().rename("delta"),
                (delta < -1e-12).sum().rename("wins"),
                loo.min().rename("loo_low"),
                loo.max().rename("loo_high"),
            ],
            axis=1,
        )
        .sort_values("mean")
        .rename_axis("model")
    )


def save(d, file, base="Off65"):
    d.to_csv(
        HERE / (file + ".csv.gz"),
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    r = results(d, base)
    r.to_csv(HERE / (file + "_summary.csv"), float_format="%.16g")
    print(r.head(6).round(6).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        rows = pd.read_csv(HERE / "scale.csv.gz")
        observed = results(rows, "Off65").reset_index()
        observed.columns = observed.columns.map(str)
        pd.testing.assert_frame_equal(
            pd.read_csv(HERE / "scale_summary.csv"),
            observed,
            check_dtype=False,
            atol=2e-10,
            rtol=2e-10,
        )
        print("scale", len(rows), len(observed))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            data = pd.DataFrame(pool.map(pilot, cases("pilot")))
        save(data, "scale")
