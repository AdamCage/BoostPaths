"""Calibration pilot. Model design is trained exclusively on the training OOF matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from inputs65 import HERE
from pilot65 import baseline, load, pilot
from scipy.optimize import minimize
from scipy.special import expit

from boostpaths.autopair import combine, replay_decision
from boostpaths.prefixpair import agreement


def prepare(columns, rho, first, component=5):
    return np.column_stack(
        (
            (1 - rho) * columns[:, first] + rho * columns[:, 4],
            columns[:, component : component + 2],
            columns[:, 9],
        )
    )


def center(xx, z):
    return xx - z[:, 10, None] * np.array([1.0, 1.0, 0.0, 1.0])


def regularize(y, x, offset, alpha, scale, extra=8.0, kw=0.2, aw=0.2, iw=0.1):
    design = np.column_stack([x, np.ones(len(y))])
    template = np.array([1 - aw - kw, aw, iw, kw, 0.0]) * alpha
    penalty = np.eye(5)
    penalty[0] = [1, 1, 0, 1, 0]
    penalty = penalty.T @ np.diag([scale, extra, extra, extra, extra]) @ penalty

    def objective(w):
        logits = design @ w + offset
        diff = w - template
        v = penalty @ diff
        return (np.logaddexp(0.0, logits) - y * logits).sum() + v @ diff, design.T @ (
            expit(logits) - y
        ) + 2 * v

    w = minimize(
        objective,
        template,
        jac=True,
        bounds=[(0, None)] * 4 + [(None, None)],
        options={"ftol": 1e-14, "gtol": 1e-9, "maxls": 60},
    ).x
    g = objective(w)[1]
    g[:4] = np.where(w[:4] > 1e-12, g[:4], np.minimum(0.0, g[:4]))
    assert np.abs(g).max() < 2e-5
    return w


def variants(y, a, z):
    b = baseline(y)
    yes = replay_decision(y, a[:, 5] + a[:, 6], a[:, 7] + a[:, 8])[2]
    for name, i in [("PrefixPair", 5 + 2 * yes), ("Fresh", 5), ("Always", 7)]:
        s, rho = agreement(y, prepare(a, 1, 1, i) @ np.array([0.6, 0.2, 0.1, 0.2]))
        w = combine(prepare(a, rho, 1, i), y)
        yield name, prepare(z, rho, 1, i) @ w[:-1] + w[-1]
    s, rho = agreement(y, prepare(a, 1, 1) @ np.array([0.6, 0.2, 0.1, 0.2]))
    for centered in (0, 1):
        for early in (0, 1, 2):
            c, t = prepare(a, rho, early), prepare(z, rho, early)
            offset = b if centered else 0.0
            if centered:
                c, t = center(c, a), center(t, z)
            for reg in (2, 8, 16):
                for lo, hi in [(1, 4), (0, 2), (0, 4), (0.5, 4), (0.75, 4), (0.5, 6)]:
                    alpha = lo + (1 - lo) * np.clip(s / hi, 0.0, 1.0)
                    w = regularize(y, c, offset, alpha, reg)
                    yield (
                        f"c{centered}_e{32 * 2**early}_r{reg}_lo{lo}_h{hi}",
                        offset + t @ w[:4] + w[-1],
                    )


def calculate(j):
    meta, y, yt, cv, final = load(j)
    if not meta["fallback"]:
        preds = variants(y, cv, final)
    else:
        preds = [("constant", np.full(len(yt), baseline(y)))]
    return [
        {
            **{k: meta[k] for k in ("panel", "task", "repeat", "B")},
            "model": name,
            "loss": np.mean(np.logaddexp(0.0, z) - yt * z),
        }
        for name, z in preds
    ]


def summarize(data):
    cols = ["panel", "task", "repeat", "B"]
    z = data.pivot(index=cols, columns="model", values="loss")
    if "constant" in z:
        c = z.pop("constant")
        z = z.T.fillna(c).T
    assert np.isfinite(z).all().all()
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        rows = []
        for i, b in enumerate(pool.map(calculate, pilot()), 1):
            rows.extend(b)
            if i % 100 == 0:
                print(i, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(
        HERE / "tune.csv.gz",
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    z = summarize(data)
    scores = pd.concat(
        [
            z.mean().rename("mean"),
            z.groupby(level="B").mean().T,
            z.groupby(level="panel").mean().T,
        ],
        axis=1,
    ).sort_values("mean")
    scores.to_csv(HERE / "tune_summary.csv")
    print(scores.head(8).round(6))
    print(scores.loc[["PrefixPair", "Fresh", "Always"]].round(6))
