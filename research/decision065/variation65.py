"""Compare rank-kernel feature weights and priors for conditional replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from inputs65 import HERE, OUT, ss
from local65 import paths_local
from pilot65 import baseline, load, pilot
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from signal064 import marginal_scores
from tune65 import regularize, summarize

from boostpaths.autopair import _ranks
from boostpaths.pairboost import boundaries, encode, pair_parts
from boostpaths.prefixpair import agreement


def basis(x, y, xt, seed):
    active, cuts = boundaries(x, 8)
    data = encode(x, active, cuts)
    scores = marginal_scores(data, np.array([len(t) + 1 for t in cuts]), y)
    ranks = [(j, np.sort(x[:, j])) for j in active]
    a, b = _ranks(ranks, x), _ranks(ranks, xt)
    parts = paths_local(x, y, seed, members=2)
    result = [pair_parts(parts, xt)]
    for weights in (
        1 + scores,
        (1 + scores) ** 2,
        1 + np.maximum(0, scores - 4),
        1 + np.sqrt(scores),
    ):
        factor = np.sqrt(1.35 * weights / weights.sum())
        z = a * factor
        gram = np.exp(-cdist(z, z, "sqeuclidean")) + 0.5 * np.eye(len(y))
        inv = solve(gram, np.column_stack([2 * y - 1, np.ones(len(y))]), assume_a="pos")
        beta = inv[:, 0].sum() / inv[:, 1].sum()
        margin = beta + np.exp(-cdist(b * factor, z, "sqeuclidean")) @ (
            inv[:, 0] - beta * inv[:, 1]
        )
        result.append(2 * np.arctanh(np.clip(margin, -0.975, 0.975)))
    return np.column_stack(result)


def location(j):
    return OUT / "variation" / ("_".join(map(str, j[:4])) + ".npz")


def save(j):
    _meta, x, y, test, _yt, folds, seed = ss.real(j)
    cv = np.zeros((len(y), 6))
    final = np.zeros((len(test), 6))
    if folds:
        for i, (a, v) in enumerate(folds):
            cv[v] = basis(x[a], y[a], x[v], seed + 8192 * i)
        final = basis(x, y, test, seed + 24576)
    np.savez(location(j), cv=cv, final=final, seed=seed)


def acquire(j):
    meta, y, yt, cv, final = load(j)
    with np.load(location(j), allow_pickle=False) as f:
        assert int(f["seed"]) == meta["seed"]
        return (
            meta,
            y,
            yt,
            np.column_stack((cv, f["cv"])),
            np.column_stack((final, f["final"])),
        )


def design(x, rho, k, i):
    return np.column_stack(
        ((1 - rho) * x[:, 1] + rho * x[:, 4], x[:, i : i + 2], x[:, k])
    ) - x[:, 10, None] * np.array([1.0, 1.0, 0.0, 1.0])


def generate(y, a, z):
    b = baseline(y)
    for k in (9, 13, 14, 15, 16):
        for i in (11, 5):
            if k != 9 and i == 5:
                continue
            s, rho = agreement(y, design(a, 1, k, i) @ np.array([0.6, 0.2, 0.1, 0.2]))
            c, t = design(a, rho, k, i), design(z, rho, k, i)
            for lo, hi in ((0.75, 4), (0.5, 6)):
                alpha = lo + (1.0 - lo) * np.clip(s / hi, 0, 1)
                for kw, aw, iw in (
                    (0.2, 0.2, 0.1),
                    (0.1, 0.2, 0.1),
                    (0.3, 0.2, 0.1),
                    (0.2, 0.35, 0.15),
                    (0.2, 0.2, 0.2),
                    (0.35, 0.3, 0.2),
                    (0.3, 0.3, 0.1),
                ):
                    w = regularize(y, c, b, alpha, 8, kw=kw, aw=aw, iw=iw)
                    yield (
                        f"kernel{k}_path{i}_c{lo}_k{kw}_a{aw}_i{iw}",
                        b + t @ w[:4] + w[-1],
                    )


def calculate(j):
    meta, y, yt, cv, final = acquire(j)
    preds = (
        generate(y, cv, final)
        if not meta["fallback"]
        else [("constant", np.full(len(yt), baseline(y)))]
    )
    return [
        {
            **{k: meta[k] for k in ("panel", "task", "repeat", "B")},
            "model": name,
            "loss": np.mean(np.logaddexp(0.0, z) - yt * z),
        }
        for name, z in preds
    ]


def store(data, tag):
    data.to_csv(
        HERE / (tag + ".csv.gz"),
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
    scores.to_csv(HERE / (tag + "_summary.csv"))
    print(scores.head(10).round(6).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--cache", action="store_true")
    args = p.parse_args()
    (OUT / "variation").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.cache:
            list(pool.map(save, pilot()))
            print("cached", flush=True)
        data = pd.DataFrame(
            [r for result in pool.map(calculate, pilot()) for r in result]
        )
    store(data, "variation")
