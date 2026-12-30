"""Conditional first-screen calculation for the sign-product proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import comb, expm1, log1p
from pathlib import Path

from research.hybrid071 import run
from boostpaths.contrast import _dictionary
from boostpaths.contrast_kernel import best_products, bin_columns
import numpy as np
import pandas as pd


ROOT = Path("results/084")
WIDTHS = (8, 10, 20, 40, 80)
N, M, B = 2048, 768, 96


def exposure(p, k, probes=1):
    if not (p >= k >= 2 and probes >= 1):
        raise ValueError("Invalid width, order or search count")
    n = comb(p, k)
    return 1.0 if n <= B else -expm1(B * probes * log1p(-1/n))


def margin(dictionary, expected, target, alpha=.05):
    """Sufficient gap for a label-uniform comparison of normalized scores."""
    if not 0 < alpha < 1:
        raise ValueError("Invalid alpha")
    centered = dictionary - dictionary.mean(axis=1, keepdims=True)
    variance = (centered**2).mean(axis=1)
    if variance[target] <= 0:
        return -np.inf
    mean = np.abs(centered @ expected / len(expected))
    error = np.sqrt(2 * variance * np.log(2 * len(dictionary) / alpha) / len(expected))
    compare = (variance > 0) & (np.arange(len(dictionary)) != target)
    inflation = np.sqrt(np.maximum(1., variance[target]/variance[compare]))
    return mean[target] - error[target] - np.max(inflation*(mean+error)[compare], initial=0.)


def work(case):
    width, repeat = case
    rng = np.random.default_rng([84011, width, repeat])
    x = rng.normal(size=(N, width))
    cols = rng.permutation(width)
    flip = rng.random(N) < .1
    seed = int(rng.integers(2**30))
    first, extra = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    ids = first.choice(N, N, replace=False)[:M]
    active = np.arange(width)
    extra.permutation(active)
    candidates = _dictionary(extra, active, 4, B)
    bins, thresholds = bin_columns(x, 64)
    cuts = []
    for j in active:
        mass = np.bincount(bins[j], minlength=len(thresholds[j])+1).cumsum()[:-1]
        cuts.append(thresholds[j][np.argmin(abs(mass-N/2))])
    signs = np.ascontiguousarray(np.where(x[ids] > cuts, 1, -1).T, dtype=np.int8)
    rows = []
    for order in (3, 4):
        groups = candidates[(candidates >= 0).sum(axis=1) == order]
        unique = np.unique(groups, axis=0)
        truth = np.sort(cols[:order])
        included = (unique[:, :order] == truth).all(axis=1).any()
        modified = groups.copy()
        if not included:
            modified[-1, :order] = truth
        comparison = np.unique(modified[:, :order], axis=0)
        target = np.flatnonzero((comparison == truth).all(axis=1))[0]
        dictionary = np.prod(signs[comparison], axis=1)
        for shift in (0., .65):
            threshold = shift * (-1.)**np.arange(order)
            latent = np.prod(np.where(x[:, cols[:order]] > threshold, 1, -1), axis=1)
            y = np.logical_xor(latent > 0, flip).astype(float)
            # Same initial smoothed probability and constant Hessian as PulsePath.
            p = (y.sum()+0.5)/(N+1)
            residual = y[ids]-p
            h = np.full(M, max(1e-6, p*(1-p)))

            def picked(g):
                winner = best_products(signs, g, residual, h, 6.)[order-2]
                return np.array_equal(g[winner, :order], truth)

            natural = picked(groups)
            injected = picked(modified)
            gap = margin(dictionary, 0.8*latent[ids], target)
            if (natural and not included) or (included and natural != injected):
                raise ValueError("Inconsistent inclusion")
            rows.append(dict(width=width, order=order, shift=shift, repeat=repeat,
                             expected=exposure(width, order), expected_30=exposure(width, order, 30),
                             included=int(included), natural=int(natural), injected=int(injected),
                             correlation=np.mean(dictionary[target]*latent[ids]),
                             certified=int(gap > 0), violation=int(gap > 0 and not injected),
                             unique=len(comparison), gap=gap, seed=seed))
    return rows


def summary(df):
    key = ["width", "order", "shift"]
    if len(df) != 1280 or df.duplicated(key+["repeat"]).any() or (df.natural > df.included).any():
        raise ValueError("Invalid runs")
    for (width, order, _), group in df.groupby(key):
        if set(group["repeat"]) != set(range(64)):
            raise ValueError("Missing repeats")
        np.testing.assert_allclose(group.expected, exposure(int(width), int(order)), atol=1e-12)
        np.testing.assert_array_equal(group.violation, group.certified*(1-group.injected))
        np.testing.assert_array_equal(group.certified, group.gap > 0)
    return df.drop(columns=["repeat", "seed"]).groupby(key, as_index=False).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    file = ROOT / "screen.csv"
    if args.build or args.replay:
        with ProcessPoolExecutor(4) as pool:
            jobs = [(width, i) for width in WIDTHS for i in range(64)]
            df = pd.DataFrame([r for part in pool.map(work, jobs) for r in part])
        blob = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            file.write_bytes(blob)
        elif file.read_bytes() != blob:
            raise ValueError("Replay mismatch")
    report = summary(pd.read_csv(file))
    blob = report.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if args.build:
        (ROOT / "summary.csv").write_bytes(blob)
    elif (ROOT / "summary.csv").read_bytes() != blob:
        raise ValueError("Changed summaries")
    print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
