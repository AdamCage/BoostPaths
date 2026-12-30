"""Population gaps, a correlated counterexample and empirical recovery at known supports."""
import argparse
from itertools import product
from math import exp, prod, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from boostpaths.compact_kernel import move_cuts

OUT = Path("results/091")
LEVELS = 8
REPS = 256


def population(cuts, true, rho):
    """Absolute covariance between a sign product and Y divided by its regularized SD."""
    e = 1 - 2*(np.asarray(cuts)+1)/LEVELS
    t = 1 - 2*(np.asarray(true)+1)/LEVELS
    mean = prod(e)
    cross = prod(1-abs(e-t))
    return .4 * abs(cross - mean*prod(t)) / sqrt(1 - mean**2 + rho)


def population_gaps(true, rho):
    current = [3]*len(true)
    gaps = []
    for j in range(len(true)):
        scores = []
        for threshold in range(LEVELS-1):
            current[j] = threshold
            scores.append(population(current, true, rho))
        if np.argmax(scores) != true[j]:
            raise ArithmeticError("Unexpected coordinate maximizer")
        current[j] = true[j]
        gaps.append(scores[true[j]]-max(s for i, s in enumerate(scores) if i != true[j]))
    return np.array(gaps)


def certificate(n, k, gap, rho):
    """Union bound in the accompanying note. Returns 0 when the bound is vacuous."""
    # Keep every candidate feasible at the empirical 10% support threshold.
    lo, hi = 0., .05
    for _ in range(60):
        eps = (lo+hi)/2
        d = 1-(.75+eps)**2+rho
        err = eps*(3/sqrt(d)+1/d**1.5)
        if gap-2*err > sqrt(.25e-10/n):
            lo = eps
        else:
            hi = eps
    return max(0., 1-2*(3*k*(LEVELS-1)+1)*exp(-n*lo*lo/2))


def trial(k, n, rep):
    true = np.array([1, 5, 1, 5])[:k]
    rng = np.random.default_rng([91001, k, n, rep])
    x = rng.integers(LEVELS, size=(k, n), dtype=np.uint8)
    signal = np.prod(np.where(x > true[:, None], 1, -1), axis=0)
    r = signal*np.where(rng.random(n) < .1, -.5, .5)
    params = (x, np.full(k, LEVELS-1), np.arange(n), np.arange(k),
              np.full(k, 3), r, np.full(n, .25), 6.)
    records = []
    for cycles in (1, 2):
        cuts, base, gain = move_cuts(*params, cycles)
        error = .5*(1-prod(1 - 2*abs(cuts-true)/LEVELS))
        records.append(dict(k=k, n=n, rep=rep, passes=cycles, exact=int(np.array_equal(cuts, true)),
                            error=error, gain=gain-base, cuts=" ".join(map(str, cuts))))
    return records


def dependent():
    x = np.arange(4)
    signs = np.where(x[None, :] > x[:3, None], 1., -1.)
    products = signs[:, None, :, None]*signs[None, :, None, :]
    p = .5*np.eye(4)/4+.5/16
    y = .5+.4*products[0, 0]
    mean = (p*products).sum(axis=(2, 3))
    cov = ((y-(p*y).sum()) * p * products).sum(axis=(2, 3))
    return cov**2/(1-mean**2+.01)


def compute():
    trials, gaps = [], []
    for k, n in product((2, 3, 4), (512, 2048, 8192)):
        true = [1, 5, 1, 5][:k]
        rho = 24/n
        margins = population_gaps(true, rho)
        gaps.append(dict(k=k, n=n, gap=min(margins), first=margins[0], last=margins[-1],
                         lower=certificate(n, k, min(margins), rho)))
        for rep in range(REPS):
            trials.extend(trial(k, n, rep))
    data = pd.DataFrame(trials)
    metrics = data.groupby(["k", "n", "passes"], as_index=False).agg(
        recovered=("exact", "sum"), trials=("exact", "size"), error=("error", "mean"),
        gain=("gain", "mean"))
    metrics = metrics.merge(pd.DataFrame(gaps), on=["k", "n"], validate="many_to_one")
    return {"runs": data, "recovery": metrics, "dependent": pd.DataFrame(dependent())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for name, df in compute().items():
        path = OUT / (name+".csv")
        blob = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Different table {path}")
        if name != "runs":
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
