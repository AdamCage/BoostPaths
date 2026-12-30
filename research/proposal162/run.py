"""162. Probability of offering and recovering the informative pair at the root."""
from math import ceil, comb, exp
from pathlib import Path

from research.joint115 import run as source
from boostpaths.duo_table import PATHS, _choose, _pairs, _product
import numpy as np
import pandas as pd


OUT = Path("results/162")
N, M = 6144, 1536
WIDTHS = (5, 9, 32, 128)
SEEDS = range(162001, 162257)
SMALL, EPS = .21, .078


def jobs():
    return [(w, s) for w in WIDTHS for s in SEEDS]


def signature():
    files = ("research/proposal162/run.py", "research/proposal162/plan.md",
             "src/boostpaths/duo_table.py", "src/boostpaths/branch_table.py",
             "src/boostpaths/partition_table.py", "research/joint115/run.py",
             "results/159/protocol.json", "env/regularization/uv.lock")
    return dict(n=N, pilot=M, widths=list(WIDTHS), seeds=list(SEEDS),
                minimum=SMALL, eps=EPS, files={f: source.hash_file(f) for f in files})


def bounds(w):
    count = comb(w, 2)
    beta = 4*count*(exp(-2*N*(.25-SMALL)**2)+2*exp(-2*N*SMALL*EPS**2))
    skip = exp(-M*(.32-.18)**2/2)+2*(count-1)*exp(-M*.18**2/2)
    return dict(probability=8/count, beta=beta, miss=skip, lower=1-beta-skip)


def nominee(x, b):
    """Use a strict upper triangle. b is the signed label in {-1,+1}."""
    cross = (x*b) @ x.T
    i, j = np.triu_indices(len(x), k=1)
    k = np.argmax(abs(cross[i, j]))
    return int(i[k]), int(j[k])


def certificate(x, y, target):
    """All four cell sizes and frequencies via first and second sign moments."""
    n = len(y)
    i, j = np.triu_indices(len(x), k=1)
    z = x.sum(1)
    cross = (x @ x.T)[i, j]
    weight = x*y
    freq = weight.sum(1)
    both = (weight @ x.T)[i, j]
    smallest, largest = 1., 0.
    target_id = (i == target[0]) & (j == target[1])
    for a in (-1, 1):
        for b in (-1, 1):
            count = (n+a*z[i]+b*z[j]+a*b*cross)/4
            mass = (y.sum()+a*freq[i]+b*freq[j]+a*b*both)/4
            truth = .5+.16*a*b*target_id
            smallest = min(smallest, float(count.min()/n))
            largest = max(largest, float(abs(mass/np.maximum(count, 1)-truth).max()))
    return smallest, largest


def select(grid, y, singles, pairs):
    w = len(grid)
    joint = [_product(grid[a], grid[b], 2, 2) for a, b in pairs]
    bins = np.vstack([grid, *joint])
    sizes = np.r_[np.full(w, 2), np.full(len(pairs), 16)]
    choices = np.r_[singles, np.arange(w, len(bins))]
    p = (y.sum()+.5)/(len(y)+1.)
    fanout, ridge, _, guard, nominal = PATHS[2]
    col, _, _ = _choose(bins, sizes, choices, np.zeros(len(y), np.int64), 1, fanout[0],
                        y-p, np.full(len(y), p*(1.-p)), ridge, guard, nominal, True)
    return tuple(sorted(pairs[col-w])) if col >= w else (int(col),)


def fit(job):
    w, s = job
    rng = np.random.default_rng([s, w])
    chosen = rng.permutation(w)[:5]
    x = 2.*rng.integers(0, 2, (w, N), dtype=np.int8)-1.
    u = np.cumprod(x[chosen], axis=0)
    y = (rng.random(N) < .5+.16*u[1]+.07*u[2]+.055*u[3]+.19*u[4]).astype(float)
    target = tuple(sorted(map(int, chosen[:2])))
    smallest, largest = certificate(x, y, target)
    seed = s+2
    order = np.random.default_rng(seed)
    ids = order.permutation(N)
    grid = np.ascontiguousarray((x[:, ids] > 0).astype(np.uint8))
    if np.any(grid.max(1) == grid.min(1)):
        raise ValueError("Constant column")
    singles = order.permutation(w)[:min(32, ceil(.85*w))]
    original = _pairs(singles, np.random.default_rng([seed, 157]))
    natural = [tuple(sorted(map(int, pair))) for pair in original]
    extended = original.copy()
    extra = nominee(x[:, ids[:M]], 2*y[ids[:M]]-1)
    if extra not in natural:
        extended[-1] = extra
    return dict(width=w, seed=s, minimum=smallest, deviation=largest,
                certified=smallest >= SMALL and largest <= EPS,
                offered=target in natural, selected=select(grid, y[ids], singles, original) == target,
                detected=extra == target, guided=select(grid, y[ids], singles, extended) == target,
                design=source.digest(x, y, chosen, ids, singles, original, extended))


def tables(rows):
    for job, r in zip(jobs(), rows, strict=True):
        if (job != (r["width"], r["seed"]) or r["selected"] > r["offered"]
                or r["certified"] and (r["offered"] != r["selected"] or r["detected"] > r["guided"])):
            raise ValueError(job)
    results = []
    for w in WIDTHS:
        frame = pd.DataFrame([r for r in rows if r["width"] == w])
        results.append(dict(width=w, trials=len(frame), **bounds(w), minimum=frame.minimum.min(),
                            deviation=frame.deviation.max(), **{k: frame[k].sum() for k in (
                                "offered", "selected", "detected", "guided", "certified")}))
    return dict(means=pd.DataFrame(results))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
