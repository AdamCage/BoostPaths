"""165. Isolate split selection for two parents with different parity interactions."""
from itertools import combinations
from pathlib import Path

from research.joint115 import run as source
from boostpaths import fork_kernel as kernel
from boostpaths.fork_table import coordinates
import numpy as np
import pandas as pd
from scipy.stats import t


OUT = Path("results/165")
ORDERS = (2, 3, 4)
SEEDS = range(165001, 165129)
N = 4096
MODES = ("one", "tight", "two")
FILES = ("src/boostpaths/fork_table.py", "src/boostpaths/fork_kernel.py", "src/boostpaths/branch_table.py",
         "src/boostpaths/partition_table.py", "src/boostpaths/stable_duo.py", "src/boostpaths/duo_table.py",
         "src/boostpaths/pathcontrast.py", "src/boostpaths/compact_six.py", "src/boostpaths/direction_kernel.py",
         "src/boostpaths/contrast_kernel.py", "research/joint115/run.py", "env/regularization/uv.lock")


def signature():
    files = (*FILES, "research/fork165/plan.md", "research/fork165/run.py", "results/164/manifest.json")
    return dict(n=N, orders=list(ORDERS), seeds=list(SEEDS), modes=list(MODES),
                files={p: source.hash_file(p) for p in files})


def jobs():
    return [(k, seed) for k in ORDERS for seed in SEEDS]


def entropy(p):
    return -p*np.log(p)-(1.-p)*np.log1p(-p)


def design(k, seed):
    rng = np.random.default_rng([k, seed])
    width = 2*k+1
    grid = ((np.arange(1 << width) >> np.arange(width)[:, None]) & 1).astype(np.uint8)
    x = 2.*grid-1.
    left, right = rng.permutation(np.arange(1, width)).reshape(2, k)
    parity = np.where(grid[0], x[right].prod(0), x[left].prod(0))
    p = .5+x[0]/8+parity/4
    i = rng.integers(len(p), size=N)
    y = (rng.random(N) < p[i]).astype(float)
    cols = list(combinations(range(1, width), 1))+list(combinations(range(1, width), k))
    tests = np.array([(len(v), *v, *([0]*(4-len(v)))) for v in cols], dtype=np.int32)
    masks = np.array([sum(1 << j for j in v) for v in cols])
    sizes = np.array([2 if len(v) == 1 else 16 if k == 2 else 1 << k for v in cols])
    features = kernel.features(grid, coordinates(np.full(width, 2)), np.arange(len(p)), tests)
    truth = [cols.index(tuple(sorted(z))) for z in (left, right)]
    return grid, i, y, p, tests, masks, sizes, features, truth


def fit(job):
    k, seed = job
    grid, i, y, p, tests, masks, sizes, features, truth = design(k, seed)
    parents = grid[0].astype(np.int64)
    freq = (np.bincount(parents[i], weights=y)+.5)/(np.bincount(parents[i])+1.)
    pred = freq[parents[i]]
    maps, scores = kernel.maps_and_scores(np.ascontiguousarray(features[:, i]), sizes, tests, masks,
                                          1, 2*k+1, parents[i], 2, 8, y-pred, pred*(1-pred), 4., 1., False, True)
    variants = {}
    for mode in MODES:
        ids, gain = kernel.select(scores, masks, 1, 2*k+int(mode != "tight"),
                                  mode != "one", .5*np.log1p(len(tests)))
        cell = 8*parents
        for parent, key in enumerate(ids):
            z = parents == parent
            if key >= 0:
                cell[z] += maps[key, parent, features[key, z]]
        phat = (np.bincount(cell[i], weights=y, minlength=16)+.5)/(np.bincount(cell[i], minlength=16)+1.)
        q = phat[cell]
        width = 1
        for idx in ids:
            if idx >= 0:
                width |= int(masks[idx])
        variants[mode] = dict(logloss=float(-np.mean(p*np.log(q)+(1.-p)*np.log1p(-q))),
                              found=int((ids == truth).sum()), fields=width.bit_count(), gain=float(gain),
                              proposed=ids.tolist(), raw=source.digest(q))
    return dict(k=k, seed=seed, truth=truth, bayes=float(entropy(p).mean()),
                floor=float((entropy(p).mean()+entropy(.625))/2),
                design=source.digest(i, y, p, tests), variants=variants)


def tables(rows):
    cells = []
    for job, r in zip(jobs(), rows, strict=True):
        if job != (r["k"], r["seed"]):
            raise ValueError(job)
        v = r["variants"]
        for mode in MODES:
            d = v[mode]
            if (d["fields"] > 2*r["k"]+int(mode != "tight") or d["logloss"] < r["bayes"]-1e-12
                    or d["found"] < 2 and d["logloss"] < r["floor"]-1e-12
                    or mode != "two" and d["found"] > 1 or d["gain"] > v["two"]["gain"]+1e-10):
                raise ValueError((job, mode))
            cells.append(dict(k=r["k"], mode=mode, seed=r["seed"], logloss=d["logloss"],
                              found=d["found"], gap=d["logloss"]-r["floor"], gain=d["gain"]))
    summaries = []
    for (k, mode), f in pd.DataFrame(cells).groupby(["k", "mode"]):
        gap = f.gap
        radius = t.ppf(.975, len(gap)-1)*gap.sem()
        summaries.append(dict(k=k, mode=mode, logloss=f.logloss.mean(), gap=gap.mean(), low=gap.mean()-radius,
                              high=gap.mean()+radius, below=int(sum(gap < -1e-10)), both=int(sum(f.found == 2)),
                              gain=f.gain.mean()))
    return dict(means=pd.DataFrame(summaries))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
