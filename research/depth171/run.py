"""171. An unconstrained first level and an information bound for the full split dictionary."""
from itertools import combinations
from pathlib import Path

from research.fork165.run import FILES, source, entropy
from boostpaths.fork_table import ForkTable, coordinates, dictionary, kernel, ARITY
import numpy as np
import pandas as pd
from scipy.stats import t


OUT = Path("results/171")
SEEDS = range(171001, 171257)
MODES = ("one", "small", "two", "complete", "axis")
REPEAT = 8


def signature():
    files = (*FILES, "research/fork165/run.py", "research/depth171/plan.md",
             "research/depth171/run.py", "results/165/protocol.json")
    return dict(seeds=list(SEEDS), modes=list(MODES), repeat=REPEAT,
                files={f: source.hash_file(f) for f in files})


def jobs():
    return list(SEEDS)


def design(seed):
    rng = np.random.default_rng(seed)
    roles = rng.permutation(5)
    grid = ((np.arange(1024) >> (2*np.arange(5)[:, None])) & 3).astype(np.uint8)
    s, a, b, c, d = (2.*np.isin(grid, [0, 3])-1.)[roles]
    p = .5+.18*s+.24*np.where(s < 0, a*b, c*d)
    y = (rng.random(REPEAT*len(p)) < np.tile(p, REPEAT)).astype(float)
    return grid, roles, p, y


def bound(p):
    cube = p.reshape((4,)*5)
    return min(entropy(cube.mean(axis=j)).mean() for j in range(5))


def learn(seed, grid, p, y, roles, mode):
    sizes = np.full(5, 4)
    coords = coordinates(sizes)
    tests, masks, bins = dictionary(np.arange(5), sizes, [seed, 0, 165],
                                     "axis" if mode == "axis" else "surface")
    pairs = {tuple(z[1:3]) for z in tests if z[0] == 2}
    if mode == "complete":
        new = sorted(set(combinations(range(5), 2))-pairs)
        tests = np.vstack([tests, np.asarray([(2, a, b, 0, 0) for a, b in new], np.int32)])
        masks = np.r_[masks, [(1 << a)+(1 << b) for a, b in new]]
        bins = np.r_[bins, [16]*len(new)]
        pairs.update(new)
    covered = sum(tuple(sorted(v)) in pairs for v in (roles[1:3], roles[3:]))
    g, h = y-.5, np.full(len(y), .25)
    features = kernel.features(grid, coords, np.arange(len(y)) % len(p), tests)
    nodes, routes, fanout = kernel.grow(features, bins, tests, masks, 4 if mode == "small" else 5, g, h,
                                       np.array([8, 8], np.int64), 4., 1., False, True, mode != "one",
                                       .5*np.log1p(len(tests)))
    leaf = kernel.leaves(grid, coords, nodes, routes, fanout)
    values = kernel.refit(np.tile(leaf, REPEAT), fanout, g, h, 4., 1.)
    fields = np.array(sorted({int(v) for z in nodes for v in z[1:1+ARITY[z[0]]]}), np.int64)
    table = ForkTable(nodes, routes, fanout, values, fields, coords)
    raw = table.predict(grid, sizes)
    names = {(z["family"], z["columns"]) for z in table.describe() if z["level"] == 1}
    return dict(logloss=float(np.mean(np.logaddexp(0., raw)-p*raw)), covered=covered, fields=len(fields),
                second=len(names), root=next(table.describe())["family"], raw=source.digest(raw))


def fit(seed):
    grid, roles, p, y = design(seed)
    return dict(seed=seed, data=source.digest(roles, p, y), bayes=float(entropy(p).mean()),
                floor=float(bound(p)), results={m: learn(seed, grid, p, y, roles, m) for m in MODES})


def tables(rows):
    points = []
    for seed, r in zip(SEEDS, rows, strict=True):
        if r["seed"] != seed or set(r["results"]) != set(MODES):
            raise ValueError("Invalid run")
        for mode, v in r["results"].items():
            loss = v["logloss"]
            if (loss < r["bayes"]-1e-12 or v["fields"] > 5-int(mode == "small")
                    or v["second"] > 2-int(mode == "one")
                    or (v["second"] < 2 or v["fields"] < 5 or mode == "axis") and loss < r["floor"]-1e-12):
                raise ValueError((seed, mode, v))
            points.append(dict(mode=mode, seed=seed, covered=v["covered"], switched=v["second"] == 2,
                               logloss=loss, gap=loss-r["floor"], below=loss < r["floor"]-1e-10))
    data = pd.DataFrame(points)

    def report(keys):
        out = []
        for label, group in data.groupby(keys):
            delta = group.gap
            half = t.ppf(.975, len(delta)-1)*delta.sem()
            out.append(dict(zip(keys, label, strict=True), n=len(delta), switched=int(group.switched.sum()),
                            logloss=group.logloss.mean(), gap=delta.mean(), low=delta.mean()-half,
                            high=delta.mean()+half, below=int(group.below.sum())))
        return pd.DataFrame(out)

    return dict(means=report(["mode"]), coverage=report(["mode", "covered"]))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
