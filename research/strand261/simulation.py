"""Conditional Monte Carlo check of grouped variance-component recovery."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from boostpaths.strand_paths.moments import moments
from boostpaths.strand_paths.solver import components
from research.capped246.ledger import ROOT, require, save


PLAN = Path(__file__).with_suffix(".md")
PLAN_SHA = "98c77bc6087ba387eb964a70271f9d17d2ae49ba2e946bfab55006c6a5061df9"
CSV = ROOT / "results/261/simulation.csv"
SEED, REPEATS, GROUPS, NEW = 261037, 384, 1536, 4096
SCENARIOS = ("null", "signal")
METHODS = ("full", "unique", "diagonal", "diagonal_unique", "rows", "grand", "grand_center",
           "zero", "truth")
KEYS = ("A", "B", "D", "H", "N")
WIDTHS = np.array([24, 24, 8, 192, 96])


def check_plan():
    parts = PLAN.read_bytes().replace(b"\r\n", b"\n").split("## Интерпретация результатов".encode())
    require(len(parts) == 2 and sha256(parts[0]).hexdigest() == PLAN_SHA, "Changed simulation plan")


def _keys(rng, n):
    p = np.arange(1, 25)**(-.65)
    a, proxy = rng.choice(24, size=(2, n), p=p/p.sum())
    b = np.where(rng.random(n) < .85, a, proxy)
    d = rng.integers(8, size=n)
    return np.column_stack((a, b, d, 8*a+d, rng.integers(96, size=n), 23-a))


def design():
    rng = np.random.Generator(np.random.PCG64(SEED))
    keys, new = _keys(rng, GROUPS), _keys(rng, NEW)
    sizes = rng.permutation(np.tile([1, 2, 4, 8], GROUPS//4))
    return keys, new, np.repeat(np.arange(GROUPS), sizes)


def draw(r):
    rng = np.random.Generator(np.random.PCG64([SEED, 1+r]))
    signs = 2*rng.integers(2, size=216)-1
    return signs[:24], signs[24:], rng.random(GROUPS)


def probability(keys, u, v, scenario):
    if scenario == "null":
        return np.full(len(keys), .5)
    require(scenario == "signal", "Unknown scenario")
    return .5 + .18*u[keys[:, 0]] + .14*v[keys[:, 3]]


class Grand:
    """Intercept-only projection on ordered pairs of distinct groups."""
    def __init__(self, keys):
        self.keys = keys
        self.size = len(keys)*(len(keys)-1)

        def pairs(x):
            counts = np.bincount(x)
            return counts @ (counts-1)

        counts = np.array([pairs(x) for x in keys.T])
        joint = [[pairs(x*(y.max()+1)+y) for y in keys.T] for x in keys.T]
        self.mean = counts / self.size
        self.gram = np.asarray(joint) - np.outer(counts, counts)/self.size

    def rhs(self, y):
        sums = [np.bincount(x, y) for x in self.keys.T]
        diag = y @ y
        return np.array([s @ s for s in sums]) - diag - self.mean*(y.sum()**2-diag)


class Decoder:
    """Shared group-level linear decoder, independent of how each estimate was obtained."""
    def __init__(self, keys, new):
        self.block = np.repeat(np.arange(len(KEYS)), WIDTHS)
        offset = np.cumsum(WIDTHS)-WIDTHS
        self.train = keys[:, :5] + offset
        self.new = new[:, :5] + offset
        cols = len(self.block)
        x = np.zeros((len(keys), cols))
        x[np.arange(len(keys))[:, None], self.train] = 1.
        self.center = x.mean(axis=0)
        x -= self.center
        self.gram = x.T @ x

    def response(self, y):
        return np.bincount(self.train.ravel(), np.repeat(y-y.mean(), 5), minlength=len(self.block))

    def predict(self, mean, rhs, theta):
        use = theta[self.block] > 0.
        beta = np.zeros(len(use))
        if use.any():
            a = self.gram[np.ix_(use, use)]
            a.flat[::len(a)+1] += .25/theta[self.block[use]]
            beta[use] = solve(a, rhs[use], assume_a="pos")
        return np.clip(mean-self.center @ beta+beta[self.new].sum(axis=1), 0., 1.)


def estimates(keys, ids, y, grand, truth):
    codes, response = keys[ids], y[ids]
    gram, rhs = moments(codes, response, ids)
    naive, naive_rhs = moments(codes, response, np.arange(len(ids)))
    p = y.mean()

    def fit(a, b, prevalence=p, diagonal=False):
        theta, _ = components(a, b, prevalence, diagonal=diagonal)
        if len(theta) == 6:
            theta[0] += theta[-1]
        return theta[:5]

    return dict(full=fit(gram, rhs), unique=fit(gram[:5, :5], rhs[:5]),
                diagonal=fit(gram, rhs, diagonal=True),
                diagonal_unique=fit(gram[:5, :5], rhs[:5], diagonal=True),
                rows=fit(naive, naive_rhs, response.mean()),
                grand=fit(grand.gram, grand.rhs(y)),
                grand_center=fit(grand.gram, grand.rhs(y-.5)), zero=np.zeros(5), truth=truth)


def measure(keys, new, ids, grand, decoder, scenario, r):
    u, v, uniforms = draw(r)
    y = (uniforms < probability(keys, u, v, scenario)).astype(float)
    target = probability(new, u, v, scenario)
    truth = np.array([.18**2, 0., 0., .14**2, 0.]) if scenario == "signal" else np.zeros(5)
    rhs = decoder.response(y)
    results = []
    methods = estimates(keys, ids, y, grand, truth)
    for name in METHODS:
        theta = methods[name]
        pred = decoder.predict(y.mean(), rhs, theta)
        results.append([*theta, float(theta.sum() > 0), np.abs(theta-truth).sum(),
                        np.square(pred-target).mean()])
    return results


def summary(scenario, runs):
    require(runs.shape == (REPEATS, len(METHODS), 8) and np.isfinite(runs).all(), "Simulation results")
    for i, method in enumerate(METHODS):
        values = runs[:, i]
        row = dict(scenario=scenario, method=method, repeats=REPEATS)
        for key, v in zip((*KEYS, "active_rate"), values.mean(0)[:6], strict=True):
            row[key] = f"{v:.12f}"
        for k, key in ((6, "l1"), (7, "regret")):
            for label, x in ((key, values[:, k]), ("delta_"+key, values[:, k]-runs[:, 0, k])):
                row[label] = f"{x.mean():.12f}"
                row["se_"+label] = f"{x.std(ddof=1)/np.sqrt(REPEATS):.12f}"
        yield dict(**row, plan_sha256=PLAN_SHA)


def run(check=False):
    check_plan()
    start = process_time()
    keys, new, ids = design()
    rows = []
    with threadpool_limits(limits=1):
        grand, decoder = Grand(keys), Decoder(keys, new)
        for scenario in SCENARIOS:
            runs = [measure(keys, new, ids, grand, decoder, scenario, r) for r in range(REPEATS)]
            rows.extend(summary(scenario, np.asarray(runs)))
            print(scenario, REPEATS, "CPU seconds", round(process_time()-start, 2), flush=True)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    blob = stream.getvalue().encode("ascii")
    check_plan()
    if check:
        require(CSV.read_bytes() == blob, "Changed simulation results")
    else:
        CSV.parent.mkdir(parents=True, exist_ok=True)
        save(CSV, blob)
    print("SHA-256", sha256(blob).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Repeat all draws and compare CSV bytes")
    run(**vars(parser.parse_args()))
