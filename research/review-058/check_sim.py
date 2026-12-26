"""Exploratory audit of 055–057 and a depth-two extension of 058.

Run from the root with PYTHONPATH=src in env/regularization.
Reads frozen data. Writes only sim_*.csv alongside this script.
"""
import csv
import gzip
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from boostpaths import noise_kernel, noise_tree


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "results"
WORLDS = ("null", "linear", "interaction", "additive", "rare", "proxy")
MODES = ("adaptive", "adaptive_independent", "adaptive_uniform",
         "adaptive_quadratic", "fixed_wide", "fixed_mid")
STEPS = (5, 20, 40, 80)


def save(name, rows):
    with (OUT / f"sim_{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stumps():
    with gzip.open(ROOT / "055/paths.jsonl.gz") as source:
        paths = {(a["repeat"], a["world"], a["method"]): a for a in map(json.loads, source)}
    assert len(paths) == 4096
    records = []
    for (r, world, method), row in paths.items():
        if "_at" not in method:
            continue
        t = int(method.split("_at")[1])
        ref = paths[r, world, "standard"]
        a, b = row["choices"], ref["choices"]
        assert a[:t-1] == b[:t-1]
        if a[t-1] == b[t-1]:
            assert a == b
            continue
        records.append(dict(repeat=r, world=world, method=method, t=t,
                            swap=a[t-1:t+1] == b[t-1:t+1][::-1],
                            same_tail=a[t+1:] == b[t+1:],
                            same_bag=sorted(a) == sorted(b),
                            now=abs(row[f"loss{t}"] - ref[f"loss{t}"]),
                            end=abs(row["loss40"] - ref["loss40"])))
    assert len(records) == 251
    save("stumps", records)
    for label, rows in (("all", records),
                        ("same bag", [r for r in records if r["same_bag"]]),
                        ("different", [r for r in records if not r["same_bag"]])):
        print(label, len(rows), "histories", len({r["repeat"] for r in rows}),
              "unchanged tail after swap", sum(r["swap"] and r["same_tail"] for r in rows),
              "sum absolute deltas", *(sum(r[k] for r in rows) for k in ("now", "end")))


def histories(stage):
    out = {}
    with gzip.open(ROOT / f"0{stage}/histories.jsonl.gz") as source:
        for block in map(json.loads, source):
            i = WORLDS.index(block["world"])
            r = block["repeat"]
            for row in block["rows"]:
                if row["n"] != 128:
                    continue
                key = row["method"], row["step"]
                if key not in out:
                    out[key] = np.full((6, 64, 2), np.nan)
                j = (10, 100).index(row["d"])
                assert np.isnan(out[key][i, r, j])
                out[key][i, r, j] = row["loss"]
    assert all(np.isfinite(arr).all() for arr in out.values())
    return out


def estimate(a):
    assert a.shape == (6, 64)
    return a.mean(), np.sqrt(a.var(axis=1, ddof=1).sum() / 64) / 6


def lengths():
    past, now = histories(56), histories(57)
    # One common method and length fixed by the 056 mean across all six worlds.
    ref = min(past.keys() & now.keys(), key=lambda key: (past[key].mean(), key))
    print("Selected on 056", ref, past[ref].mean(), now[ref].mean())
    rows = []
    cutoff = ndtri(1 - .025 / (len(MODES) * len(STEPS)))
    for m, k in product(MODES, STEPS):
        diff = now[m, k] - now[ref]
        avg = diff.mean(axis=-1)
        mu, se = estimate(avg)
        interaction, se_i = estimate(diff[:, :, 1] - diff[:, :, 0])
        leave = (avg.sum() - avg.sum(axis=1)) / (5 * 64)
        rows.append(dict(method=m, step=k, reference=ref[0], reference_step=ref[1],
                         loss=now[m, k].mean(), delta=mu, se=se,
                         lower24=mu - cutoff * se, upper24=mu + cutoff * se,
                         d10=diff[:, :, 0].mean(), d100=diff[:, :, 1].mean(),
                         dim_interaction=interaction, dim_interaction_se=se_i,
                         leave_min=leave.min(), leave_max=leave.max(),
                         **dict(zip(WORLDS, avg.mean(axis=1), strict=True))))
    save("lengths", rows)
    print("Min lower24", min(r["lower24"] for r in rows),
          "min leave-one-world-out", min(r["leave_min"] for r in rows))


def rare():
    rows = []
    for stage in (56, 57):
        with gzip.open(ROOT / f"0{stage}/histories.jsonl.gz") as source:
            for block in map(json.loads, source):
                if block["world"] != "rare":
                    continue
                key = "shared" if stage == 56 else "adaptive"
                row, = (r for r in block["rows"] if r["method"] == key and r["d"] == 10
                        and r["n"] == 128 and r["step"] == 40)
                p = row["events"] / 128
                # With no ties, lower empirical 1/16 quantiles give groups of 8.
                # Reconstruct the training sample independently of the project generator.
                rng = np.random.default_rng(stage * 1_000_000 + 400 + row["repeat"])
                x = rng.normal(size=(2048 + 16384, 100))
                is_hot = x[:2048, 0] > 1.2815515655446004
                y = rng.random(2048) < .01 + .40 * is_hot
                assert y[:128].sum() == row["events"]
                grid = np.arange(8, 128, 8)
                valid = grid[(grid >= 10) & (grid <= 118) &
                             (np.minimum(grid, 128 - grid) * p * (1 - p) >= 1)]
                hot = is_hot[:128].sum()
                smallest = valid.min() if len(valid) else None
                rows.append(dict(stage=stage, repeat=row["repeat"], events=row["events"],
                                 observed_hot=hot, min_rows=smallest,
                                 admits16=16 in valid, exact_hot=hot in valid,
                                 min_above_hot=bool(len(valid) and smallest > hot),
                                 constant=row["constant"]))
        subset = [r for r in rows if r["stage"] == stage]
        assert len(subset) == 64
        print(stage, {k: sum(r[k] for r in subset)
                      for k in ("admits16", "exact_hot", "min_above_hot", "constant")},
              "impossible", sum(r["min_rows"] is None for r in subset))
    save("rare", rows)


def theory(a, b, c):
    # Standardized Gaussian thresholds for A at the root and B after A.
    u = 8 * (b*b - a*a) / math.sqrt(128 * (a*a + b*b))
    v = 4 * (c*c - b*b) / math.sqrt(64 * (b*b + c*c))
    rho = -b*b / math.sqrt(2 * (a*a + b*b) * (b*b + c*c))
    p, f = ndtr(-u), ndtr(-v)
    joint = quad(lambda x: math.exp(-x*x/2) / math.sqrt(2 * math.pi) *
                 ndtr((rho*x - v) / math.sqrt(1 - rho*rho)), u, math.inf,
                 epsabs=1e-13, epsrel=1e-13)[0]
    d = joint - p*f

    def j(t):
        return sum(math.log(math.cosh(.07*(a + s*t)/11)) for s in (-1, 1)) / 2

    return np.array([p, joint / p, f, d * (j(b) - j(c) - .14*.2*b/11),
                     d * (j(b) - j(c) + .14*.2*c/11)])


@njit
def tree_trials(x, y, trials, rng, redraw):
    # Original _grow, no reimplementation of the shared-noise algorithm.
    # In the control, reuse the root and resample only the second-level noise.
    n = len(y)
    features = np.empty(7, np.int32)
    borders = np.empty(7, np.uint8)
    left = np.empty(7, np.int32)
    values, margin = np.empty(7), np.empty(n)
    counts = np.zeros(6, np.int64)
    gains = np.zeros(3)
    usage = np.zeros(3, np.int64)
    g, h = .5 - y, np.full(n, .25)
    ids = [np.flatnonzero(x[:, 0] == side) for side in range(2)]
    empty = np.empty((0, 0))
    groups = np.zeros((trials, 5))
    for k in range(trials):
        features.fill(-1)
        margin.fill(0.)
        ok = noise_tree._grow(x, g, h, 16, noise_kernel.SHARED, .85, 1., 3., .07,
                              10, 1., 2, rng, features, borders, left,
                              values, counts, gains, usage, margin)
        assert ok and features[0] in (0, 1)
        assert features[1] >= 0 and features[2] >= 0
        if features[0] == 1:
            assert features[1] == features[2] == 0
            continue
        groups[k, 0] = 1.
        xi = redraw.standard_normal(n)
        for side in range(2):
            child = ids[side]
            j, cut, _, _, _, _, _, _, _ = noise_kernel.select(
                x, child, g, h, xi, 16, noise_kernel.SHARED, .85, 1., 3., 10, 1., empty)
            assert j in (1, 2) and features[side + 1] in (1, 2)
            groups[k, 1] += .5 * int(features[side + 1] == 1)
            groups[k, 2] += .5 * int(j == 1)
            # A fresh observation has probability 1/8 for each of the 8 cells.
            # All 16 replicas in one cell have identical fitted margins.
            for direction in (False, True):
                total_g, total_h = 0., 0.
                for i in child:
                    if (x[i, j] > cut) == direction:
                        total_g += g[i]
                        total_h += h[i]
                fresh = -.07 * total_g / (total_h + 3.)
                for i in range(0, n, 16):
                    if x[i, 0] == side and (x[i, j] > cut) == direction:
                        z = margin[i]
                        e = np.log1p(np.exp(z)) - np.log1p(np.exp(fresh))
                        p1 = .5 + .2*(2.*x[i, 1] - 1.)
                        p2 = .5 + .2*(2.*x[i, 0] - 1.)*(2.*x[i, 2] - 1.)
                        groups[k, 3] += (e - p1*(z - fresh)) / 8.
                        groups[k, 4] += (e - p2*(z - fresh)) / 8.
    return groups


def trees():
    trials = 131072
    cells = np.array(list(product((-1, 1), repeat=3)))
    x = np.repeat(cells, 16, axis=0)
    data = noise_tree.prepare(x, x)
    rows = []
    for j, (a, b, c) in enumerate(((2, 2, 2), (2, 3, 2), (3, 2, 3))):
        A, B, C = x.T
        y = (np.arange(128) % 16 < 8 + a*A + b*B + c*A*C).astype(float)
        assert y.sum() == 64
        s = 583200 + 2*j
        sample = tree_trials(data.train, y, trials, np.random.default_rng(s),
                             np.random.default_rng(s+1))
        target = theory(a, b, c)
        for i, metric in enumerate(("root_A", "shared_B_given_A", "fresh_B_given_A",
                                    "delta_risk_B", "delta_risk_AC")):
            vals = sample[:, i]
            if i in (1, 2):
                vals = vals[sample[:, 0] == 1]
            se = vals.std(ddof=1) / math.sqrt(len(vals))
            z = (vals.mean() - target[i]) / se
            assert abs(z) < 6.
            rows.append(dict(a=a, b=b, c=c, metric=metric, theory=target[i],
                             empirical=vals.mean(), se=se, z=z, draws=len(vals), seed=s))
    save("depth2", rows)
    print("Largest standardized error", max(abs(r["z"]) for r in rows))


if __name__ == "__main__":
    stumps()
    lengths()
    rare()
    trees()
