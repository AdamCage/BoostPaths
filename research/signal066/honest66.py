"""Artificial conditional-null example, not the production 066 learner."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations, product
from math import comb
from pathlib import Path

for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, t
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
SIZES = (64, 128)
GROUPS = 512
PERM = 99
REPS = 32
PAIRS = np.array(list(combinations(range(8), 2)))
THRESHOLDS = (0.0, 0.5, 1.0, 1.5)
ALPHA = 0.05


@cache
def hyper(n, k):
    """Row m is the law of overlap between m positive signs and k ones."""
    law = np.zeros((n + 1, n + 1))
    for m in range(n + 1):
        for h in range(max(0, k - n + m), min(k, m) + 1):
            law[m, h] = comb(m, h) * comb(n - m, k - h) / comb(n, k)
    return law, np.cumsum(law[:, ::-1], axis=1)[:, ::-1]


def draw(rng, g):
    b = len(g)
    k = b // 2
    null = rng.random((PERM + REPS, b)).argsort(axis=1).argsort(axis=1) < k
    plus = np.flatnonzero(g > 0)
    minus = np.flatnonzero(g < 0)
    base = hyper(b, k)[0][len(plus)]
    # Conditional odds tilt exp(1.5 * (2h-k)) for h ones on the positive sign.
    prob = base * np.exp(3.0 * np.arange(b + 1))
    count = rng.choice(b + 1, size=REPS, p=prob / prob.sum())
    alt = np.zeros((REPS, b), dtype=bool)
    for i, needed in enumerate(count):
        alt[i, rng.choice(plus, size=needed, replace=False)] = True
        alt[i, rng.choice(minus, size=k - needed, replace=False)] = True
    y = np.vstack((null, alt)).astype(float)
    assert np.all(y.sum(axis=1) == k)
    return y


def conditional_tests(g, y, mask, idx, a):
    # Condition on y[0] as well as fold counts. Its likelihood factor cancels.
    free = mask.copy()
    free[:, 0] = False
    n = free.sum(axis=1)
    k = (free * y).sum(axis=1).astype(int)
    sign = np.where(a < 0, -1.0, 1.0)
    total = np.take_along_axis(free @ g, idx, axis=1) * sign
    right = np.take_along_axis((free * y) @ g, idx, axis=1) * sign
    m = ((n[:, None] + total) / 2).astype(int)
    h = ((k[:, None] + right) / 2).astype(int)
    pv = np.ones_like(a)
    ev = np.ones_like(a)
    for nn, kk in set(zip(n.tolist(), k.tolist(), strict=True)):
        use = (n == nn) & (k == kk)
        law, surv = hyper(nn, kk)
        par = 2 * np.abs(a[use])
        pv[use] = np.where(par == 0.0, 1.0, surv[m[use], h[use]])
        normalizer = (law[m[use]] * np.exp(par[:, :, None] * np.arange(nn + 1))).sum(
            axis=2
        )
        ev[use] = np.exp(par * h[use]) / normalizer
    return pv, ev


def direct(g, y, folds):
    """Scalar, row-by-row check for the first history of each kind."""
    s, v, p, e = np.zeros((4, g.shape[1]))
    p[:] = 1.0
    for j in range(3):
        a, b = folds != j, folds == j
        q = (0.5 + y[a].sum()) / (1 + a.sum())
        weights = (
            4
            * ((1 + a.sum()) * (g[a].T @ y[a]) - (0.5 + y[a].sum()) * g[a].sum(axis=0))
            / ((1 + a.sum()) * (4 + a.sum()))
        )
        chosen = sorted(range(len(weights)), key=lambda i: -abs(weights[i]))[:8]
        for i in chosen:
            d = weights[i] * g[b, i]
            s[i] += d @ (y[b] - q)
            v[i] += d @ d / 4
            if weights[i] == 0:
                e[i] += 1.0
                continue
            free = b.copy()
            free[0] = False
            right = weights[i] * g[free, i] > 0
            n, m, k, h = free.sum(), right.sum(), y[free].sum(), y[free][right].sum()
            dist = hypergeom(n, m, k)
            p[i] = min(p[i], dist.sf(h - 1))
            possible = np.arange(int(k) + 1)
            e[i] += 1 / (
                dist.pmf(possible) @ np.exp(2 * abs(weights[i]) * (possible - h))
            )
    return s, v, p, e


def scores(g, y, folds, check):
    s, v, p, e = np.zeros((4, len(y), g.shape[1]))
    p[:] = 1.0
    for j in range(3):
        mask = folds == j
        train = ~mask
        n = train.sum(axis=1, keepdims=True)
        q = (0.5 + (train * y).sum(axis=1, keepdims=True)) / (n + 1)
        # Exact integer sufficient statistics prevent rounding from breaking ties.
        w = (
            4
            * (
                (n + 1) * ((train * y) @ g)
                - (0.5 + (train * y).sum(axis=1, keepdims=True)) * (train @ g)
            )
            / ((n + 1) * (n + 4))
        )
        idx = np.argsort(-np.abs(w), axis=1, kind="stable")[:, :8]
        a = np.take_along_axis(w, idx, axis=1)
        score = np.take_along_axis((mask * y) @ g - q * (mask @ g), idx, axis=1) * a
        bound = mask.sum(axis=1, keepdims=True) * a**2 / 4
        pv, ev = conditional_tests(g, y, mask, idx, a)
        keys = (np.arange(len(y))[:, None], idx)
        s[keys] += score
        v[keys] += bound
        p[keys] = np.minimum(p[keys], pv)
        e[keys] += ev
    if check:
        for i in (0, PERM, PERM + REPS):
            expected = direct(g, y[i], folds[i])
            np.testing.assert_allclose(
                [u[i] for u in (s, v, p, e)], expected, atol=2.0e-11, rtol=2.0e-11
            )
    value = np.full_like(s, -np.inf)
    np.divide(s, np.sqrt(v), out=value, where=(s > v / 2) & (v > 0))
    return value, p, e


def group(job):
    b, number = job
    rng = np.random.default_rng([660711, b, number])
    seed = int(rng.integers(1 << 32))
    x = rng.choice([-1.0, 1.0], size=(b, 8))
    g = np.ascontiguousarray(x[:, PAIRS[:, 0]] * x[:, PAIRS[:, 1]])
    y = draw(rng, g[:, 0])
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    folds = np.empty(y.shape, dtype=int)
    for i, label in enumerate(y):
        for f, (_, valid) in enumerate(cv.split(x, label)):
            folds[i, valid] = f
    value, p, e = scores(g, y, folds, number == 0)
    null_max = value[:PERM].max(axis=1)
    observed = value[PERM:]
    max_p = (1 + (null_max[:, None, None] >= observed[None, :, :]).sum(axis=0)) / (
        PERM + 1
    )
    choices = {f"threshold_{tau}": observed > tau for tau in THRESHOLDS}
    choices.update(
        {
            "fold_p": p[PERM:] <= ALPHA / 24,
            "fold_e": e[PERM:] >= 24 / ALPHA,
            "maxT": max_p <= ALPHA,
        }
    )
    rows = []
    for rule, selected in choices.items():
        for label, unit in zip(("noise", "xor"), np.split(selected, 2), strict=True):
            rows.append(
                {
                    "B": b,
                    "group": number,
                    "law": label,
                    "rule": rule,
                    "any": unit.any(axis=1).mean(),
                    "count": unit.sum(axis=1).mean(),
                    "pair01": unit[:, 0].mean(),
                    "other": unit[:, 1:].any(axis=1).mean(),
                }
            )
    return rows


def summary(data):
    for (b, law, rule), frame in data.groupby(["B", "law", "rule"]):
        assert len(frame) == GROUPS and set(frame.group) == set(range(GROUPS))
        row = {
            "B": b,
            "law": law,
            "rule": rule,
            "groups": GROUPS,
            "replicates": GROUPS * REPS,
        }
        for field in ("any", "count", "pair01", "other"):
            values = frame[field].to_numpy()
            avg = values.mean()
            se = values.std(ddof=1) / np.sqrt(GROUPS)
            radius = t.ppf(0.975, GROUPS - 1) * se
            row.update(
                {
                    field: avg,
                    field + "_se": se,
                    field + "_lo": avg - radius if se else np.nan,
                    field + "_hi": avg + radius if se else np.nan,
                }
            )
        yield row


def main(args):
    groups = HERE / "honest_groups.csv"
    results = HERE / "honest_summary.csv"
    if args.action == "check":
        batches = pd.read_csv(groups)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = product(SIZES, range(GROUPS))
            batches = pd.DataFrame(
                [r for batch in pool.map(group, jobs, chunksize=8) for r in batch]
            )
    assert len(batches) == GROUPS * len(SIZES) * 2 * 7
    report = pd.DataFrame(summary(batches))
    if args.action == "build":
        batches.to_csv(groups, index=False, float_format="%.17g")
        report.to_csv(results, index=False, float_format="%.17g")
    else:
        for path, table in ((groups, batches), (results, report)):
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                table,
                check_dtype=False,
                check_exact=False,
                atol=2.0e-12,
                rtol=1.0e-12,
            )
    print(
        report[
            [
                "B",
                "law",
                "rule",
                "any",
                "any_se",
                "any_lo",
                "any_hi",
                "count",
                "pair01",
                "other",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "check", "replay"))
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    main(cli.parse_args())
