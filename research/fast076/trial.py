"""Audit empirical and statistical lower bounds with known Bernoulli means."""
import argparse
import csv
from pathlib import Path

from research.step075.trial import LAWS, REPS, N, TOL, frozen_steps, generate, check
from research.fast076.certificate import choose, penalty
from boostpaths.pulse_kernel import select
from boostpaths.direction_kernel import njit
import numpy as np
from scipy.special import expit


OUTPUT = Path("results/076/trial.csv")


@njit(cache=True)
def many(residuals, q, anchor, v, charge, rule):
    updates = np.zeros_like(residuals)
    bounds = np.zeros(len(residuals))
    for k in range(len(residuals)):
        j, a, b, bound = select(residuals[k], q, anchor, v, charge, rule)
        bounds[k] = bound
        updates[k] = -a * anchor + b * v[j]
    return updates, bounds


def trial(f, anchor, changes, p, rng):
    v = (0.35/0.07) * (changes + anchor)
    base = f + anchor
    q = np.divide(np.tanh(base/2), 2*base, out=np.full_like(base, 0.25), where=base != 0)
    y = (rng.random((REPS, N)) < p).astype(float)
    residuals = y - expit(base)
    calibrated = penalty(len(v))
    # Reduced QR returns an orthonormal superset of the span for rank-deficient pairs.
    covered = np.ones(REPS, dtype=bool)
    for proposal in v:
        basis, _ = np.linalg.qr(np.column_stack((anchor, proposal)))
        covered &= 2*np.linalg.norm((y - p) @ basis, axis=1) <= calibrated
    for method, rule in (("box", 0), ("line", 1), ("add", 2), ("fresh", 0)):
        fresh = method == "fresh"
        dq = np.full_like(q, 0.25) if fresh else q
        charge = calibrated if fresh else 0.9
        d, bounds = many(residuals, dq, anchor, v, charge, rule)
        if fresh:
            delta, score = choose(base, anchor, v, y[0])
            np.testing.assert_allclose(delta, d[0], atol=TOL)
            np.testing.assert_allclose(score, bounds[0], atol=TOL)
        if method == "box":
            box = bounds
        elif (bounds > box + TOL).any():
            raise ValueError("Subset or conservative optimum exceeds empirical box")
        gain = (np.logaddexp(0, base) - np.logaddexp(0, base + d) + p*d).sum(axis=1)
        empirical = gain + ((y - p)*d).sum(axis=1)
        violated = gain + TOL < bounds
        if not np.isfinite(gain).all() or (bounds > empirical + TOL).any():
            raise ArithmeticError("Empirical bound violation")
        if fresh and (violated & covered).any():
            raise ArithmeticError("Fresh-label bound violation on coverage event")
        yield dict(method=method, K=len(v), charge=charge, reps=REPS, selected=(bounds > 0).mean(),
                   mean_gain=gain.mean()/N, mean_bound=bounds.mean()/N, worse=(gain < -TOL).mean(),
                   violate=violated.mean(), coverage=covered.mean() if fresh else "")


def simulate():
    for j, law in enumerate(LAWS):
        for i in range(8):
            x, y, test, prob, _ = generate(i, law)
            for step, f, anchor, changes in frozen_steps(x, y, test[:N], 710810 + i):
                rng = np.random.default_rng([75011, j, i, step])
                for stats in trial(f, anchor, changes, prob[:N], rng):
                    yield dict(law=law, repeat=i, step=step, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    rows = list(simulate())
    if args.build:
        with OUTPUT.open("w", encoding="utf-8", newline="") as file:
            table = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
            table.writeheader()
            table.writerows(rows)
    check(rows, OUTPUT)
    print(f"Checked {len(rows)} rows.")
