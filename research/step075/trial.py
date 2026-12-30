"""075. Fresh Bernoulli labels with the dictionary and the base logits held fixed."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path
from unittest.mock import patch

# Importing the design first sets BLAS/OpenMP thread counts to one.
from research.hybrid071.laws import generate
import numpy as np
from scipy.special import expit

from boostpaths import contrast as cb


LAWS = ("xor4", "rotated2", "multi", "shifted3", "noise")
STEPS = (1, 16, 64)
POLICIES = ("gamma0", "gamma0.5", "gamma2.04", "hoeffding")
N, REPS, TOL = 512, 1024, 1e-10
OUTPUT = Path("results/075/trial.csv")


def frozen_steps(X, y, test, seed):
    """Keep proposals before fit mutates the selected tree and direction."""
    snapshots = {}
    choose = cb._choose
    step = 0

    def capture(candidates, x, z, f, labels, tree, idx, eta, penalty):
        nonlocal step
        step += 1
        if step in STEPS:
            snapshots[step] = deepcopy((tree, candidates, eta))
        return choose(candidates, x, z, f, labels, tree, idx, eta, penalty)

    with patch.object(cb, "_choose", capture):
        model = cb.ContrastBoost(n_estimators=64, random_state=seed).fit(X, y)
    if tuple(snapshots) != STEPS or step != 64:
        raise ValueError("Unexpected trajectory length")
    _, z = model._input(test)
    margin = np.full(len(test), model.intercept_)
    for t, after in enumerate(model.staged_decision_function(test), 1):
        if t in snapshots:
            tree, proposals, eta = snapshots[t]
            anchor = eta * tree.predict(test)
            D = np.stack([eta * h.predict(test, z, margin) - anchor for h in proposals])
            # Reconstruct the observed update using a pre-scaling snapshot.
            actual = model.steps_[t - 1]
            possible = margin + anchor + actual.share * D
            if np.min(np.max(np.abs(possible - after), axis=1)) > TOL:
                raise ValueError("Saved proposals do not reproduce the fitted step")
            yield t, margin, anchor, D
        margin = after


def trial(margin, anchor, D, p, rng):
    """Draw labels once per fixed state. Only the audit uses the known p."""
    K, n = D.shape
    base = margin + anchor
    curvature = np.full(n, 0.25)
    np.divide(np.tanh(base / 2), 2 * base, out=curvature, where=base != 0)
    R = (D * D) @ curvature
    c = 0.5 * np.linalg.norm(D, axis=1) * np.sqrt(2 * np.log(2 * K / 0.05))
    labels = (rng.random((REPS, n)) < p).astype(float)
    scores = (labels - expit(base)) @ D.T
    covered = (np.abs((labels - p) @ D.T) <= c).all(axis=1)
    before = np.logaddexp(0, base)
    for policy in POLICIES:
        strict = policy == "hoeffding"
        penalty = c if strict else float(policy[5:]) * np.sqrt(R)
        net = scores - penalty
        a = np.clip(net / np.maximum(R, 1e-30), 0.0, 1.0)
        bounds = a * (net - 0.5 * a * R)
        if not strict:
            # Check one replicate against the unmodified model's scalar rule.
            aa, bb, _ = cb.contrast(labels[0], margin, anchor, D, float(policy[5:]))
            np.testing.assert_allclose(a[0], aa, atol=TOL, rtol=0)
            np.testing.assert_allclose(bounds[0], bb, atol=TOL, rtol=0)
        winners = np.argmax(bounds, axis=1)
        index = (np.arange(REPS), winners)
        bound = bounds[index]
        replace = bound > 0
        delta = np.where(replace, a[index], 0.0)[:, None] * D[winners]
        gain = (before - np.logaddexp(0, base + delta) + p * delta).sum(axis=1)
        empirical = gain + ((labels - p) * delta).sum(axis=1)
        violated = bound > gain + TOL
        if (not np.isfinite(gain).all() or np.any(bound > empirical + TOL)
                or (strict and np.any(covered & violated))):
            raise ArithmeticError("Invalid one-step bound")
        yield dict(policy=policy, K=K, reps=REPS, mean_gain=gain.mean() / n,
                   mean_bound=bound.mean() / n, replace=replace.mean(),
                   worse=(gain < -TOL).mean(), violate=violated.mean(),
                   coverage=covered.mean() if strict else "")


def simulate():
    for j, law in enumerate(LAWS):
        for i in range(8):
            X, y, test, prob, _ = generate(i, law)
            for step, f, anchor, D in frozen_steps(X, y, test[:N], 710810 + i):
                rng = np.random.default_rng([75011, j, i, step])
                for stats in trial(f, anchor, D, prob[:N], rng):
                    yield dict(law=law, repeat=i, step=step, **stats)


def check(rows, path):
    with path.open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    for old, new in zip(saved, rows, strict=True):
        if old.keys() != new.keys():
            raise ValueError("Unexpected CSV schema")
        for key, value in new.items():
            if isinstance(value, str):
                if old[key] != value:
                    raise ValueError((key, old[key], value))
            else:
                np.testing.assert_allclose(float(old[key]), value, atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Regenerate all rows and compare")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = list(simulate())
    if len(rows) != len(LAWS) * 8 * len(STEPS) * len(POLICIES):
        raise ValueError("Incomplete panel")
    if args.check:
        check(rows, args.output)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("policy mean_gain mean_bound replace worse violate coverage")
    for policy in POLICIES:
        sub = [r for r in rows if r["policy"] == policy]
        cols = ["mean_gain", "mean_bound", "replace", "worse", "violate"]
        if policy == "hoeffding":
            cols.append("coverage")
        print(policy, *(f"{np.mean([r[key] for r in sub]):.9f}" for key in cols))


if __name__ == "__main__":
    main()
