"""Exploratory fixed-grid simulation for the known-support parity result."""
import argparse
import csv
from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parents[2] / "results/205/sweep.csv"
SEED = 201205
REPS = 128
SIZES = (512, 2048, 8192)
CASES = {"median": (4, 4, 4, 4), "quarter": (2, 6, 2, 6), "eighth": (1, 7, 1, 7)}
RIDGE = .01
H = .25
SUPPORTS = np.array(list(combinations(range(8), 4)))
_BITS = 1 << np.arange(8)
# All median products on the 256 possible sign patterns.
_PATTERN = 2 * ((np.arange(256)[:, None] & _BITS) != 0) - 1
_PRODUCTS = _PATTERN[:, SUPPORTS].prod(axis=2).T.astype(float, order="C")


def sample(n, target, rng):
    """Only generation and assessment know the true support and thresholds."""
    true = SUPPORTS[rng.integers(len(SUPPORTS))].copy()
    cells = (8 * rng.random((8, n))).astype(np.int8)
    signs = 2 * (cells[true] >= np.asarray(target)[:, None]) - 1
    parity = signs.prod(axis=0)
    y = (rng.random(n) < .5 + .3*parity).astype(float)
    return cells, y, true


def score(n, sy, sign, signed_y):
    """D from sums of y, s and ys. A constant initial probability cancels."""
    average = sign / n
    centered = signed_y / n - (sy / n) * average
    return centered**2 / (H * (1. - average**2) + RIDGE)


def screening_scores(cells, y):
    """All 70 four-way median products, tabulating equal sign rows just once."""
    patterns = _BITS @ (cells >= 4)
    rows = np.bincount(patterns, minlength=256)
    positives = np.bincount(patterns, weights=y, minlength=256)
    return score(len(y), y.sum(), _PRODUCTS @ rows, _PRODUCTS @ positives)


def _winner(values, rng, current=None):
    high = values.max()
    if current is not None and values[current] == high:
        return current
    tied = np.flatnonzero(values == high)
    return int(tied[0] if len(tied) == 1 else rng.choice(tied))


def _cut_scores(column, other, y, sy):
    # For threshold k/8 the signs in cells 0,...,k-1 are negated.
    def sums(weight):
        histogram = np.bincount(column, weights=weight, minlength=8)
        return histogram.sum() - 2*histogram.cumsum()[:-1]

    return score(len(y), sy, sums(other), sums(other*y))


def sweeps(cells, y, support, rng):
    """Always start at the known population medians. Keep the support fixed."""
    x = cells[support]
    cuts = np.full(4, 4, dtype=int)
    signs = (2 * (x >= 4) - 1).astype(np.int8)
    parity = signs.prod(axis=0, dtype=np.int8)
    sy = y.sum()
    history = []
    for _ in range(2):
        for j in range(4):
            other = signs[j] * parity
            values = _cut_scores(x[j], other, y, sy)
            cuts[j] = 1 + _winner(values, rng, current=cuts[j]-1)
            signs[j] = 2 * (x[j] >= cuts[j]) - 1
            parity = other * signs[j]
        history.append(cuts.copy())
    return np.array(history)


def trial(case, n, rep):
    q = CASES[case]
    key = [SEED, list(CASES).index(case), n, rep]
    cells, y, true = sample(n, q, np.random.default_rng([*key, 0]))
    chosen = SUPPORTS[_winner(screening_scores(cells, y), np.random.default_rng([*key, 1]))]

    # Reuse a tie stream across the two searches. The selected path receives
    # only the winning candidate. Neither path sees q during optimization.
    selected = sweeps(cells, y, chosen, np.random.default_rng([*key, 2]))
    supplied = sweeps(cells, y, true, np.random.default_rng([*key, 2]))
    hit = np.array_equal(chosen, true)
    return np.r_[hit, hit & (selected == q).all(axis=1), (supplied == q).all(axis=1)]


def rows():
    names = ("support", "selected_one", "selected_two", "supplied_one", "supplied_two")
    for case in CASES:
        for n in SIZES:
            counts = np.sum([trial(case, n, rep) for rep in range(REPS)], axis=0)
            row = dict(case=case, n=n, reps=REPS)
            for name, count in zip(names, counts, strict=True):
                row[name + "_count"] = int(count)
                row[name + "_rate"] = int(count) / REPS
            yield row


def render():
    values = list(rows())
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=values[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return stream.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="create the CSV only if absent")
    mode.add_argument("--check", action="store_true", help="recompute and verify bytes (default)")
    args = parser.parse_args()
    body = render()
    if args.build:
        with OUTPUT.open("xb") as f:
            f.write(body)
    elif OUTPUT.read_bytes() != body:
        raise ValueError("Fixed-grid sweep results differ")
    print("Fixed-grid sweep", "built" if args.build else "verified", len(SIZES)*len(CASES)*REPS, "trials.")


if __name__ == "__main__":
    main()
