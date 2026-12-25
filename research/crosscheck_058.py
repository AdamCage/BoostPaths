"""Independent read-only check of the released 058 tables.

Run python research/crosscheck_058.py from the project root with NumPy 2 and
SciPy. Reconstruct the Gaussian projections from nine PCG64 streams. Integrate
against the competitor's folded radius on uniform grids, without using the
study implementation, its quadrature rules or its large-shift shortcut.
"""

import csv
import gzip
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.special import ndtr

ROOT = Path("results/058")
COUNTS = ("shared", "quadratic", "both", "different", "shared_first", "quadratic_first")
TARGETS = ("signal_B", "signal_A", "null")
SIZES = (1, 2, 4, 16)
DRAW = 512
BLOCKS = 64
TOTAL = BLOCKS * DRAW


def read(name, *extra):
    rows = {}
    with (gzip.open if name.endswith(".gz") else open)(ROOT / name, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                int(row["n"]),
                int(row["r"]),
                int(row["m"]),
                row["strength"],
                *(row[k] for k in extra),
            )
            if key in rows:
                raise ValueError(f"Duplicate key in {name}: {key}")
            rows[key] = row
    return rows


def compare(row, field, expected, tolerance=0.0):
    error = abs(float(row[field]) - expected)
    if not error <= tolerance:
        raise AssertionError((field, expected, row))
    return error


def phi(x):
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def integrate(t, kappa, step):
    """Trapezoid rule with nominal step, fitting the radius grid to both endpoints."""
    m = np.array(SIZES[1:])
    u = np.linspace(-10.0, 10.0, round(20 / step) + 1)
    weights = phi(u) * step
    weights[[0, -1]] *= 0.5
    density_ratio = ndtr(u[:, None]) ** (m - 1) * m
    linear = weights @ (density_ratio * ndtr(u[:, None] * np.sqrt(t / (1.0 - t))))

    lo, hi = max(0.0, kappa - 10.0), kappa + 10.0
    radius = np.linspace(lo, hi, round((hi - lo) / step) + 1)
    wr = (phi(radius - kappa) + phi(radius + kappa)) * (hi - lo) / (len(radius) - 1)
    wr[[0, -1]] *= 0.5
    mu = kappa + np.sqrt(1.0 - 2 * t) * u
    sd = np.sqrt(2 * t)
    inside = ndtr((radius[:, None] - mu) / sd) - ndtr((-radius[:, None] - mu) / sd)
    quadratic = 1.0 - np.array([wr @ ((inside**k) @ weights) for k in m])
    return np.column_stack((linear, quadratic))


def projections(n, r, seed):
    """Build all 16 family columns and B once per draw using binary parity."""
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = np.arange(n - r)
    a = np.where((idx // 4) % 2, 1.0, -1.0)
    b = np.where((idx // 2) % 2, 1.0, -1.0)
    bits = np.arange(r)[:, None] & np.r_[3:19, 1]
    signs = 1.0 - 2.0 * (np.bitwise_count(bits) % 2)
    for _ in range(BLOCKS):
        xi = rng.standard_normal((DRAW, n))
        z = xi[:, n - r :] @ signs
        z[:, :16] += (xi[:, : n - r] @ a)[:, None]
        z[:, 16] += xi[:, : n - r] @ b
        yield -z / np.sqrt(n)


def losses(w, rho, p, first):
    base = np.logaddexp(w / 2, -w / 2)
    return base - 0.25 * w * np.array([1.0 - p, first + rho * (p - first), 0.0])


def check():
    blocks = read("blocks.csv.gz", "block")
    selection = read("selection.csv")
    risks = read("risk.csv", "mode", "target")
    max_block = max_grid = max_probability = max_risk = max_z = max_estimate = 0.0
    changes = family_changes = 0
    for i, n in enumerate((128, 512, 2048)):
        for j, r in enumerate((0, 32, n // 2)):
            seed = 58_000_000 + 100 * i + j
            rho = 1.0 - r / n
            draws = list(projections(n, r, seed))
            for strength, c in (("weak", 2), ("strong", (n - r) // 4)):
                kappa = 8 * c / np.sqrt(n)
                w = 0.07 * c / (n / 4 + 6)
                theory = np.full((4, 2), 0.5)
                if r:
                    coarse = integrate(r / (2 * n), kappa, 0.025)
                    theory[1:] = integrate(r / (2 * n), kappa, 0.0125)
                    max_grid = max(max_grid, np.max(abs(coarse - theory[1:])))
                for m, probabilities in zip(SIZES, theory, strict=True):
                    key = (n, r, m, strength)
                    saved = selection.pop(key)
                    counts = np.zeros(6, dtype=int)
                    values = np.empty((BLOCKS, 2, 3))
                    for block, z in enumerate(draws):
                        row = blocks.pop((*key, str(block)))
                        compare(row, "seed", seed)
                        compare(row, "c", c)
                        scores = np.column_stack((z[:, :m], z[:, -1]))
                        a = scores.argmax(axis=1)
                        b = np.abs(kappa + scores).argmax(axis=1)
                        stats = np.array(
                            [
                                (a < m).sum(),
                                (b < m).sum(),
                                ((a < m) & (b < m)).sum(),
                                (a != b).sum(),
                                (a == 0).sum(),
                                (b == 0).sum(),
                            ]
                        )
                        counts += stats
                        for name, value in zip(COUNTS, stats, strict=True):
                            compare(row, name, value)
                        for k, mode in enumerate(COUNTS[:2]):
                            expected = losses(w, rho, stats[k] / DRAW, stats[4 + k] / DRAW)
                            for l, target in enumerate(TARGETS):
                                field = mode + "_" + target
                                max_block = max(max_block, compare(row, field, expected[l], 1e-12))
                                values[block, k, l] = float(row[field])

                    for name, value in (
                        ("seed", seed),
                        ("c", c),
                        ("reps", TOTAL),
                        ("independent", m / (m + 1)),
                        ("kappa", kappa),
                        ("w", w),
                        ("rho", rho),
                        ("t", r / (2 * n)),
                    ):
                        compare(saved, name, value, 1e-14)
                    opposite = counts[0] + counts[1] - 2 * counts[2]
                    gap = (counts[1] - counts[0]) / TOTAL
                    changes += counts[3]
                    family_changes += opposite
                    compare(saved, "id_disagreement", counts[3] / TOTAL)
                    compare(saved, "family_disagreement", opposite / TOTAL)
                    compare(saved, "q_minus_l_observed", gap)
                    compare(
                        saved,
                        "paired_se",
                        np.sqrt((opposite / TOTAL - gap**2) / (TOTAL - 1)),
                        1e-15,
                    )
                    compare(saved, "q_minus_l_theory", probabilities[1] - probabilities[0], 1e-8)
                    estimate = float(saved["integration_error"])
                    if not 0.0 <= estimate < 1e-8:
                        raise AssertionError((key, estimate))
                    max_estimate = max(max_estimate, estimate)
                    independent = losses(w, rho, m / (m + 1), 1 / (m + 1))
                    for k, mode in enumerate(COUNTS[:2]):
                        p = probabilities[k]
                        diff = compare(saved, mode + "_theory", p, 1e-8)
                        max_probability = max(max_probability, diff)
                        observed = counts[k] / TOTAL
                        compare(saved, mode + "_observed", observed)
                        compare(saved, mode + "_first", counts[k + 4] / TOTAL)
                        se = np.sqrt(p * (1.0 - p) / TOTAL)
                        compare(saved, mode + "_se", se, 1e-12)
                        compare(saved, mode + "_z", (observed - p) / se, 1e-9)
                        max_z = max(max_z, abs((observed - p) / se))
                        exact = losses(w, rho, p, p / m if r else p)
                        for l, target in enumerate(TARGETS):
                            row = risks.pop((*key, mode, target))
                            sample = values[:, k, l]
                            metrics = {
                                "independent": independent[l],
                                "theory": exact[l],
                                "excess": exact[l] - independent[l],
                                "observed": sample.mean(),
                                "observed_excess": sample.mean() - independent[l],
                                "block_se": sample.std(ddof=1) / np.sqrt(BLOCKS),
                            }
                            for name, value in metrics.items():
                                max_risk = max(max_risk, compare(row, name, value, 1e-12))

    if blocks or selection or risks or max_grid > 1e-8 or max_z > 5.5:
        raise AssertionError((len(blocks), len(selection), len(risks), max_grid, max_z))
    print("4608 blocks, six counts each, 72 selection rows and 432 risk rows verified")
    print("Index and family disagreements:", changes, family_changes)
    print("Maximum block and summary risk discrepancies:", max_block, max_risk)
    print("Maximum grid change and probability discrepancy:", max_grid, max_probability)
    print("Maximum published quadrature estimate and absolute MC z:", max_estimate, max_z)


if __name__ == "__main__":
    check()
