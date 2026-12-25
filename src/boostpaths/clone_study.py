"""058. Independent conditional selection experiment and cluster-level checks."""

import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard

from . import root_replica
from .noise_kernel import MODES, select

PLAN = json.loads(Path("experiments/058.json").read_bytes())
ROOT = Path("results/058")
POLICIES = ("shared", "quadratic")
TARGETS = ("signal_B", "signal_A", "null")


def design(n, r, m, strength):
    """Balanced equal-gain training geometry. The competitor B is the last column."""
    if (
        r < 0
        or r >= n
        or (n - r) % 8
        or m < 1
        or (r and (r & (r - 1) or m + 3 > r))
        or strength not in PLAN["strengths"]
    ):
        raise ValueError("Invalid design")
    blocks = (n - r) // 8
    a = np.tile([-1, -1, -1, -1, 1, 1, 1, 1], blocks)
    b = np.tile([-1, -1, 1, 1, -1, -1, 1, 1], blocks)
    y = np.tile([0, 1, 0, 1, 0, 1, 0, 1], blocks)
    active = blocks if strength == "strong" else 1
    y[: 8 * active] = np.tile([0, 0, 0, 1, 0, 1, 1, 1], active)
    x = np.column_stack([a] * m + [b])
    if r:
        h = hadamard(r)
        x = np.vstack((x, np.column_stack((h[:, 3 : 3 + m], h[:, 1]))))
        y = np.r_[y, (h[:, 2] + 1) // 2]
    c = 2 * active
    gram = np.zeros((m + 1, m + 1), dtype=int)
    gram[:m, :m] = n - r
    np.fill_diagonal(gram, n)
    np.testing.assert_array_equal(x.T @ x, gram)
    np.testing.assert_array_equal(x.sum(axis=0), 0)
    np.testing.assert_array_equal(x.T @ (y - 0.5), c)
    if 2 * y.sum() != n:
        raise ValueError("Unbalanced labels")
    return x, y, c


def risks(x, w):
    """Average conditional logistic loss over all n profiles, preserving multiplicity."""
    p = 0.5 + PLAN["delta"] * np.column_stack((x[:, -1], x[:, 0], np.zeros(len(x))))
    margins = w * x
    risk = np.stack([(np.logaddexp(0.0, margins) - v[:, None] * margins).mean(0) for v in p.T])
    effects = (p - 0.5).T @ x / len(x)
    formula = np.log(2 * np.cosh(w / 2)) - w * effects
    np.testing.assert_allclose(risk, formula, atol=1e-12, rtol=0.0)
    return risk


def kernel_check(x, y, xi, q, result):
    bins = ((x + 1) // 2).astype(np.uint8, order="F")
    ids = np.arange(len(y), dtype=np.int64)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    for mode in POLICIES:
        for i, z in enumerate(xi[: PLAN["independent_draws"]]):
            j, b, gain, priority, best, admitted, feasible, _, _ = select(
                bins,
                ids,
                g,
                h,
                z,
                2,
                MODES.index(mode),
                PLAN["epsilon"],
                PLAN["tau"],
                PLAN["beta"],
                10,
                1.0,
                np.empty((0, 0)),
            )
            if (
                (j, b) != (int(getattr(result, mode)[i]), 0)
                or max(abs(gain - q), abs(priority - q), abs(best - q)) > 1e-12
                or admitted != x.shape[1]
                or feasible != admitted
            ):
                raise ValueError(f"Kernel mismatch on {mode} draw {i}")


def case(job):
    n, r, m, strength, seed = job
    x, y, c = design(n, r, m, strength)
    D = n / 8 + PLAN["beta"]
    gain = c * c / (2 * D)
    step = PLAN["eta"] * c / (2 * D)
    kappa = 2 * c / (PLAN["tau"] * np.sqrt(n))
    population = risks(x, step)
    rng = np.random.default_rng(seed)
    rows = []
    for block in range(PLAN["reps"] // PLAN["batch"]):
        xi = rng.standard_normal((PLAN["batch"], n))
        result = root_replica.conditional(
            x, y, xi, epsilon=PLAN["epsilon"], tau=PLAN["tau"], l2=PLAN["beta"], eta=PLAN["eta"]
        )
        if not block:
            np.testing.assert_allclose(result.q, gain, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(result.z_true, step, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(result.z_false, -step, rtol=0.0, atol=1e-12)
            kernel_check(x, y, xi, gain, result)
        # Re-evaluate the independent mask implementation via Gaussian projections.
        z = -np.einsum("dn,nj->dj", xi, x.astype(float)) / np.sqrt(n)
        np.testing.assert_array_equal(result.shared, z.argmax(axis=1))
        np.testing.assert_array_equal(result.quadratic, np.abs(kappa + z).argmax(axis=1))
        a = result.shared < m
        b = result.quadratic < m
        row = {
            "n": n,
            "r": r,
            "m": m,
            "strength": strength,
            "c": c,
            "seed": seed,
            "block": block,
            "shared": int(a.sum()),
            "quadratic": int(b.sum()),
            "both": int((a & b).sum()),
            "different": int((result.shared != result.quadratic).sum()),
        }
        for mode in POLICIES:
            ids = getattr(result, mode)
            row[mode + "_first"] = int((ids == 0).sum())
            for k, world in enumerate(TARGETS):
                row[mode + "_" + world] = float(population[k, ids].mean())
        rows.append(row)
    return rows


def grid():
    for i, n in enumerate(PLAN["n"]):
        for j, r in enumerate((0, 32, n // 2)):
            for m in PLAN["m"]:
                for s in PLAN["strengths"]:
                    yield n, r, m, s, PLAN["seed"] + 100 * i + j


def encode(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def run(out, jobs, refit=False):
    if PLAN["reps"] % PLAN["batch"]:
        raise ValueError("Batch size")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for block in pool.map(case, grid()) for r in block]
    out.mkdir(exist_ok=True, parents=True)
    file = out / "blocks.csv.gz"
    data = encode(rows)
    if refit:
        if gzip.decompress(file.read_bytes()) != data:
            raise ValueError("Replayed numbers differ")
    else:
        with file.open("xb") as stream:
            stream.write(gzip.compress(data, mtime=0))
    print("058", len(rows), "blocks", len(rows) * PLAN["batch"], "paired decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "refit"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    run(args.out, args.jobs, args.action == "refit")
