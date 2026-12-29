"""063 paired development and synthetic study. No access to reserved tasks."""

import os

for env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[env] = "1"

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "maxbias")]
import study

from boostpaths.pairboost import (
    MODES,
    POLICIES,
    _margin,
    calibrate,
    calibration_params,
    gate_paths,
    pair_parts,
    paths,
    raw_weights,
)

LABELS = {"random": "Random", "fresh": "Fresh", "greedy": "Greedy"}
LAWS = ("noise", "step", "linear", "xor", "switch", "rotation")
SEED = 630301


def synthetic(n, p, r, law):
    def rng(k):
        return np.random.default_rng([SEED, r, k])

    # Nested columns and training rows. Test objects use their own stream.
    x = np.ascontiguousarray(rng(0).standard_normal((256, 128))[:n, :p])
    test = np.ascontiguousarray(rng(1).standard_normal((128, 4096))[:p].T)

    def signal(xx):
        a, b = xx[:, 0], xx[:, 1]
        if law == "noise":
            return np.zeros(len(xx))
        if law == "rotation":
            return 1.5 * np.sign(a + b) * np.sign(a - b)
        if law == "mixed":
            return 0.75 * np.sign(a) * (1.0 + np.sign(b))
        if law == "shift":
            return 1.5 * np.sign(a - 0.8) * np.sign(b + 0.8)
        h = np.sign(a) if law in ("step", "xor") else a
        return 1.5 * h * (np.sign(b) if law in ("xor", "switch") else 1.0)

    y = (rng(2).random(n) < expit(signal(x))).astype(float)
    truth = expit(signal(test))
    seed = int(rng(3).integers(1 << 30))
    assert min(y.sum(), n - y.sum()) >= 3
    folds = list(
        StratifiedKFold(
            3, shuffle=True, random_state=int(rng(4).integers(1 << 30))
        ).split(x, y)
    )
    return (
        {"B": n, "p": p, "repeat": r, "law": law, "seed": seed},
        x,
        y,
        test,
        truth,
        folds,
        seed,
    )


def real(job):
    _, _, _, _, x, y, tr, te, folds, seed = job
    return (
        study.metadata(job),
        x[tr].astype(float),
        y[tr].astype(float),
        x[te],
        y[te],
        folds,
        seed,
    )


def metrics(y, z, sim):
    if not sim:
        return study.metrics(y, z)
    return {
        "loss": np.mean(np.logaddexp(0.0, z) - y * z),
        "brier": np.mean((expit(z) - y) ** 2),
        "alignment": np.mean(z * (y - 0.5)),
    }


def log_pair(model, fitted):
    c = np.stack([m.columns() for m in fitted])
    both = (c == 0).any(axis=2) & (c == 1).any(axis=2)
    tr = np.stack([m.trace for m in fitted])
    return {
        "model": model,
        "paths": len(fitted),
        "pairs": int(tr[:, :, 2].sum()),
        "checks": int(tr[:, :, 1].sum()),
        "stumps": int((c[:, :, 1] < 0).sum()),
        "repeats": int(tr[:, :, 5].sum()),
        "halvings": int((tr[:, :, 3] < 0.04).sum()),
        "true_pair": both.mean(),
        "first": both[:, :32].mean(),
        "last": both[:, -32:].mean(),
        "rms_interaction": tr[:, :, 6].mean(),
    }


def branches(policy, paired_only=False):
    if paired_only:
        name = {
            "coverage": "Joint",
            "fresh": "Fresh",
            "selective": "Selective",
            "permuted": "Permuted",
            "guard": "Guard",
            "median": "Median",
        }[policy]
        return [
            ("Joint", name),
            ("PairGate", ("Pair" if name == "Joint" else name) + "Gate"),
        ]
    if policy == "coverage":
        return [(m, m) for m in MODES]
    name = LABELS[policy]
    return [("Joint", name), ("PairGate", name + "Gate")]


def evaluate(job, policies=POLICIES, paired_only=False):
    sim = len(job) == 4
    meta, x, y, test, yt, folds, seed = synthetic(*job) if sim else real(job)
    results, telemetry = [], []

    def record(label, z, raw, coef, seconds):
        scores = metrics(yt, z, sim)
        scores.update({"raw_" + name: v for name, v in metrics(yt, raw, sim).items()})
        results.append(
            dict(
                **meta,
                model=label,
                **scores,
                g=coef[0],
                a=coef[1],
                i=coef[2],
                offset=coef[3],
                seconds=seconds,
            )
        )

    if not folds:
        init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        z = np.full(len(test), init)
        for label in ["Gate"] + [
            name for policy in policies for _, name in branches(policy, paired_only)
        ]:
            record(label, z, z, [0.0, 0.0, 0.0, init], 0.0)
        return results, telemetry
    start = time.perf_counter()
    gate_oof = np.full(len(y), np.nan)
    for k, (a, v) in enumerate(folds):
        gate_oof[v] = _margin(gate_paths(x[a], y[a], seed + 8192 * k), x[v])
    gate = _margin(gate_paths(x, y, seed + 24576), test)
    gate_time = time.perf_counter() - start
    u, v = calibration_params(gate_oof, y)
    record("Gate", u * gate + v, gate, [u, 0.0, 0.0, v], time.perf_counter() - start)
    for policy in policies:
        start = time.perf_counter()
        oof = np.full((len(y), 2), np.nan)
        for k, (a, v) in enumerate(folds):
            oof[v] = pair_parts(paths(x[a], y[a], seed + 8192 * k, policy), x[v])
        fitted = paths(x, y, seed + 24576, policy)
        full = pair_parts(fitted, test)
        pair_time = time.perf_counter() - start
        telemetry.append(dict(**meta, **log_pair(policy, fitted)))
        if paired_only and policy in ("selective", "permuted", "guard", "median"):
            tr = np.stack([m.trace for m in fitted])
            telemetry[-1].update(
                granted=int(tr[:, :, 8].sum()), replayed=int(tr[:, :, 9].sum())
            )
        inputs = np.column_stack([gate_oof, oof])
        final = np.column_stack([gate, full])
        for mode, label in branches(policy, paired_only):
            start = time.perf_counter()
            c = calibrate(inputs, y, mode)
            z = final @ c[:3] + c[3]
            raw = final @ raw_weights(mode)[:3]
            cost = pair_time + (
                gate_time if mode in ("PairGate", "Fixed", "Tied") else 0.0
            )
            record(label, z, raw, c, cost + time.perf_counter() - start)
    return results, telemetry


def save(name, frame, check):
    path = HERE / (name + ".csv")
    if check:
        old = pd.read_csv(path)
        keys = [k for k in old.columns if k != "seconds"]
        pd.testing.assert_frame_equal(
            old[keys],
            frame[keys],
            check_exact=False,
            check_dtype=False,
            rtol=1.0e-9,
            atol=2.0e-10,
        )
    else:
        frame.to_csv(path, index=False, float_format="%.17g")
    print("verified" if check else "saved", name, len(frame), flush=True)


def synthetic_jobs():
    for r in range(64):
        for p in (4, 12, 48, 128):
            for law in LAWS:
                yield 128, p, r, law
        if r < 32:
            for n in (64, 256):
                for p in (12, 48):
                    for law in LAWS:
                        yield n, p, r, law


def main(batch, workers, check):
    if batch == "real":
        jobs = [
            j
            for panel in ("development", "new")
            for j in study.jobs(panel)
            if j[3] == 128
        ]
        assert len(jobs) == 240
    else:
        jobs = list(synthetic_jobs())
        assert len(jobs) == 2304
    start = time.perf_counter()
    results, telemetry = evaluate(jobs[0])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (scores, stats) in enumerate(pool.map(evaluate, jobs[1:]), 2):
            results.extend(scores)
            telemetry.extend(stats)
            if i % (24 if batch == "real" else 144) == 0:
                print(i, len(jobs), round(time.perf_counter() - start, 1), flush=True)
    save(batch, pd.DataFrame(results), check)
    save(batch + "_paths", pd.DataFrame(telemetry), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=("real", "sim"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main(args.batch, args.workers, args.check)
