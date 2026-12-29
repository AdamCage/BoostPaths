"""064. Paired, independent simulations for the local memory decision."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter_ns

for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from signal064 import fit_paths, marginal_scores, paths, paths_global

from boostpaths.direction import calibration_params
from boostpaths.pair_kernel import predict
from boostpaths.pairboost import encode, schedule
from boostpaths.pairboost import paths as native_paths

MODELS = ("Fresh", "Joint", "Signal", "Point", "Pool")
LAWS = ("noise", "step", "linear", "xor", "switch", "rotation", "mixed", "shift")
ROUNDS = (32, 128)
SIZES = (64, 128)
DIM = (12, 128)
REPS = 32
REPS_GLOBAL = 64
ALTERNATIVES = (*MODELS[:3], "Global")


def generate(job, stream=640701):
    r, n, p, law = job

    def rng(k):
        return np.random.default_rng([stream, r, k])

    x = np.ascontiguousarray(rng(0).standard_normal((256, 128))[:n, :p])
    test = np.ascontiguousarray(rng(1).standard_normal((128, 4096))[:p].T)

    def signal(xx):
        a, b = xx[:, 0], xx[:, 1]
        if law == "noise":
            return np.zeros(len(xx))
        if law == "rotation":
            return 1.5 * np.sign(a + b) * np.sign(a - b)
        if law == "mixed":
            return 0.75 * np.sign(a) * (1 + np.sign(b))
        if law == "shift":
            return 1.5 * np.sign(a - 0.8) * np.sign(b + 0.8)
        first = np.sign(a) if law in ("step", "xor") else a
        second = np.sign(b) if law in ("xor", "switch") else 1.0
        return 1.5 * first * second

    y = (rng(2).random(n) < expit(signal(x))).astype(float)
    truth = expit(signal(test))
    seed = int(rng(3).integers(1 << 30))
    assert min(y.sum(), n - y.sum()) >= 3
    cv = StratifiedKFold(3, shuffle=True, random_state=int(rng(4).integers(1 << 30)))
    return x, y, test, truth, seed, list(cv.split(x, y))


def fit(name, x, y, seed):
    if name == "Fresh":
        return native_paths(x, y, seed, "fresh")
    if name == "Joint":
        return native_paths(x, y, seed, "coverage")
    if name == "Signal":
        return paths(x, y, seed)
    if name == "Global":
        return paths_global(x, y, seed)
    assert name in ("Point", "Pool")
    return fit_paths(x, y, seed, 128, 8, 3, 0.04, int(name != "Point"), name != "Pool")


def prefixes(fitted, query):
    data = encode(query, fitted[0].active, fitted[0].cuts)
    return np.array(
        [
            (
                sum(predict(data, f.init, f.splits[:k], f.values[:k]) for f in fitted)
                / len(fitted)
            ).sum(axis=1)
            for k in ROUNDS
        ]
    )


def history(name, fitted, seed):
    tr = np.stack([m.trace for m in fitted])
    present = np.stack([(m.columns() == [0, 1]).all(axis=1) for m in fitted])
    if name in ("Fresh", "Joint"):
        allowed = np.zeros_like(present)
        replay = allowed.copy()
        if name == "Joint":
            for m, f in enumerate(fitted):
                allowed[m, 1:] = f.splits[:-1, 1] >= 0
                edges, _ = schedule(len(f.active), 128, [seed, 63071, m])
                covered = (edges[1:] == f.splits[:-1, None, :2]).all(axis=2).any(axis=1)
                replay[m, 1:] = allowed[m, 1:] & ~covered
    else:
        allowed, replay = tr[:, :, 8].astype(bool), tr[:, :, 9].astype(bool)
        assert np.array_equal(allowed[:, 1:], tr[:, :-1, 7])
    assert (allowed >= replay).all()
    return tr, present, allowed, replay


def stats(hist, k):
    tr, present, allowed, replay = (z[:, :k] for z in hist)
    first = np.zeros_like(present)
    first[:, :-1] = present[:, :-1] & (present[:, :-1].cumsum(axis=1) == 1)
    return {
        "edges": int(tr[:, :, 2].sum()),
        "wins": int(present.sum()),
        "permits": int(allowed.sum()),
        "replay": int(replay.sum()),
        "granted_01": int((allowed[:, 1:] & present[:, :-1]).sum()),
        "first_01": int(first.sum()),
        "granted_first_01": int((allowed[:, 1:] & first[:, :-1]).sum()),
        "executions_01": int((replay[:, 1:] & present[:, :-1]).sum()),
        "won_again_01": int((replay[:, 1:] & present[:, :-1] & present[:, 1:]).sum()),
    }


def loss(truth, z):
    return float((np.logaddexp(0.0, z) - truth * z).mean())


def one(job, stream=640701):
    r, n, p, law = job
    x, y, test, truth, seed, folds = generate(job, stream)
    protected = stream == 640702
    names = ALTERNATIVES if protected else MODELS
    rows = []
    for model in names:
        oof = np.full((2, n), np.nan)
        for block, (a, v) in enumerate(folds):
            local = fit(model, x[a], y[a], seed + 8192 * block)
            oof[:, v] = prefixes(local, x[v])
        assert np.isfinite(oof).all()
        full = fit(model, x, y, seed + 24576)
        raw = prefixes(full, test)
        hist = history(model, full, seed + 24576)
        if protected:
            data = encode(x, full[0].active, full[0].cuts)
            widths = np.array([len(row) + 1 for row in full[0].cuts])
            scores = marginal_scores(data, widths, y)
            strongest = int(scores.argmax())
            prev = np.stack([m.columns()[:-1] for m in full])
            on_axis = (prev == strongest).any(axis=2)
        for i, k in enumerate(ROUNDS):
            slope, offset = calibration_params(oof[i], y)
            metadata = stats(hist, k)
            if protected:
                used = hist[-1][:, 1:k]
                touches = on_axis[:, : k - 1]
                metadata.update(
                    maximum=scores.max(),
                    axis=strongest,
                    on_axis=int((used & touches).sum()),
                    off_axis=int((used & ~touches).sum()),
                )
            assert metadata["edges"] == 3 * (k * p - 1)
            rows.append(
                dict(
                    repeat=r,
                    B=n,
                    p=p,
                    law=law,
                    model=model,
                    rounds=k,
                    seed=seed,
                    raw=loss(truth, raw[i]),
                    loss=loss(truth, slope * raw[i] + offset),
                    slope=slope,
                    offset=offset,
                    **metadata,
                )
            )
    return rows


def timing(stream):
    rows = []
    methods = ALTERNATIVES if stream == 640702 else MODELS[:3]
    for n, p in product(SIZES, DIM):
        x, y, _, _, seed, _ = generate((0, n, p, "xor"), stream)
        for model in methods:
            fit(model, x, y, seed + 24576)
        for trial in range(12):
            for j in range(len(methods)):
                model = methods[(j + trial) % len(methods)]
                start = perf_counter_ns()
                fit(model, x, y, seed + 24576)
                rows.append(
                    {
                        "B": n,
                        "p": p,
                        "trial": trial,
                        "position": j,
                        "model": model,
                        "ms": (perf_counter_ns() - start) / 1e6,
                    }
                )
    return pd.DataFrame(rows)


def run(args):
    stream = 640702 if args.global_rule else 640701
    prefix = "signal_global" if args.global_rule else "signal"
    count = REPS_GLOBAL if args.global_rule else REPS
    models = ALTERNATIVES if args.global_rule else MODELS
    jobs = list(product(range(count), SIZES, DIM, LAWS))
    execute = partial(one, stream=stream)
    execute(jobs[0])
    if args.action == "time":
        times = timing(stream)
        times.to_csv(HERE / f"{prefix}_time.csv", index=False)
        print(times.groupby(["B", "p", "model"]).ms.median().unstack())
        return
    results = []
    start = perf_counter_ns()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(execute, jobs), 1):
            results.extend(batch)
            if i % 64 == 0:
                print(
                    i,
                    len(jobs),
                    round((perf_counter_ns() - start) / 1e9, 1),
                    flush=True,
                )
    data = pd.DataFrame(results)
    assert len(data) == 2 * len(jobs) * len(models)
    output = HERE / f"{prefix}_rows.csv"
    if args.action == "replay":
        pd.testing.assert_frame_equal(
            data,
            pd.read_csv(output),
            check_dtype=False,
            check_exact=False,
            atol=1e-10,
            rtol=1e-9,
        )
    else:
        data.to_csv(output, index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "replay", "time"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--global-rule", action="store_true")
    run(parser.parse_args())
