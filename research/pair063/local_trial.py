"""063, independent stream for the pre-specified windows from 062."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

from study063 import HERE, LAWS, calibration_params, metrics, save, synthetic

# isort: split
import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(HERE.parent / "gate062"))
from prefix import SELECTED, _loss, grow, njit, prepare, step, stream, train

from boostpaths.symmetric_kernel import predict_path

ARMS = ("Gate", "Late", "First", "Stop")


@njit(cache=True)
def continue_prediction(x, z, cols, cuts, values):
    """Keep the original summation order through the final 128 trees."""
    out = z.copy()
    for t in range(len(cols)):
        for i in range(len(x)):
            k = 0
            for d in range(cols.shape[1]):
                c = cols[t, d]
                if c < 0:
                    break
                k += (1 << d) * int(x[i, c] > cuts[t, d])
            out[i] += values[t, k]
    return out


@njit(cache=True)
def segment(xt, sizes, gaps, y, draws, rng, start, early_until):
    """Run one stretch of the real trajectory from the supplied training state."""
    rounds, depth = draws.shape[:2]
    cols = np.full((rounds, depth), -1, np.int32)
    cuts = np.zeros((rounds, depth))
    values = np.zeros((rounds, 1 << depth))
    attempts = np.zeros(depth, np.int32)
    trace = np.zeros((depth, 5))
    z = start
    old = _loss(z, y)
    for t in range(rounds):
        g, h, ids, _, gate, first = grow(
            xt,
            sizes,
            gaps,
            draws[t],
            z,
            y,
            rng,
            False,
            trace,
            attempts,
            cols[t],
            cuts[t],
        )
        chosen = first if t < early_until else gate
        z, old, w, _, _, _ = step(g, h, ids, chosen, z, y, old, -1.0)
        cols[t, chosen:] = -1
        cuts[t, chosen:] = 0.0
        values[t, : len(w)] = w
    return z, cols, cuts, values


def margins(x, y, test, seed, check=False):
    prep = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    start = np.full(len(y), init)
    out = np.zeros((len(test), 4))

    def prediction(fitted, intercept):
        return predict_path(test, intercept, *fitted[1:], np.array([len(fitted[1])]))[
            :, 0
        ]

    # Gate, Late and Stop have exactly the same first 384 trees.
    for m in range(3):
        draws, rng = stream(prep, SELECTED, 512, seed, m)
        shared = segment(*prep, y, draws[:384], rng, start, 0)
        stop = prediction(shared, init)
        branch = [segment(*prep, y, draws[384:], rng, shared[0], k) for k in (0, 128)]
        gate, late = (continue_prediction(test, stop, *tail[1:]) for tail in branch)
        first = segment(*prep, y, draws, rng, start, 128)
        out += np.column_stack((gate, late, prediction(first, init), stop))
        if check:
            # Compare segment concatenation with the unmodified Gate and Early
            # trainers, including each intervention's pre-branch prediction.
            for mode, prefixes, actual in (
                (0, [384, 512], np.column_stack((stop, gate))),
                (1, [128], predict_path(test, init, *first[1:], np.array([128]))),
            ):
                reference = train(
                    *prep,
                    y,
                    draws,
                    init,
                    mode,
                    rng,
                    np.zeros(512, np.int64),
                    np.full(512, -1.0),
                    False,
                )
                expected = predict_path(test, init, *reference[:3], np.array(prefixes))
                np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0.0)
            for part in (shared, first):
                pred = predict_path(x, init, *part[1:], np.array([len(part[1])]))
                np.testing.assert_allclose(pred[:, 0], part[0], atol=1e-13, rtol=0.0)
            for tail in branch:
                pred = predict_path(x, 0.0, *tail[1:], np.array([128]))
                np.testing.assert_allclose(
                    shared[0] + pred[:, 0], tail[0], atol=1e-13, rtol=0.0
                )
    return out / 3.0


def trial(args, check=False):
    common, x, y, test, truth, folds, seed = synthetic(*args)
    oof = np.full((len(y), len(ARMS)), np.nan)
    for k, (a, v) in enumerate(folds):
        assert not np.intersect1d(a, v).size and np.isnan(oof[v]).all()
        oof[v] = margins(x[a], y[a], x[v], seed + 8192 * k, check)
    raw = margins(x, y, test, seed + 24576, check)
    out = []
    for i, label in enumerate(ARMS):
        g, b = calibration_params(oof[:, i].copy(), y)
        err = expit(g * oof[:, i] + b) - y
        dg = err @ oof[:, i] + 8.0 * (g - 1.0)
        db = err.sum() + 8.0 * b
        assert g >= 0
        assert max(abs(db), abs(dg if g > 0 else min(0.0, dg))) < 1e-4
        z = raw[:, i]
        scores = metrics(truth, g * z + b, True)
        baseline = metrics(truth, z, True)
        out.append(
            dict(
                **common,
                model=label,
                g=g,
                offset=b,
                loss=scores["loss"],
                raw_loss=baseline["loss"],
                alignment=scores["alignment"],
                raw_alignment=baseline["alignment"],
            )
        )
    return out


def jobs():
    for r in range(3000, 3032):
        for b in (128, 64, 256) if r < 3016 else (128,):
            for p in (4, 12, 48, 128) if b == 128 else (12, 48):
                for law in LAWS:
                    yield b, p, r, law


def verify():
    # Pre-existing records independent of the trial cohort.
    ref = pd.read_csv(HERE / "sim.csv").query("model == 'Gate'")
    ref = ref.set_index(["B", "p", "repeat", "law"])
    for case in [(64, 48, 0, "noise"), (128, 12, 4, "xor"), (256, 12, 1, "switch")]:
        actual = trial(case, check=True)[0]
        expected = ref.loc[case]
        for key in ("g", "offset", "loss", "raw_loss", "alignment", "raw_alignment"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-10)
    print("verified segmented paths and calibrated reference", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verify()
    if not args.verify_only:
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, result in enumerate(pool.map(trial, jobs()), 1):
                rows.extend(result)
                if i % 96 == 0:
                    print(i, "of 1152", flush=True)
        assert len(rows) == 1152 * len(ARMS)
        save("local_trial", pd.DataFrame(rows), args.check)
