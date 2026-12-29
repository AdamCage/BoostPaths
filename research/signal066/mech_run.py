"""066. Compare complete classifiers against true synthetic probabilities."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for key in ("NUMBA", "MKL", "OPENBLAS", "OMP", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "auto064")]
from signal_run import generate

from boostpaths import decisionpair as dp
from boostpaths import signalpair as sp
from boostpaths.symmetric import Path as GatePath

REPS = range(9700, 9828)
SIZES = (64, 128)
LAWS = ("xor", "switch", "shift", "linear", "step", "noise")
INTERACTIONS = LAWS[:3]
POLICIES = {
    "Signal": "auto",
    "FinalFresh": "final_fresh",
    "FinalAlways": "final_always",
    "Local": "local",
    "Fresh": "fresh",
    "Always": "coverage",
    "Off": "off",
    "Decision": None,
}
ROWS = HERE / "mech_rows.csv.gz"


def probabilities(x, law):
    """Independent specification of all six true response functions."""
    a, b = x[:, 0], x[:, 1]
    if law == "xor":
        f = np.sign(a * b)
    elif law == "switch":
        f = np.where(b < 0, -a, a)
    elif law == "shift":
        f = np.sign((a - 0.8) * (b + 0.8))
    elif law == "step":
        f = np.sign(a)
    elif law == "linear":
        f = a
    elif law == "noise":
        f = np.zeros(len(a))
    else:
        raise ValueError(law)
    return 1 / (1 + np.exp(-1.5 * f))


def history(job):
    r, n, law = job
    x, y, test, truth, seed, folds = generate((r, n, 128, law), stream=630301)
    assert x.shape == (n, 128) and test.shape == (4096, 128)
    np.testing.assert_allclose(truth, probabilities(test, law), atol=2e-15, rtol=0.0)
    draws = np.random.default_rng([630301, r, 2]).random(n)
    np.testing.assert_array_equal(y, draws < probabilities(x, law))
    assert len(folds) == 3
    return x, y, test, truth, seed, folds


def loss(truth, z, check):
    value = float(np.mean(np.logaddexp(0.0, z) - truth * z))
    if check:
        p = expit(z)
        expected = -(truth @ np.log(p) + (1 - truth) @ np.log1p(-p)) / len(truth)
        np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)
    return value


def trajectory(model):
    approved = getattr(model, "approved_", frozenset())
    offered = used = target_shown = retained = target_wins = 0
    assert len(model.paths_) in (0, 2)
    for path in model.paths_:
        assert len(path.splits) == 128
        assert path.trace[:, 2].sum() == 128 * 128 - 1
        target = np.all(path.columns() == [0, 1], axis=1)
        target_wins += int(target.sum())
        if path.trace.shape[1] == 7:
            continue
        scheduled = path.trace[:, 8].astype(bool)
        executed = path.trace[:, 9].astype(bool)
        assert not scheduled[0] and np.all(executed <= scheduled)
        offered += int(scheduled.sum())
        used += int(executed.sum())
        repeated = target[:-1] & executed[1:]
        target_shown += int(repeated.sum())
        retained += int((repeated & target[1:]).sum())
    assert used == model.repeat_count_
    return {
        "approved": len(approved),
        "approved01": int((0, 1) in approved),
        "active": int(bool(model.paths_)),
        "permits": offered,
        "replays": used,
        "replays01": target_shown,
        "wins_after01": retained,
        "wins01": target_wins,
    }


@contextmanager
def shared_within_history():
    """Private, one-job reuse. Keys and all training and query matrices checked."""
    original = sp.fit_block
    margins = GatePath.margins
    kernel_margin = dp.WeightedRanks.margin
    pair_margin = dp.pair_parts
    models = {}
    results = {}
    queries = {}

    def block(x, y, seed, policy, approved=()):
        if seed not in models:
            anchor, kernel, _ = original(x, y, seed, "off")
            models[seed] = x.copy(), y.copy(), anchor, kernel, {}
        tx, ty, anchor, kernel, pairs = models[seed]
        assert np.array_equal(tx, x) and np.array_equal(ty, y)
        key = (policy, frozenset(approved) if policy == "auto" else None)
        if key not in pairs:
            if policy == "auto":
                trained = sp.paths_validated(x, y, seed, approved)
            elif policy == "off":
                trained = []
            elif policy == "fresh":
                trained = dp.paths(x, y, seed, "fresh", members=2)
            elif policy == "coverage":
                fixed = np.ones((2, 128), dtype=bool)
                fixed[:, 0] = False
                trained = dp.paths_local(x, y, seed, fixed=fixed)
            elif policy == "local":
                trained = dp.paths_local(x, y, seed)
            else:
                raise ValueError(policy)
            pairs[key] = trained
        return anchor, kernel, pairs[key]

    def decision_block(x, y, seed, policy):
        assert policy == "auto"
        anchor, kernel, pair = block(x, y, seed, "local")
        return anchor, pair, kernel

    def reuse(model, x, fn, *args):
        # Models are retained for the entire job, so identity is not recycled.
        key = id(model), args
        if key not in results:
            queries[key] = x
            results[key] = fn(model, x, *args)
        else:
            assert queries[key] is x or np.array_equal(queries[key], x)
        return results[key]

    def gate(p, x, steps):
        return reuse(p, x, margins, tuple(steps))

    def kernel(p, x):
        return reuse(p, x, kernel_margin)

    def paired(p, x):
        return reuse(p, x, pair_margin)

    with ExitStack() as context:
        for obj, attr, fn in [
            (sp, "fit_block", block),
            (dp, "fit_base", decision_block),
            (GatePath, "margins", gate),
            (dp.WeightedRanks, "margin", kernel),
            (sp, "pair_parts", paired),
            (dp, "pair_parts", paired),
        ]:
            context.enter_context(patch.object(obj, attr, fn))
        yield
    assert len(models) == 4


def model_for(name, seed):
    if name == "Decision":
        return dp.DecisionPairBoost(seed=seed)
    return sp.SignalPairBoost(seed=seed, policy=POLICIES[name])


def checks(models, logits):
    signal = models["Signal"]
    assert signal.approved_ == frozenset(
        k for k, g in signal.gains_.items() if g > np.log(2.0)
    )
    assert len(signal.gains_) <= 24
    for name in ("FinalFresh", "FinalAlways", "Local"):
        m = models[name]
        np.testing.assert_array_equal(signal.coef_, m.coef_)
        assert signal.rho_ == m.rho_ and signal.active_ == m.active_
    if signal.repeat_count_ == 0:
        np.testing.assert_array_equal(logits["Signal"], logits["FinalFresh"])
    for name in (
        "Signal",
        "Fresh",
        "Always",
        "Off",
        "Local",
        "FinalFresh",
        "FinalAlways",
    ):
        m = models[name]
        assert m.active_ == bool(m.paths_)
        assert m.active_ == bool(np.any(m.coef_[2:4] > 0))
        if not m.active_:
            np.testing.assert_array_equal(logits[name], logits["Off"])
    for path in signal.paths_:
        selected = np.array([tuple(c) in signal.approved_ for c in path.columns()])
        np.testing.assert_array_equal(path.trace[1:, 8], selected[:-1])


def one(job):
    r, n, law = job
    x, y, test, truth, seed, folds = history(job)
    check = r == REPS.start and law in ("shift", "xor", "noise")
    models = {}
    logits = {}
    with shared_within_history():
        for name in POLICIES:
            model = model_for(name, seed).fit(x, y, folds=folds)
            models[name] = model
            logits[name] = model.decision_function(test)
    checks(models, logits)
    rows = []
    for name, model in models.items():
        z = logits[name]
        info = trajectory(model)
        error = np.nan
        if check:
            other = model_for(name, seed).fit(x, y, folds=folds)
            direct = other.decision_function(test)
            np.testing.assert_array_equal(direct, z)
            np.testing.assert_array_equal(other.coef_, model.coef_)
            assert info == trajectory(other)
            for a, b in zip(model.paths_, other.paths_, strict=True):
                np.testing.assert_array_equal(a.splits, b.splits)
                np.testing.assert_array_equal(a.values, b.values)
            error = float(np.max(np.abs(direct - z)))
        gate, kernel, main, interaction, intercept = model.coef_
        if name == "Decision":
            # 065 stores components in a different order.
            gate, main, interaction, kernel, intercept = model.coef_
        proposed = getattr(model, "gains_", {})
        rows.append(
            {
                "repeat": r,
                "B": n,
                "law": law,
                "seed": seed,
                "model": name,
                "loss": loss(truth, z, check),
                "entropy": loss(truth, np.log(truth / (1 - truth)), False),
                "rho": model.rho_,
                "alpha": model.alpha_,
                "gate": gate,
                "kernel": kernel,
                "main": main,
                "interaction": interaction,
                "intercept": intercept,
                "nominated": len(proposed),
                "nominated01": int((0, 1) in proposed),
                "different": int(not np.array_equal(z, logits["FinalFresh"])),
                **info,
                "api_max_error": error,
            }
        )
    return rows


def main(args):
    jobs = list(product(REPS, SIZES, LAWS))
    # Compile single-process before starting workers.
    start = perf_counter()
    rows = one(jobs[0])
    print("first", len(rows), round(perf_counter() - start, 1), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs[1:]), 2):
            rows.extend(batch)
            if i % 96 == 0:
                print(i, len(jobs), round(perf_counter() - start, 1), flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 12288
    if args.replay:
        pd.testing.assert_frame_equal(
            pd.read_csv(ROWS),
            table,
            check_dtype=False,
            check_exact=False,
            atol=2e-10,
            rtol=1e-10,
        )
    else:
        table.to_csv(
            ROWS,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(2, 3, 4, 5), default=4)
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args())
