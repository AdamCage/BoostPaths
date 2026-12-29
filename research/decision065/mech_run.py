"""065. Matched decisions on complete DecisionPairBoost synthetic fits."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for key in ("NUMBA", "MKL", "OPENBLAS", "OMP", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "auto064")]
from signal_run import generate, loss

from boostpaths import decisionpair as dp
from boostpaths.decision_kernel import paths_local

REPS = range(6560, 6592)
SIZES = (64, 128)
DESIGNS = ("iid", "copies")
LAWS = ("linear", "step", "noise", "xor", "switch", "shift")
POLICIES = {
    "Auto": "auto",
    "Fresh": "fresh",
    "Always": "coverage",
    "Permuted": "auto",
    "Off": "off",
}
MASK_SHAPE = (2, 128)
SHUFFLE_KEY = 656099
ROWS = HERE / "mech_rows.csv"


def bits(paths, col):
    masks = np.array([path.trace[:, col] for path in paths], dtype=bool)
    assert masks.shape == MASK_SHAPE and not masks[:, 0].any()
    return masks


def permute(original, seed):
    fixed = original.copy()
    for m in range(2):
        rng = np.random.default_rng([seed, SHUFFLE_KEY, m])
        rng.shuffle(fixed[m, 1:])
    assert not fixed[:, 0].any()
    assert np.array_equal(fixed.sum(axis=1), original.sum(axis=1))
    return fixed


def fits(x, y, seed, check):
    auto = paths_local(x, y, seed)
    fixed = bits(auto, 8)
    if check:
        replay = paths_local(x, y, seed, fixed=fixed)
        for a, b in zip(auto, replay, strict=True):
            np.testing.assert_array_equal(a.splits, b.splits)
            np.testing.assert_allclose(a.values, b.values, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(a.trace[:, 8:], b.trace[:, 8:])
    permuted = permute(fixed, seed)
    full = np.ones_like(fixed)
    full[:, 0] = False
    paths = {
        "Auto": auto,
        "Fresh": dp.paths(x, y, seed, "fresh", members=2),
        "Always": paths_local(x, y, seed, fixed=full),
        "Permuted": paths_local(x, y, seed, fixed=permuted),
        "Off": [],
    }
    assert np.array_equal(permuted, bits(paths["Permuted"], 8))
    assert np.array_equal(full, bits(paths["Always"], 8))
    for model, pair in paths.items():
        if model == "Off":
            continue
        assert all(path.trace[:, 2].sum() == 128 * 128 - 1 for path in pair)
    return paths


def components(x, y, seed, test, check):
    """Reuse the two Gate checkpoints and the smoothed margin on this split."""
    shared = dp.fit_base(x, y, seed, "off")
    prior = dp.baseline(y)
    common = dp.base_columns(shared, test, prior)
    assert np.all(common[:, 2:4] == 0)
    pairs = fits(x, y, seed, check)
    columns = {}
    for model, pair in pairs.items():
        z = common.copy()
        if pair:
            z[:, 2:4] = dp.pair_parts(pair, test)
            z[:, 2] -= prior
        columns[model] = z
    return columns, pairs


def coefficients(oof, y, model):
    paired = model != "Off"
    prior = np.array([0.6, 0.2, 0.1, 0.2] if paired else [0.8, 0, 0, 0.2])
    s, rho = dp.agreement(y, dp.mix(oof, 1.0) @ prior)
    alpha = 0.5 + 0.5 * float(np.clip(s / 6.0, 0.0, 1.0))
    beta = dp.calibrate(dp.mix(oof, rho), y, dp.baseline(y), alpha, paired)
    beta[-1] += dp.baseline(y)
    return s, rho, alpha, beta


def permuted_api(x, y, seed, members, *, clock):
    # Only this function is replaced inside DecisionPairBoost.fit for Permuted.
    assert members == 2 and clock
    native = paths_local(x, y, seed, members)
    fixed = np.zeros(MASK_SHAPE, dtype=bool)
    for m, path in enumerate(native):
        rng = np.random.default_rng([seed, SHUFFLE_KEY, m])
        order = rng.permutation(np.arange(1, 128))
        fixed[m, 1:] = path.trace[order, 8]
    return paths_local(x, y, seed, members, fixed=fixed)


def api_check(name, x, y, seed, folds, test, logits, coef, rho, counts):
    api = dp.DecisionPairBoost(seed=seed, policy=POLICIES[name])
    context = (
        patch.object(dp, "paths_local", permuted_api)
        if name == "Permuted"
        else nullcontext()
    )
    with context:
        api.fit(x, y, folds=folds)
    reference = api.decision_function(test)
    np.testing.assert_allclose(reference, logits, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(api.coef_, coef, rtol=1e-10, atol=1e-10)
    assert abs(api.rho_ - rho) < 1e-12
    assert api.permits_ == counts["permits"]
    assert api.repeat_count_ == counts["replays"]
    return np.max(np.abs(reference - logits))


def permissions(paths):
    if not paths or paths[0].trace.shape[1] == 7:
        return np.zeros(MASK_SHAPE, dtype=bool)
    return bits(paths, 8)


def trajectory(paths, design):
    grant = permissions(paths)
    executed = bits(paths, 9) if grant.any() else np.zeros_like(grant)
    assert np.all(executed <= grant)
    target = np.zeros_like(grant)
    for m, path in enumerate(paths):
        cols = path.columns()
        if design == "copies":
            cols = np.where(cols >= 126, cols - 126, cols)
        target[m] = np.all(np.sort(cols, axis=1) == [0, 1], axis=1)
    return {
        "permits": int(grant.sum()),
        "runs": int((grant[:, 1:] & ~grant[:, :-1]).sum()),
        "replays": int(executed.sum()),
        "wins01": int(target.sum()),
        "replays01": int((target[:, :-1] & executed[:, 1:]).sum()),
        "wins_after01": int((target[:, :-1] & executed[:, 1:] & target[:, 1:]).sum()),
    }


def one(job):
    r, n, design, law = job
    x, y, test, truth, seed, folds = generate((r, n, 128, law), stream=630301)
    if design == "copies":
        x[:, -2:] = x[:, :2]
        test[:, -2:] = test[:, :2]
    check = r == REPS.start and law in ("shift", "linear")
    oof = {key: np.full((n, 5), np.nan) for key in POLICIES}
    counts = {key: {} for key in POLICIES}
    all_data = np.arange(n)
    for k, (a, v) in enumerate([*folds, (all_data, None)]):
        query = test if v is None else x[v]
        columns, pairs = components(x[a], y[a], seed + k * 8192, query, check)
        for model in POLICIES:
            for m, total in enumerate(permissions(pairs[model]).sum(axis=1)):
                counts[model][f"mask{k}_{m}"] = int(total)
            if v is not None:
                oof[model][v] = columns[model]
    assert counts["Auto"] == counts["Permuted"]
    rows = []
    for model in POLICIES:
        assert np.isfinite(oof[model]).all()
        s, rho, alpha, beta = coefficients(oof[model], y, model)
        logits = dp.mix(columns[model], rho) @ beta[:-1] + beta[-1]
        record = trajectory(pairs[model], design)
        assert np.isfinite(logits).all()
        delta = (
            api_check(model, x, y, seed, folds, test, logits, beta, rho, record)
            if check
            else np.nan
        )
        rows.append(
            dict(
                repeat=r,
                B=n,
                design=design,
                law=law,
                seed=seed,
                model=model,
                loss=loss(truth, logits),
                agreement=s,
                rho=rho,
                alpha=alpha,
                gate=beta[0],
                main=beta[1],
                pair=beta[2],
                kernel=beta[3],
                intercept=beta[4],
                **record,
                **counts[model],
                api_max_error=delta,
            )
        )
    return rows


def run(args):
    jobs = list(product(REPS, SIZES, DESIGNS, LAWS))
    start = perf_counter()
    # Precompile kernels before launching single-threaded workers.
    rows = one(jobs[0])
    print("first", len(rows), round(perf_counter() - start, 1), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs[1:]), 2):
            rows.extend(batch)
            if i % 48 == 0:
                print(i, len(jobs), round(perf_counter() - start, 1), flush=True)
    data = pd.DataFrame(rows)
    assert len(data) == 3840
    if args.replay:
        pd.testing.assert_frame_equal(
            pd.read_csv(ROWS),
            data,
            check_dtype=False,
            check_exact=False,
            atol=2e-9,
            rtol=1e-9,
        )
    else:
        data.to_csv(ROWS, index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args())
