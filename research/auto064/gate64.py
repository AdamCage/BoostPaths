"""Gate controls for 064. The optional CLI uses only the known 42-task panel."""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from boostpaths.direction import _data, _integer, _matrix, calibration_params
from boostpaths.maxbias import MaxBiasBoost
from boostpaths.symmetric import _folds, _margin

PROFILES = ("base", "wide", "full")
HORIZONS = (128, 256, 512)
PRIOR = np.array([0.25, 0.25, 0.5])


def _calibrate(z, y):
    """Convex logistic calibration, penalizing scale and deviations from the prior."""
    x = np.column_stack((z, np.ones(len(y))))
    # ||w - sum(w) pi||² + (sum(w) - 1)² + intercept²
    centering = np.eye(3) - PRIOR[:, None]
    penalty = np.eye(4)
    penalty[:3, :3] = 1.0 + centering.T @ centering
    target = np.r_[PRIOR, 0.0]

    def objective(w):
        diff = w - target
        scale = penalty @ diff
        logits = x @ w
        val = (np.logaddexp(0.0, logits) - y * logits).sum() + 4.0 * (diff @ scale)
        return val, x.T @ (expit(logits) - y) + 8.0 * scale

    def valid(w):
        grad = objective(w)[1]
        boundary = (w == 0) & (np.arange(4) < 3)
        projected = np.where(boundary, np.minimum(grad, 0.0), grad)
        return bool(
            np.isfinite(w).all()
            and w[:3].min() >= 0.0
            and np.abs(projected).max() < 1.0e-5
        )

    candidate = minimize(
        objective,
        target,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * 3 + [(None, None)],
        options={"ftol": 1.0e-14, "gtol": 1.0e-10, "maxls": 60},
    ).x
    if valid(candidate):
        return candidate

    # Rare early L-BFGS-B termination. The intercept is always free.
    for mask in range(8):
        basis = np.eye(4)[:, [j for j in range(4) if not mask & (1 << j)]]

        def equations(v, basis=basis):
            return basis.T @ objective(basis @ v)[1]

        def hessian(v, basis=basis):
            p = expit(x @ (basis @ v))
            h = x.T @ ((p * (1.0 - p))[:, None] * x) + 8.0 * penalty
            return basis.T @ h @ basis

        solution = least_squares(
            equations,
            basis.T @ target,
            jac=hessian,
            ftol=1.0e-13,
            gtol=1.0e-13,
            xtol=1.0e-13,
        )
        w = basis @ solution.x
        if valid(w):
            return w
    raise RuntimeError("Gate prefix calibration failed optimality checks")


def _paths(x, y, seeds, offset):
    return [
        path
        for seed in seeds
        for path in MaxBiasBoost(mode="gate")._run(x, y, seed + offset)[0]
    ]


def _features(paths, x, profile):
    if profile == "wide":
        return _margin(paths, x)[:, None]
    return sum(path.margins(x, HORIZONS) for path in paths) / len(paths)


@dataclass
class _Gate:
    paths_: list
    n_features_in_: int
    profile: str
    coef_: np.ndarray

    def decision_function(self, x):
        mat = _matrix(x, self.n_features_in_)
        z = _features(self.paths_, mat, self.profile)
        return z @ self.coef_[:-1] + self.coef_[-1]


def fit(x, y, folds, seed, profile):
    """Fit a calibrated binary Gate control using only the supplied training fold.

    base is the Gate of 063. wide averages nine paths at 512 rounds.
    full jointly weights three checkpoints on the same nine paths.
    All models expose decision_function(x) for calibrated log odds.
    """
    if profile not in PROFILES or not _integer(seed, 0):
        raise ValueError("Expected base, wide or full and a nonnegative integer seed")
    x, y = _data(x, y, False)
    seed = int(seed)
    if len(y) < 9:
        raise ValueError("Require at least nine labelled rows")
    if profile == "base" or min(y.sum(), len(y) - y.sum()) < 3:
        return MaxBiasBoost(mode="gate", seed=seed).fit(x, y, folds=folds)
    seeds = [seed] + [
        int(np.random.default_rng([seed, 640071, j]).integers(1 << 32)) for j in (1, 2)
    ]
    oof = np.full((len(y), 1 if profile == "wide" else 3), np.nan)
    for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
        if np.ptp(y[a]) == 0:
            raise ValueError("Each training split must include both classes")
        trained = _paths(x[a], y[a], seeds, 8192 * k)
        oof[v] = _features(trained, x[v], profile)
    if not np.isfinite(oof).all():
        raise ValueError("Invalid out-of-fold predictions")
    if profile == "wide":
        coef = np.asarray(calibration_params(oof[:, 0], y))
    else:
        coef = _calibrate(oof, y)
    return _Gate(_paths(x, y, seeds, 24576), x.shape[1], profile, coef)


def _summary(frame):
    from scipy.stats import t

    # A fallback prediction is included in the task means.
    tasks = frame.groupby(["task", "profile"])[["loss", "brier", "auc"]].mean()
    print("Task means")
    print(tasks.groupby("profile").mean().round(7))
    print("Paired log loss")
    z = tasks.loss.unstack()
    for a, b in (("wide", "base"), ("full", "wide"), ("full", "base")):
        d = z[a] - z[b]
        width = t.ppf(0.975, len(d) - 1) * d.sem()
        leave = (d.sum() - d) / (len(d) - 1)
        print(
            a,
            b,
            np.round([d.mean(), d.mean() - width, d.mean() + width, d.median()], 7),
            "wins",
            (d < 0).sum(),
            "losses > 0.01",
            (d > 0.01).sum(),
            "LOO",
            np.round([leave.min(), leave.max()], 7),
            "extremes",
            d.idxmin(),
            d.min().round(7),
            d.idxmax(),
            d.max().round(7),
        )
    print("CPU and elapsed seconds (medians, means)")
    sample = frame.loc[frame.kind != "constant"]
    print(sample.groupby(["kind", "profile"])[["cpu", "wall"]].agg(["median", "mean"]))
    print("Full weights (mean)")
    print(sample[sample.profile == "full"][["w128", "w256", "w512"]].mean())


def _pilot(timing=False):
    """Paired pilot. Read only the development panel specified in gate_plan.md."""
    sys.path.insert(0, str(HERE.parent / "maxbias"))
    import pandas as pd
    import study
    from threadpoolctl import threadpool_limits

    cases = list(study.jobs("development"))
    assert len(cases) == 168 and {j[3] for j in cases} == {128}
    if timing:
        # A separate pass on the same 14 open splits used for timing in 062.
        selected = study.read(HERE.parent / "gate062" / "dev_timing.csv")
        subset = set(zip(selected.task, selected["repeat"], strict=True))
        cases = [j for j in cases if j[1:3] in subset]
        assert len(cases) == len(subset) == 14
    old = study.read(HERE.parent / "pair063" / "real.csv")
    ref = old.query("panel == 'dev' and model == 'Gate'").set_index(["task", "repeat"])
    assert len(ref) == 168 and ref.index.is_unique
    rows = []
    rng = np.random.default_rng(640072)
    with threadpool_limits(limits=1):
        # Warm up on previously used open tasks, including a binary feature panel.
        for name in ("wdbc", "votes"):
            _, _, _, _, x, y, a, v, folds, seed = next(j for j in cases if j[1] == name)
            for mode in PROFILES:
                fit(x[a], y[a], folds, seed, mode).decision_function(x[v])
        for k, job in enumerate(cases, 1):
            _, name, rep, _, xx, yy, a, v, folds, seed = job
            old_row = ref.loc[name, rep]
            meta = study.metadata(job)
            for key in ("seed", "train_hash", "test_hash", "fold_hash"):
                assert meta[key] == old_row[key]
            x, y, test, yt = xx[a], yy[a], xx[v], yy[v]
            kind = (
                "constant"
                if not folds
                else "binary"
                if all(np.unique(c).size <= 2 for c in x.T)
                else "ordinary"
            )
            final = {}
            for mode in rng.permutation(PROFILES):
                start, start_cpu = time.perf_counter(), time.process_time()
                clf = fit(x, y, folds, seed, str(mode))
                if timing:
                    mid, mid_cpu = time.perf_counter(), time.process_time()
                logits = clf.decision_function(test)
                cpu = time.process_time() - start_cpu
                wall = time.perf_counter() - start
                scores = study.metrics(yt, logits)
                if mode == "base":
                    for label, value in scores.items():
                        np.testing.assert_allclose(
                            value, old_row[label], atol=1e-12, rtol=0.0, equal_nan=True
                        )
                elif folds:
                    final[mode] = _margin(clf.paths_, test)
                weights = clf.coef_[:3] if folds and mode == "full" else [np.nan] * 3
                rows.append(
                    {
                        "task": name,
                        "repeat": rep,
                        "profile": mode,
                        "kind": kind,
                        "cpu": cpu,
                        "wall": wall,
                        "w128": weights[0],
                        "w256": weights[1],
                        "w512": weights[2],
                        **scores,
                    }
                )
                if timing:
                    rows[-1].update(
                        fit_cpu=mid_cpu - start_cpu,
                        fit_wall=mid - start,
                        pred_cpu=cpu - (mid_cpu - start_cpu),
                        pred_wall=wall - (mid - start),
                    )
            if folds:
                np.testing.assert_array_equal(final["wide"], final["full"])
            if k % 24 == 0:
                print("pilot", k, len(cases), flush=True)
    data = pd.DataFrame(rows)
    assert len(data) == len(cases) * len(PROFILES)
    if timing:
        columns = ["fit_cpu", "fit_wall", "pred_cpu", "pred_wall"]
        print(data[["task", "profile", *columns]].to_string(index=False))
        print(data.groupby(["kind", "profile"])[columns].median())
    else:
        _summary(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--pilot", action="store_true")
    command.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    _pilot(args.timing)
