"""Exploratory paired controls for 061. Reuse the published synthetic draws only."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "maxbias"), str(HERE.parents[1] / "src")]
import simulation as sim

# isort: split
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
from sklearn.model_selection import StratifiedKFold

from boostpaths.direction import calibration_params
from boostpaths.maxbias_kernel import train
from boostpaths.symmetric import Path as BoostPath
from boostpaths.symmetric import Profile, _margin, prepare, proposals

MODES = [
    "max",
    "shuffle",
    "global_vec",
    "local_col",
    "local_vec",
    "local_mean",
    "quarter",
]
PROFILE = Profile(3, 16, 1.0, 512)


def schedules(alpha, seed, m):
    # The first column permutation is shared within each of the two pairs.
    rng = np.random.default_rng([seed, 61202, m])
    order = np.column_stack([rng.permutation(512) for _ in range(3)])
    rng = np.random.default_rng([seed, 61203, m])
    local = np.vstack(
        [
            np.column_stack([rng.permutation(16) for _ in range(3)]) + i
            for i in range(0, 512, 16)
        ]
    )
    means = np.repeat(alpha.reshape(32, 16, 3).mean(axis=1), 16, axis=0)
    return {
        "shuffle": np.take_along_axis(alpha, order, axis=0),
        "global_vec": alpha[order[:, 0]],
        "local_col": np.take_along_axis(alpha, local, axis=0),
        "local_vec": alpha[local[:, 0]],
        "local_mean": means,
        "quarter": np.full_like(alpha, 0.25),
    }


def fit_all(x, y, test, seed):
    prep = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    paths = {name: [] for name in MODES}
    extra = {name: [] for name in MODES}
    for m in range(3):
        draws = np.ascontiguousarray(
            proposals(prep, PROFILE, seed if m == 0 else [seed, 48307, m])[:, :, :3]
        )
        rng = np.random.default_rng([seed, 61201, m])
        ref = train(*prep, y, draws, init, 2, 8, rng, np.zeros((512, 3)))
        weights = ref[-1][:, :, 2].copy()
        other = schedules(weights, seed, m)
        for tag in MODES:
            w = weights if tag == "max" else other[tag]
            if tag != "quarter":
                np.testing.assert_allclose(
                    w.mean(axis=0), weights.mean(axis=0), atol=1e-12, rtol=0.0
                )
            params = ref if tag == "max" else train(*prep, y, draws, init, 3, 8, rng, w)
            trace = params[-1]
            paths[tag].append(BoostPath(init, x.shape[1], *params[:4]))
            extra[tag].append(
                [
                    np.mean(params[3][:, 0]),
                    np.mean((trace[:, :, 3] == 0) & (w > 0)),
                    np.mean(trace[:, :, 2]),
                    np.mean(trace[:, :, 3] == 0),
                ]
            )
    return {k: (_margin(paths[k], test), np.mean(extra[k], axis=0)) for k in MODES}


def one(job):
    law, j = job
    x, y, xt, truth, seed = sim.draw(law, j)
    p = expit(truth)
    cvseed = int(
        np.random.default_rng([610933, sim.LAWS.index(law), j, 4]).integers(1 << 30)
    )
    folds = list(StratifiedKFold(3, shuffle=True, random_state=cvseed).split(x, y))
    h = sha256(b"".join(v.astype("<i8").tobytes() for _, v in folds)).hexdigest()
    oof = {k: np.full(len(y), np.nan) for k in MODES}
    for k, (a, v) in enumerate(folds):
        for tag, (z, _) in fit_all(x[a], y[a], x[v], seed - 24576 + 8192 * k).items():
            oof[tag][v] = z
    out = []
    for tag, (z, stats) in fit_all(x, y, xt, seed).items():
        assert np.isfinite(oof[tag]).all()
        a, b = calibration_params(oof[tag], y)

        def risk(u):
            return np.mean(np.logaddexp(0.0, u) - p * u)

        out.append(
            {
                "law": law,
                "repeat": j,
                "seed": seed,
                "fold_hash": h,
                "mode": tag,
                "raw": risk(z),
                "cal": risk(a * z + b),
                "slope": a,
                "intercept": b,
                "mean_step_rms": stats[0],
                "lost": stats[1],
                "effective_alpha": stats[2],
                "unreached": stats[3],
                "logit_sd": z.std(),
            }
        )
    return out


def summary(df):
    ref = pd.read_csv(sim.HERE / "sim_cal_runs.csv", keep_default_na=False)
    check = df.merge(
        ref, on=["law", "repeat", "mode", "fold_hash", "seed"], validate="1:1"
    )
    assert len(check) == 384 and len(df) == 1344
    for metric in ["raw", "cal", "slope", "intercept"]:
        np.testing.assert_allclose(
            check[metric + "_x"], check[metric + "_y"], atol=1.0e-10, rtol=0.0
        )
    out = []
    for law, sub in df.groupby("law"):
        for metric in [
            "cal",
            "raw",
            "mean_step_rms",
            "lost",
            "effective_alpha",
            "logit_sd",
            "unreached",
        ]:
            z = sub.pivot(index="repeat", columns="mode", values=metric)
            assert z.shape == (64, len(MODES)) and z.notna().all().all()
            items = {k: z[k] for k in MODES}
            if metric in ("raw", "cal"):
                items.update({"max-" + k: z["max"] - z[k] for k in MODES[1:]})
                for k, v in [
                    ("local_vec", "local_col"),
                    ("global_vec", "shuffle"),
                    ("local_vec", "global_vec"),
                    ("local_col", "shuffle"),
                ]:
                    items[k + "-" + v] = z[k] - z[v]
            for name, d in items.items():
                w = t.ppf(0.975, 63) * d.std() / 8
                out.append(
                    {
                        "law": law,
                        "metric": metric,
                        "term": name,
                        "mean": d.mean(),
                        "lo": d.mean() - w,
                        "hi": d.mean() + w,
                        "wins": (d < -1e-12).sum() if "-" in name else None,
                    }
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(one, [(law, j) for law in sim.LAWS for j in range(64)])
        data = pd.DataFrame([row for block in blocks for row in block])
    results = summary(data)
    for name, df in [("timing_runs", data), ("timing_summary", results)]:
        path = HERE / (name + ".csv")
        if args.check:
            pd.testing.assert_frame_equal(
                df,
                pd.read_csv(path, keep_default_na=False, na_values=[""]),
                check_exact=False,
                atol=1e-10,
                rtol=0.0,
            )
        else:
            df.to_csv(path, index=False, lineterminator="\n")
    print(
        results.query("metric=='cal' and term.str.startswith('max-')").to_string(
            index=False
        )
    )
