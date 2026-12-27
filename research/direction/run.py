"""Development study, use only study 054 and sim_data. See design.md."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import warnings
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import real_data
import sim_data
from boostpaths import direction as db

HERE = Path(__file__).parent.resolve()
GRID = (8, 16, 32, 48, 64)
NAMES = ("zero", "direction")
CONTROLS = ("shuffle", "diag", "isotropic")


def profile(x, y, xt, seed, mode, f=None):
    """Only labelled training inputs and unlabelled features enter a profile."""
    m = db.DirectionBoost(seed=seed, strength=float(mode != "zero"))
    if mode == "direction":
        return m._fit(x, y, factor=f)
    if mode == "zero":
        return m.fit(x, y)
    if mode == "shuffle":
        perm = np.arange(len(y))
        rng = np.random.default_rng([seed, 7155])
        for rows, _ in db.pilot_blocks(len(y), seed):
            perm[rows] = rng.permutation(rows)
        return m._fit(x, y, factor=f[perm])
    if mode in ("diag", "isotropic"):
        d = (f*f).sum(axis=1)
        if mode == "isotropic":
            d.fill(d.mean())
        return m._fit(x, y, diagonal=d)
    raise ValueError(mode)


def fit_all(x, y, xt, folds, seed, calibrate, controls):
    modes = NAMES + (CONTROLS if controls else ())
    pred, info = {}, {}
    info["fallback"] = int(not folds)
    for mode in NAMES:
        info.update({key+"_"+mode: 0. for key in ("seconds", "fulltime", "rms", "splits", "length",
                                                  "slope", "offset", "cvstep", "predtime")})
    info.update(dict(trace=0., rank=0., diverged=0, prefix=0))
    if not folds:
        assert min(y.sum(), len(y)-y.sum()) < 3
        base = np.full(len(xt), np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        pred = {mode:base for mode in modes}
        if calibrate:
            for mode in NAMES:
                info["slope_"+mode] = 1.
                for k in ("cal_", "cv_"):
                    pred[k+mode] = base
        return pred, info
    assert len(folds) == 3 and np.array_equal(
        np.sort(np.concatenate([v for _, v in folds])), np.arange(len(y)))
    assert all(np.array_equal(np.sort(np.r_[a, v]), np.arange(len(y))) for a, v in folds)
    trees = {}
    f = None
    for mode in modes:
        t0 = time.perf_counter()
        if calibrate and mode in NAMES:
            oof = np.full((len(y), len(GRID)), np.nan)
            for k, (a, v) in enumerate(folds):
                fit = profile(x[a], y[a], x[v], seed+k*8192, mode)
                oof[v] = fit.predict_prefixes(x[v], GRID)
            assert np.isfinite(oof).all()
            with warnings.catch_warnings(record=True) as events:
                warnings.simplefilter("always", RuntimeWarning)
                a, b = db.calibration_params(oof[:, -1], y)
            info["refined_"+mode] = int(any("Refining affine" in str(e.message) for e in events))
            for event in events:
                if "Refining affine" not in str(event.message):
                    raise RuntimeError(str(event.message))
            j = int(np.argmin(np.mean(np.logaddexp(0., oof)-y[:, None]*oof, axis=0)))
            info.update({"slope_"+mode:a, "offset_"+mode:b, "cvstep_"+mode:GRID[j]})
        t1 = time.perf_counter()
        if mode == "direction":
            f = db.pilot_factor(x, y, seed+3*8192)
        fit = profile(x, y, xt, seed+3*8192, mode, f)
        t2 = time.perf_counter()
        z = fit.predict_prefixes(xt, GRID)
        end = time.perf_counter()
        assert np.isfinite(z).all() and max(np.diff(fit.train_loss_), default=0.) < 1.e-11
        pred[mode] = z[:, -1]
        if mode in NAMES:
            if calibrate:
                pred["cal_"+mode] = a*z[:, -1]+b
                pred["cv_"+mode] = z[:, j]
            trees[mode] = [tree.splits for tree in fit.trees_]
            info.update({"seconds_"+mode:end-t0, "fulltime_"+mode:end-t1,
                         "predtime_"+mode:end-t2, "length_"+mode:fit.n_estimators_,
                         "rms_"+mode:np.mean(fit.update_norms_[16:]) if fit.n_estimators_>16 else 0.,
                         "splits_"+mode:sum(map(len, trees[mode]))})
    info["rank"] = int(np.linalg.matrix_rank(f))
    info["trace"] = (f*f).sum()
    assert trees["zero"][:16] == trees["direction"][:16]
    assert np.array_equal(pred["zero"], pred["direction"]) or len(trees["direction"])>16
    info["diverged"] = int(trees["direction"] != trees["zero"])
    info["prefix"] = next((t for t, (a, b) in enumerate(zip(trees["zero"], trees["direction"]))
                           if a != b), min(map(len, trees.values())))
    return pred, info


def metrics(data, logits, target, key, group=None, labels=None):
    q = expit(logits)
    logloss = np.logaddexp(0., logits)-target*logits
    bs = (q-target)**2+target*(1-target)
    data[key], data["bs_"+key] = logloss.mean(), bs.mean()
    if group is None:
        data["auc_"+key] = roc_auc_score(target, logits)
    else:
        data["group_"+key] = logloss[group].mean()
        data["obs_"+key] = (np.logaddexp(0., logits)-labels*logits).mean()


def real(job):
    series, task, r, B, x, y, tr, te, folds, seed = job
    assert len(tr) == B and not np.intersect1d(tr,te).size
    record = dict(series=series, task=task, repeat=r, B=B, seed=seed, n_positive=int(y[tr].sum()),
                  n_eval=len(te), train_hash=real_data.index_hash(tr), test_hash=real_data.index_hash(te))
    scores, info = fit_all(x[tr], y[tr], x[te], folds, seed, True, series=="base")
    record.update(info)
    for name, z in scores.items():
        metrics(record, z, y[te].astype(float), name)
    return record


def sim(job):
    w, r, B, p = job
    x, y, xt, prob, group, folds, seed = sim_data.draw(*job)
    record = dict(world=w, r=r, B=B, p=p, seed=seed, positives=int(y.sum()),
                  n_group=int(group.sum()), test_rate=prob.mean())
    scores, info = fit_all(x, y, xt, folds, seed, B==128 and p==12, B==128)
    record.update(info)
    labels = sim_data.test_labels(w, r, prob)
    for name, z in scores.items():
        metrics(record, z, prob, name, group, labels)
    return record


def sim_jobs():
    for r in range(32):
        for B in (128, 64, 256, 512):
            for p in (12,128):
                for w in sim_data.WORLDS:
                    yield w, r, B, p


def signature():
    files = [HERE/name for name in ("run.py", "design.md", "sim_data.py", "real_data.py")]
    files += [Path(db.__file__), Path(db.__file__).with_name("direction_kernel.py"),
              Path(db.__file__).with_name("direction_calibration.py")]
    return {f.name:sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files}


def run(series, workers, fresh=False):
    real_mode = series == "real"
    jobs = list(real_data.jobs() if real_mode else sim_jobs())
    fn = real if real_mode else sim
    output = HERE/(series+"_runs.csv")
    checkpoint = HERE/(series+"_partial.csv")
    meta = HERE/(series+"_inputs.json")
    keys = ["series","task","repeat","B"] if real_mode else ["world","r","B","p"]
    sig = signature()
    rows = []
    if checkpoint.exists() and not fresh:
        if json.loads(meta.read_text()) != sig:
            raise ValueError("Source changed during checkpointed run")
        rows = pd.read_csv(checkpoint, keep_default_na=False, float_precision="round_trip").to_dict("records")
        assert all(tuple(row[k] for k in keys) == job[:4] for row, job in zip(rows, jobs))
    else:
        meta.write_text(json.dumps(sig, indent=2)+"\n", encoding="utf-8")
    print(series, "resume from", len(rows), "of", len(jobs), flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(fn, jobs[len(rows):]):
            rows.append(record)
            if len(rows) % 64 == 0 or len(rows) == len(jobs):
                t = checkpoint.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(t, index=False, lineterminator="\n")
                t.replace(checkpoint)
                print(series, len(rows), "of", len(jobs), round(time.perf_counter()-t0, 1), flush=True)
    assert sig == signature() and len(rows) == len(jobs)
    checkpoint.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=("real", "sim"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fresh", action="store_true", help="Recompute all rows, ignoring partial results")
    args = parser.parse_args()
    run(args.series, args.jobs, args.fresh)
