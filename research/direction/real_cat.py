"""Reproduce the 054 and nested-size CatBoost reference. See real_cat_design.md."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from hashlib import sha256

import catboost
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from real_data import b, jobs, index_hash


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "strategy_review"
REF = HERE.parents[1] / "results" / "054"
OUT = HERE / "real_cat_runs.csv"
TEMP = HERE / "real_cat_checkpoint.csv"
KEY = ["series", "task", "repeat", "B"]
LOSSES = ["std_full", "std_cal", "bs_std_full", "bs_std_cal"]
SCORE = LOSSES + ["auc_std_full", "auc_std_cal"]
REPLAY = {b.NAMES[i] for i in [0, 1, 22, 23]}


def cv_affine(z, y):
    # Same loss, bounds, gradient and optimizer as strategy_review/mixture.py.
    def objective(ab):
        margin = ab[0]*z+ab[1]
        shift = ab-[1., 0.]
        e = expit(margin)-y
        loss = (np.logaddexp(0., margin)-margin*y).sum()+4*(shift @ shift)
        return loss, np.array([e @ z, e.sum()])+8*shift

    opt = minimize(objective, [1., 0.], jac=True, bounds=[(0, None), (None, None)],
                   options={"ftol": 1.e-13, "gtol": 1.e-9, "maxls": 50})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def metadata(job):
    series, task, r, B, x, y, tr, te, folds, seed = job
    assert len(tr) == B and len(te) and not len(np.intersect1d(tr, te))
    if folds:
        assert len(folds) == 3
        assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(B))
        assert all(np.array_equal(np.sort(np.r_[a, v]), np.arange(B)) for a, v in folds)
    else:
        assert min(y[tr].sum(), B-y[tr].sum()) < 3
    return dict(series=series, task=task, repeat=r, B=B, train_hash=index_hash(tr),
                test_hash=index_hash(te), n_positive=int(y[tr].sum()), n_eval=len(te),
                n_eval_positive=int(y[te].sum()), n_features=x.shape[1], seed=seed,
                fallback=int(not folds))


def fit_score(x, y, test, seed):
    model = catboost.CatBoostClassifier(random_seed=seed, thread_count=1, verbose=False,
                                        allow_writing_files=False).fit(x, y)
    assert model.tree_count_ == 1000
    return model.predict(test, prediction_type="RawFormulaVal", thread_count=1)


def metrics(y, z, tag):
    p = expit(z)
    assert np.isfinite(z).all()
    return {tag: np.mean(np.logaddexp(0., z) - z*y), "bs_"+tag: np.mean((p-y)**2),
            "auc_"+tag: roc_auc_score(y, z) if np.ptp(y) else np.nan}


def one(job):
    _, _, _, B, x, y, tr, te, folds, seed = job
    info = metadata(job)
    xt, yt = x[te], y[te]
    x, y = x[tr], y[tr]
    with threadpool_limits(limits=1):
        t0 = perf_counter()
        if not folds:
            p = (y.sum()+.5)/(B+1.)
            z = np.full(len(xt), np.log(p/(1-p)))
            t1 = perf_counter()
            slope, intercept = 1., 0.
        else:
            z = fit_score(x, y, xt, seed+3*8192)
            t1 = perf_counter()
            oof = np.full(len(y), np.nan)
            for k, (a, v) in enumerate(folds):
                oof[v] = fit_score(x[a], y[a], x[v], seed+k*8192)
            assert np.isfinite(oof).all()
            slope, intercept = cv_affine(oof, y)
        calibrated = slope*z + intercept
        t2 = perf_counter()
        return dict(**info, **metrics(yt, z, "std_full"), **metrics(yt, calibrated, "std_cal"),
                    slope=slope, intercept=intercept, seconds_full=t1-t0, seconds_cal=t2-t0,
                    source="constant" if not folds else "refit")


def archive(items):
    splits = pd.read_csv(REF / "splits.csv")
    default = pd.read_csv(REF / "choices.csv").query(
        "cap == 640 and draw == 0 and method == 'cat_default'")
    mix = pd.read_csv(OLD / "mixture_runs.csv")
    keys = ["task", "repeat", "panel"]
    ref = splits.merge(mix, on=keys+["train_hash"], validate="1:1").merge(
        default, on=keys, validate="1:1")
    assert len(ref) == len(splits) == len(default) == len(mix) == 336
    np.testing.assert_allclose(ref.std_full, ref.logloss, atol=1e-11, rtol=0.)
    np.testing.assert_allclose(ref.bs_std_full, ref.brier, atol=1e-11, rtol=0.)
    ref = ref.set_index(["task", "repeat"])
    archived, replay = [], []
    for job in items:
        if job[0] != "base":
            continue
        info = metadata(job)
        rec = ref.loc[job[1:3]]
        for field in ("train_hash", "n_eval", "n_positive"):
            assert info[field] == rec[field], field
        # A slope of zero implies a unique intercept under the quadratic penalty.
        intercept = brentq(lambda w: 128*expit(w) - info["n_positive"] + 8*w, -20., 20.)
        loss0 = np.logaddexp(0., intercept) - intercept*info["n_eval_positive"]/info["n_eval"]
        if (job[1] in REPLAY and job[2] == 0) or abs(rec.std_cal - loss0) < 1e-6:
            replay.append(job)
        else:
            archived.append(dict(**info, **rec[LOSSES].to_dict(), auc_std_full=rec.auc,
                                 auc_std_cal=rec.auc, slope=np.nan, intercept=np.nan,
                                 seconds_full=np.nan, seconds_cal=np.nan, source="archive"))
    assert len(archived) + len(replay) == 336
    return archived, replay, ref


def save_atomic(rows, path):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).sort_values(KEY).to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)


def load_check(frame, data, ref, must_complete):
    assert not frame.duplicated(KEY).any()
    if must_complete:
        assert len(frame) == len(data) == 688
    truth = pd.DataFrame([metadata(d) for d in data])
    assert len(frame.merge(truth, on=truth.columns.tolist(), validate="1:1")) == len(frame)
    assert np.isfinite(frame[SCORE]).all().all()
    assert frame.seconds_full.isna().equals(frame.source == "archive")
    assert (frame.loc[frame.source != "archive", "seconds_full"] >= 0).all()
    assert (frame.loc[frame.fallback == 1, "source"] == "constant").all()
    assert (frame.loc[frame.series == "sizes", "source"] != "archive").all()
    base = frame.query("series == 'base'").set_index(["task", "repeat"])
    matched = ref.loc[base.index]
    if len(base):
        np.testing.assert_allclose(base[LOSSES], matched[LOSSES], atol=1e-11, rtol=0.)
        np.testing.assert_allclose(base.auc_std_full, matched.auc, atol=1e-12, rtol=0.)
    if must_complete:
        assert all(base.loc[(name, 0), "source"] == "refit" for name in REPLAY)
        assert (frame.query("series=='sizes'").groupby(["task", "repeat"]).test_hash.nunique() == 1).all()
        print("Source counts", frame.groupby(["series", "source"]).size().to_dict())
        print("Maximum error against archived losses", abs(base[LOSSES]-matched[LOSSES]).max().to_dict())
        print("Task means", frame.groupby(["series", "B", "task"])[SCORE].mean().groupby(
            ["series", "B"]).mean().round(7).to_string())


def fit(data, workers, resume):
    archived, check, ref = archive(data)
    new = [d for d in data if d[0] == "sizes"]
    # Process expensive fits first, without changing split-specific seeds.
    pending = check + sorted(new, key=lambda d: d[3]*d[4].shape[1], reverse=True)
    rows = archived
    if resume:
        partial = pd.read_csv(TEMP)
        load_check(partial, data, ref, False)
        completed = set(partial[KEY].itertuples(index=False, name=None))
        pending = [job for job in pending if job[:4] not in completed]
        rows = partial.to_dict("records")
    print("Pending", len(pending), "including", len(check), "planned archive checks", flush=True)
    start = perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(one, d): d[:4] for d in pending}
            for j, future in enumerate(as_completed(futures), 1):
                row = future.result()
                if row["series"] == "base":
                    rec = ref.loc[row["task"], row["repeat"]]
                    np.testing.assert_allclose([row[k] for k in LOSSES],
                                               rec[LOSSES].astype(float), atol=1e-11, rtol=0.)
                rows.append(row)
                if j % 8 == 0 or j == 1:
                    save_atomic(rows, TEMP)
                    print(j, "of", len(pending), round(perf_counter()-start, 1), "s", flush=True)
    finally:
        save_atomic(rows, TEMP)
    result = pd.read_csv(TEMP)
    load_check(result, data, ref, True)
    TEMP.replace(OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--refit", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = p.parse_args()
    assert catboost.__version__ == "1.2.10"
    data = list(jobs())
    if args.refit or args.resume:
        fit(data, args.jobs, args.resume)
    else:
        _, _, ref = archive(data)
        load_check(pd.read_csv(OUT), data, ref, True)
    print("SHA256", sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
