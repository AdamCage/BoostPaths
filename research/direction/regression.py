"""Exploratory paired regression checks. See regression_design.md."""
import os
for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[env_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "strategy_review")]
import stress
from boostpaths import direction, direction_kernel


N, R, L2 = 128, 32, 4.
WORLDS = (*stress.WORLDS, "diabetes")
MODELS = ("direction", "zero", "cat")
KEYS = [(w, r) for r in range(R) for w in WORLDS]
PART = HERE / "regression_partial.csv"
OUT = HERE / "regression_runs.csv"
META = HERE / "regression_meta.json"
EFFECTS = HERE / "regression_effects.csv"
MEANS = HERE / "regression_means.csv"
DIABETES = load_diabetes(scaled=False, return_X_y=True)


def digest(*arrays):
    h = sha256()
    for arr in arrays:
        h.update(np.asarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def provenance():
    files = [Path(__file__), HERE / "regression_design.md", Path(stress.__file__),
             Path(direction.__file__), Path(direction_kernel.__file__)]
    return dict(python=platform.python_version(), scipy=scipy.__version__, sklearn=sklearn.__version__,
                catboost=catboost.__version__, numpy=np.__version__, pandas=pd.__version__,
                diabetes_sha256=digest(*DIABETES), sha256_lf={
                    f.resolve().relative_to(ROOT).as_posix():
                    sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files})


def data(world, r):
    if world == "diabetes":
        x, y = DIABETES
        assert x.shape == (442, 10)
        order = np.random.default_rng([72432, r]).permutation(len(y))
        tr, te = order[:N], order[N:]
        assert np.intersect1d(tr, te).size == 0
        return x[tr], y[tr], x[te], y[te], np.zeros(len(te)), y[tr].var(ddof=1)
    rng = np.random.default_rng([72431, r])
    x, y, _, _, scale = stress.law(world, rng.normal(size=(N, 17)))
    xt, _, truth, floor, check = stress.law(world, rng.normal(size=(512, 17)))
    assert check == scale == (4.25 if world == "equal" else 2.625)
    return x, y, xt, truth, floor, scale


def split(r):
    pos = np.arange(N)
    folds = list(KFold(3, shuffle=True, random_state=72432000+r).split(pos))
    assert all(np.array_equal(np.sort(np.r_[a, v]), pos) for a, v in folds)
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), pos)
    return folds


def affine(oof, y):
    m, s = y.mean(), y.std(ddof=1)
    assert s > 0
    design = np.column_stack(((oof-m)/s, np.ones(len(y))))
    H = design.T @ design + L2*np.eye(2)
    rhs = design.T @ ((y-m)/s) + np.array([L2, 0.])
    coef = np.linalg.solve(H, rhs)
    if coef[0] < 0:
        coef = np.array([0., rhs[1]/H[1, 1]])
    grad = H @ coef - rhs
    assert abs(grad[1]) < 1e-9 and coef[0] >= 0.
    assert (grad[0] >= -1e-9 if coef[0] == 0 else abs(grad[0]) < 1e-9)
    return m, s, *coef


def learn(kind, x, y, query, seed):
    if kind == "cat":
        model = catboost.CatBoostRegressor(random_seed=seed, verbose=False, thread_count=1,
                                            allow_writing_files=False).fit(x, y)
        assert model.tree_count_ == 1000
        return model.predict(query, thread_count=1), None
    model = direction.DirectionBoost(seed=seed, regression=True, strength=float(kind=="direction"))
    model.fit(x, y)
    assert np.max(np.diff(model.train_loss_)) <= 1e-10
    return model.predict(query), model


def forecast(x, y, query, r):
    """Only labelled training inputs and unlabelled query features."""
    seed = 72431000 + 32768*r
    folds = split(r)
    pred = dict(constant=np.full(len(query), y.mean()))
    info = dict(seed=seed, train_hash=digest(x, y), test_hash=digest(query))
    structure = {}
    for kind in MODELS:
        t0 = perf_counter()
        oof = np.full(len(y), np.nan)
        for k, (a, v) in enumerate(folds):
            oof[v], _ = learn(kind, x[a], y[a], x[v], seed+8192*k)
        assert np.isfinite(oof).all()
        m, s, slope, shift = affine(oof, y)
        t1 = perf_counter()
        z, model = learn(kind, x, y, query, seed+8192*3)
        t2 = perf_counter()
        pred[kind] = z
        pred["cal_"+kind] = m + slope*(z-m) + s*shift
        info.update({"slope_"+kind:slope, "shift_"+kind:shift,
                     "seconds_"+kind:t2-t0, "seconds_full_"+kind:t2-t1})
        if model is not None:
            structure[kind] = [tree.splits for tree in model.trees_]
            info["trace_"+kind] = model.trace_
            info["n_trees_"+kind] = model.n_estimators_
    assert structure["direction"][:16] == structure["zero"][:16]
    info["different"] = int(structure["direction"] != structure["zero"])
    return pred, info


def one(key):
    world, r = key
    x, y, query, truth, floor, scale = data(world, r)
    with threadpool_limits(limits=1):
        forecasts, extra = forecast(x, y, query, r)
    row = dict(world=world, r=r, n_test=len(query), var_y=scale,
               floor=floor.mean()/scale, **extra)
    for name, f in forecasts.items():
        risk = (f-truth)**2 + floor
        row[name] = risk.mean()/scale
        row["raw_"+name] = risk.mean()
    return row


def fit(workers, resume):
    info = provenance()
    if resume:
        assert info == json.loads(META.read_text())
        rows = pd.read_csv(PART, keep_default_na=False).to_dict("records")
    else:
        META.write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        rows = []
    done = {(row["world"], row["r"]) for row in rows}
    todo = [k for k in KEYS if k not in done]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, k): k for k in todo}
        for future in as_completed(futures):
            rows.append(future.result())
            tmp = PART.with_suffix(".tmp")
            pd.DataFrame(rows).sort_values(["world", "r"]).to_csv(tmp,index=False,lineterminator="\n")
            tmp.replace(PART)
            if len(rows) == 1 or len(rows) % 8 == 0:
                print(len(rows), "/", len(KEYS), round(perf_counter()-start,1), "s", flush=True)
    assert info == provenance()
    assert sorted((row["world"], row["r"]) for row in rows) == sorted(KEYS)
    PART.replace(OUT)


def summarize(frame, replay):
    assert len(frame) == len(KEYS)
    assert sorted(zip(frame.world, frame.r)) == sorted(KEYS)
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    assert frame.train_hash.is_unique and (frame.trace_zero == 0).all()
    assert (frame.trace_direction > 0).all()
    assert frame[frame.world!="diabetes"].groupby("r").test_hash.nunique().eq(1).all()
    for key in frame.itertuples():
        x, y, xt, truth, floor, scale = data(key.world, key.r)
        assert key.train_hash == digest(x, y) and key.test_hash == digest(xt)
        assert key.n_test == len(xt) and np.isclose(key.var_y, scale)
        np.testing.assert_allclose(key.constant, ((truth-y.mean())**2 + floor).mean()/scale,
                                   atol=1e-12, rtol=0.)
    if replay:
        for world in WORLDS:
            expected = frame[(frame.world == world) & (frame.r == 0)].reset_index(drop=True)
            new = pd.DataFrame([one((world,0))])
            cols = [k for k in new if not k.startswith("seconds")]
            pd.testing.assert_frame_equal(new[cols], expected[cols], atol=1e-11, rtol=0.)
            print("Replayed", world, flush=True)
    candidates = ["constant", *MODELS, *["cal_"+m for m in MODELS]]
    for name in candidates:
        np.testing.assert_allclose(frame["raw_"+name], frame[name]*frame.var_y, atol=1e-10,rtol=0.)
    pairs = [("cal_direction", "cal_cat"), ("cal_direction", "cal_zero"),
             ("direction", "cat"), ("direction", "zero"), ("direction", "cal_cat"),
             ("cal_zero", "cal_cat"), ("zero", "cat")]
    pairs += [("cal_"+name,name) for name in MODELS]
    pairs += [(name, "constant") for name in candidates[1:]]
    rows = []
    for world, tab in frame.groupby("world"):
        for a,b in pairs:
            d = tab[a] - tab[b]
            half = student.ppf(.975,R-1)*d.std(ddof=1)/np.sqrt(R)
            rows.append(dict(world=world, left=a, right=b, mean_a=tab[a].mean(), mean_b=tab[b].mean(),
                             delta=d.mean(), lower=d.mean()-half, upper=d.mean()+half,
                             raw_delta=(d*tab.var_y).mean(), wins=int((d < -1e-12).sum()),
                             harm01=int((d > .01).sum()), q95=d.quantile(.95)))
    means = frame.groupby("world")[candidates+["different","slope_direction","slope_zero",
                                             "slope_cat","trace_direction"]].mean().reset_index()
    return means, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refit", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1,9))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    assert catboost.__version__ == "1.2.10"
    if args.refit or args.resume:
        fit(args.jobs, args.resume)
    assert provenance() == json.loads(META.read_text())
    means, effects = summarize(pd.read_csv(OUT, keep_default_na=False), args.replay)
    for frame, path in ((means, MEANS), (effects, EFFECTS)):
        if args.refit or args.resume:
            frame.to_csv(path, index=False, lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path,keep_default_na=False),
                                          atol=1e-12,rtol=0.)
    print(means.round(6).to_string(index=False))
    print(effects.query("left=='cal_direction'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
