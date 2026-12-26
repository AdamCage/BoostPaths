"""Paired refits using only the sources of 054. No per-person predictions saved."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from boostpaths import label_budget as b

HERE = Path(__file__).parent
U = np.arange(17)/16
POOL = ("cat_random", "extra", "xgb")
MODELS = (*POOL, "lgb", "path", "zero", "cat_default", "cat_auto250", "cat_pre750")


def interpolate(z, t, base, inds):
    x = U*t
    loc = np.searchsorted(inds, x.astype(int))
    end = np.searchsorted(inds, np.ceil(x).astype(int))
    delta = x - x.astype(int)
    z = np.column_stack([np.full(len(z), base), z])
    return z[:, loc]*(1-delta) + z[:, end]*delta


def fit(method, x, y, tr, seed, t):
    base = logit(y[tr].mean())
    length = t
    if method in ("cat_default", "cat_auto250", "cat_pre750"):
        from catboost import CatBoostClassifier
        n = 250 if method == "cat_auto250" else 1000
        m = CatBoostClassifier(iterations=n, random_seed=seed, thread_count=1,
                               verbose=False, allow_writing_files=False).fit(x[tr], y[tr])
        base = m.get_scale_and_bias()[1]
        keys = [n] if n == 250 else [750, 1000]
        paths = []
        for length in keys:
            inds = np.unique(np.r_[np.floor(U*length), np.ceil(U*length)]).astype(int)
            z = np.column_stack([m.predict(x, ntree_end=int(k), prediction_type="RawFormulaVal",
                                            thread_count=1) for k in inds[1:]])
            paths.append(interpolate(z, length, base, inds))
        return paths
    inds = np.unique(np.r_[np.floor(U*t), np.ceil(U*t), 1280]).astype(int)
    z, _ = b.predict(method, x[tr], y[tr], x, seed, steps=inds[1:].tolist())
    return interpolate(z, length, base, inds)


def job(args):
    i, (_, task, x, y), choices = args
    store = []
    for r in range(8):
        tr, te, _ = b.partition(i, r, y)
        seed = b.model_seed(i, r, 0, 3)
        paths = {}
        for m in MODELS:
            if m == "cat_pre750":
                continue
            data = fit(m, x, y, tr, seed, choices[r, m][0])
            if m == "cat_default":
                paths["cat_pre750"], paths[m] = data
            elif m == "cat_auto250":
                paths[m] = data[0]
            else:
                paths[m] = data
        paths["blend3"] = logit(np.mean([expit(paths[m]) for m in POOL], axis=0))
        for m, z in paths.items():
            error = abs(b.loss(y[te], z[te, -1:])[0] - choices[r, m][1])
            assert error < 1e-10, (task, r, m, error)
        store.append((te, paths))

    rows = []
    for (a, (te1, left)), (b_, (te2, right)) in combinations(enumerate(store), 2):
        test = np.intersect1d(te1, te2)
        assert len(test) > 0
        for m in left:
            x1, x2 = left[m][test], right[m][test]
            dz = x1-x2
            dp = expit(x1)-expit(x2)
            out = dict(task=task, r1=a, r2=b_, n=len(test), method=m)
            for tag, d in (("logit", dz), ("prob", dp)):
                residual = d-(1-U)*d[:, :1]-U*d[:, -1:]
                out[tag+"_mae"] = np.mean(np.abs(d[:, 1:]))
                out[tag+"_final"] = np.mean(np.abs(d[:, -1]))
                out[tag+"_bend"] = np.mean(np.abs(residual[:, 1:-1]))
                out[tag+"_rms"] = np.sqrt(np.mean(d[:, 1:]**2))
            rows.append(out)
    return rows


def main():
    lookup = {}
    with Path("results/054/choices.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["draw"] == "0" and r["cap"] == "640" and r["method"] in MODELS:
                lookup.setdefault(r["task"], {})[int(r["repeat"]), r["method"]] = (
                    int(float(r["actual"])), float(r["logloss"]))
    with (HERE/"size_runs.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("cat_pre750", "cat_auto250", "blend3"):
                lookup[r["task"]][int(r["repeat"]), r["method"]] = (
                    int(float(r["trees"])), float(r["logloss"]))
    jobs = [(i, p, lookup[p[1]]) for i, p in enumerate(b.panels())]
    rows = []
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, block in enumerate(pool.map(job, jobs)):
            rows.extend(block)
            if i % 5 == 0:
                print(i+1, block[0]["task"], flush=True)
    assert len(rows) == 42*28*10
    with (HERE / "retrain.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
