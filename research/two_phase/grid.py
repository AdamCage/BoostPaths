"""Rebuild paired late/shrink fits and check eight fresh 1024-X integration grids."""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import wasserstein_distance
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).parent
SEED, PRIMARY = 91260854, 59020
K = (1, 2, 3, 8)
WORLDS = ("additive", "interaction")
ARMS = ("late", "shrink")
TRAIN, TEST = 128, 1024
REPS, FRESH = 64, 8
CHECKS = ("H", "Htest", "W", "Wnoise", "risk", "raw", "zero_train", "zero_test")


def truth(x, k, world):
    a, b = np.sign(x[:, :2]).T
    if world == "interaction":
        a = a*np.sign(x[:, 2])
        b = b*np.sign(x[:, 3])
    f = (a+.6*b)/np.sqrt(1.36)
    if k == 1:
        return f[:, None]
    theta = np.arange(k)*2*np.pi/k
    z = (.8*f[:, None]*np.array([1., -1.]) if k == 2 else
         np.outer(a, np.cos(theta)) + np.outer(b, np.sin(theta)))
    return softmax(z, axis=1)


def sample(k, world, r):
    gen = np.random.default_rng([PRIMARY, 19, r])
    x = gen.normal(size=(512, 12))[:TRAIN]
    p = truth(x, k, world)
    if k == 1:
        y = p + gen.normal(size=(TRAIN, 1))
        return x, y, 1 / y.var(ddof=1)
    labels = (p.cumsum(axis=1)[:, :-1] < gen.random((TRAIN, 1))).sum(axis=1)
    return x, np.eye(k)[labels], 1.


@lru_cache(maxsize=2)
def grids(count):
    signs = 2*((np.arange(16)[:, None] >> np.arange(4)) & 1)-1
    result = []
    for j in range(count):
        rng = np.random.default_rng([PRIMARY, 81] if j == 0 else [SEED, 2, j])
        x = rng.normal(size=(TEST, 12))
        ix = rng.permutation(np.arange(TEST) % 16)
        x[:, :4] = np.abs(x[:, :4])*signs[ix]
        assert np.all(np.bincount(ix) == 64)
        probe = np.random.default_rng([SEED, 3, j]).normal(size=(TRAIN, 12))
        result.append(np.vstack([x, probe]))
    return np.stack(result)


def streaming_fit(x, y, k, r, mode, count):
    # Independent implementation. Keep only F_t, the previous step and running sums.
    # Scores are updated for all X after fitting on the training prefix.
    features = np.vstack((x, grids(count).reshape(-1, 12))).astype(np.float32)
    forecast = np.full((len(features), k), y.mean() if k == 1 else 0.)
    tv = np.zeros(len(features))
    bend = np.zeros_like(tv)
    last = np.zeros_like(forecast)
    previous = np.zeros_like(y)
    for t in range(1, 66):
        train = forecast[:TRAIN]
        residual = y - (softmax(train, axis=1) if k > 1 else train)
        step = (.08*k)*residual
        if t > 33:
            step = .2*step + .4*previous if mode == "late" else (1/3)*step
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=6,
                                     random_state=PRIMARY*10000 + 100*r + t)
        change = tree.fit(features[:TRAIN], step).predict(features).reshape(-1, k)
        previous = change[:TRAIN].copy()
        updated = forecast + change
        if t >= 33:
            increment = updated-forecast
            if k > 1:
                increment -= increment.mean(axis=1, keepdims=True)
            if t > 33:
                tv += np.linalg.norm(increment, axis=1)
                bend += np.linalg.norm(increment-last, axis=1)
            last = increment
        forecast = updated
    h = np.divide(bend, tv, out=np.zeros_like(bend), where=tv > 1.e-12)
    return forecast[TRAIN:].reshape(count, -1, k), h[:TRAIN], h[TRAIN:].reshape(count, -1), tv


def standardized(a):
    sd = a.std()
    if sd <= 1e-12:
        raise ArithmeticError("Degenerate H scale, report affected draws before interpreting")
    return (a-a.mean())/sd


def run(job):
    k, world, r = job
    count = FRESH+1 if r < REPS else 1
    x, y, weight = sample(k, world, r)
    target = truth(grids(count)[:, :TEST].reshape(-1, 12), k, world).reshape(count, TEST, k)
    rows = []
    for mode in ARMS:
        pred, train, rest, tv = streaming_fit(x, y, k, r, mode, count)
        norm_train = standardized(train)
        for j in range(count):
            test, probe = rest[j, :TEST], rest[j, TEST:]
            f = pred[j, :TEST]
            raw = (1+np.square(f-target[j]).mean() if k == 1 else
                   (logsumexp(f, axis=1)-(f*target[j]).sum(axis=1)).mean())
            sol = standardized(test)
            sd = test.std()
            w = wasserstein_distance(train, test)
            noise = wasserstein_distance(probe, test)
            zero_test = tv[TRAIN:].reshape(count, -1)[j, :TEST] <= 1.e-12
            rows.append(dict(k=k, world=world, r=r, mode=mode, grid=j, raw=raw, risk=weight*raw,
                             H=train.mean(), Htest=test.mean(), sd=sd, sd_train=train.std(),
                             W=w, Wnoise=wasserstein_distance(test[:TRAIN], test[TRAIN:2*TRAIN]),
                             noise=noise, gap=w-noise, ratio=w/sd, probe_ratio=noise/sd,
                             gap_ratio=(w-noise)/sd, shape=wasserstein_distance(norm_train, sol),
                             probe_shape=wasserstein_distance(standardized(probe), sol),
                             zero_train=np.mean(tv[:TRAIN] <= 1.e-12), zero_test=zero_test.mean()))
    return rows


def validate(df, checks):
    orig = pd.read_csv(ROOT / "main_draws.csv.gz")
    orig = orig[orig["mode"].isin(ARMS)]
    assert set(orig.R) == {320} and set(orig.n) == {TRAIN} and set(orig["switch"]) == {33}
    pairs = df[df.grid == 0].merge(orig, on=["k", "world", "mode", "r"],
                                   validate="one_to_one", suffixes=("", "_recorded"))
    assert len(pairs) == 2*len(K)*len(WORLDS)*(REPS+2*len(checks))
    info = dict(replayed=len(pairs), extra_pairs=list(map(int, checks)),
                main_grid_draws=REPS, fresh_grids=FRESH, largest_errors={})
    for metric in CHECKS:
        delta = np.abs(pairs[metric]-pairs[metric+"_recorded"])
        info["largest_errors"][metric] = float(delta.max())
        np.testing.assert_allclose(pairs[metric], pairs[metric+"_recorded"], rtol=6e-11, atol=2e-14)
    assert df[["zero_train", "zero_test"]].max().max() == 0
    info["min_test_sd"] = df.sd.min()
    info["min_train_sd"] = df.sd_train.min()
    return info


def uncertainty(frame):
    # Two independent crossed sampling units: a pair of Train histories and
    # an entire Test grid plus its own probe. Do not count individual X as fits.
    a = frame.iloc[:, 1:].to_numpy().reshape(REPS//2, 2, FRESH).mean(axis=1)
    m = a.mean()
    row, col = a.mean(axis=1), a.mean(axis=0)
    b, g = a.shape
    residual = a-row[:, None]-col[None, :]+m
    ms = np.square(residual).sum()/((b-1)*(g-1))
    vtrain = row.var(ddof=1)/b
    vgrid = col.var(ddof=1)/g
    return dict(delta=m, train_se=np.sqrt(vtrain), grid_sd=col.std(ddof=1),
                grid_min=col.min(), grid_max=col.max(), grid_se=np.sqrt(vgrid),
                crossed_se=np.sqrt(max(0., vtrain+vgrid-ms/(b*g))),
                original=frame.iloc[:, 0].mean(), negative_grids=int((col<0).sum()))


def summarize(d):
    rows, summary = [], []
    fields = ("risk", "H", "Htest", "W", "sd", "noise", "Wnoise", "gap", "ratio",
              "probe_ratio", "gap_ratio", "shape", "probe_shape", "raw")
    for (k, world), g in d[d.r<REPS].groupby(["k", "world"]):
        pair = [g[g["mode"] == mode].set_index(["r", "grid"])[list(fields)].sort_index()
                for mode in ARMS]
        left, right = pair
        assert left.index.equals(right.index)
        dif = left - right
        dif["scale_part"] = dif.sd*(left.ratio+right.ratio)/2
        dif["ratio_part"] = dif.ratio*(left.sd+right.sd)/2
        np.testing.assert_allclose(dif.scale_part+dif.ratio_part, dif.W, atol=1.e-14)
        dif["W_90"] = left.W - .9*right.W
        dif["ratio_90"] = left.ratio - .9*right.ratio
        dif["gap_shape"] = dif["shape"]-dif.probe_shape
        for name in dif.columns:
            frame = dif[name].unstack("grid")
            assert frame.shape == (REPS, FRESH+1)
            stats = uncertainty(frame)
            meta = dict(k=k, world=world, measure=name)
            for mode, data in zip(ARMS, pair, strict=True):
                meta[mode] = data[name].unstack("grid").iloc[:, 1:].values.mean() if name in data else None
            summary.append(dict(**meta, **stats))
            for j in frame.columns:
                rows.append(dict(k=k, world=world, measure=name, grid=j,
                                 delta=frame[j].mean(), paired_se=frame[j].groupby(frame.index//2)
                                 .mean().sem()))
    return pd.DataFrame(summary), pd.DataFrame(rows)


def main():
    extra = np.random.default_rng([SEED, 1]).choice(np.arange(REPS//2, 160), 8, replace=False)
    reps = list(range(REPS)) + sorted([2*int(i)+j for i in extra for j in (0, 1)])
    jobs = list(product(K, WORLDS, reps))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, block in enumerate(pool.map(run, jobs, chunksize=2), 1):
            rows.extend(block)
            if i%80 == 0:
                print(i, "paired histories", flush=True)
    df = pd.DataFrame(rows)
    checks = validate(df, extra)
    print(checks, flush=True)
    summary, effects = summarize(df)
    summary.to_csv(ROOT/"grid-summary.csv", index=False, lineterminator="\n", float_format="%.12g")
    effects.to_csv(ROOT/"grid-effects.csv", index=False, lineterminator="\n", float_format="%.12g")
    df.to_csv(ROOT/"grid-draws.csv.gz", index=False, lineterminator="\n", float_format="%.12g",
              compression=dict(method="gzip", compresslevel=5, mtime=0))
    (ROOT/"grid-checks.json").write_text(json.dumps(checks, indent=2)+"\n",
                                         encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
