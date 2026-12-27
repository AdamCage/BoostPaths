"""Exploratory matched controls for the two development laws in local_phase/repeat.py.

Run from the root with the regularization environment. No external test data.
Without --refit, verify the recorded contrasts and agreement with repeat-runs.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import t as student
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "local_phase"
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import assessment
from boostpaths.local_phase import GRID, _features, _pilot


SEED = 60377
assessment.SERIES["repeat"] = SEED
N = 128
WORLDS = ("contrast", "additive")
R = 192
REPLAY = ["plain", "cv", "hard", "post", "post_global"]
BASE = ["cv", "global", "hard", "post", "post_global", "local", "x5", "plain"]
EXTRA = ["cat", "hgb", "fold_mean", "bag", "bag_cv", "bag_post", "end", "end_post",
         "direct_soft", "direct_global", "group_loss", "group_energy"]


def kernel(train, test):
    s = np.std(train, axis=0)
    s[s <= 1e-14] = 1.
    return np.exp(-0.5 * np.square((test[:, None] - train[None]) / s).sum(2))


def learn(x, y, query, seed):
    """Return predictions and diagnostics with no conditional target argument."""
    ref = np.empty((66, N, 1))
    bag = []
    for j, (tr, va) in enumerate(KFold(3, shuffle=True, random_state=seed).split(x)):
        future = np.vstack([x[va], query])
        fit = _pilot(x[tr], y[tr], future, 1, seed + 10000000 * (j + 1))
        ref[:, va] = fit[:, len(tr):N]
        bag.append(fit[GRID, N:, 0])
    full = _pilot(x, y, query, 1, seed)[:, N:]
    pred = full[GRID, :, 0]
    oof = ref[GRID, :, 0]
    fold_mean = np.mean(bag, axis=0)
    bag_mean = (3 * fold_mean + pred) / 4.
    rows = np.arange(len(query))
    costs = (oof - y) ** 2
    costs = (costs - costs[0]).T
    base = costs.mean(0)
    cv = base.argmin()
    weights = kernel(_features(ref), _features(full))
    indices = (weights @ costs + 24 * base).argmin(1)
    hard = pred[indices, rows]
    soft = .85 * pred + .15 * pred[-1]
    out = dict(plain=pred[-1], cv=pred[cv], hard=hard, post=soft[indices, rows],
               post_global=soft[cv], fold_mean=fold_mean[-1], bag=bag_mean[-1],
               bag_cv=bag_mean[cv], bag_post=.85 * bag_mean[cv] + .15 * bag_mean[-1])

    # Single scalar feature with the same standardization and prior, not the same mass.
    simple = kernel(abs(ref[-1] - ref[0]), abs(full[-1] - full[0]))
    terminal = (simple @ costs + 24 * base).argmin(1)
    out.update(end=pred[terminal, rows], end_post=soft[terminal, rows])
    # Train the same kernel for the actual action (soft instead of hard prefixes).
    soft_costs = ((.85 * oof + .15 * oof[-1] - y) ** 2).T
    mean_soft = soft_costs.mean(0)
    direct = (weights @ soft_costs + 24 * mean_soft).argmin(1)
    out.update(direct_soft=soft[direct, rows], direct_global=soft[mean_soft.argmin()])

    # All p columns are eligible. No access to the identity of the variance feature.
    med = np.median(x, axis=0)
    upper = x > med
    assert (upper.sum(0) == N // 2).all()
    candidate = np.stack([m.T @ costs for m in (~upper, upper)]) + 24 * base
    group_times = candidate.argmin(2)
    j_loss = int(candidate.min(2).sum(0).argmin())
    j_energy = int(abs((2 * upper - 1).T @ ((y - y.mean()) ** 2)).argmax())
    for kind, j in (("loss", j_loss), ("energy", j_energy)):
        g = (query[:, j] > med[j]).astype(int)
        out["group_" + kind] = pred[group_times[g, j], rows]

    cat = CatBoostRegressor(random_seed=seed, thread_count=1, verbose=False,
                            allow_writing_files=False).fit(x, y)
    assert cat.tree_count_ == 1000
    out["cat"] = cat.predict(query, thread_count=1)
    out["hgb"] = HistGradientBoostingRegressor(random_state=seed).fit(x, y).predict(query)
    normalized = (weights + 24 / N) / (weights.sum(1, keepdims=True) + 24)
    aux = dict(j_loss=j_loss + 1, j_energy=j_energy + 1,
               mass=weights.sum(1).mean(), end_mass=simple.sum(1).mean(),
               ess=(1 / np.square(normalized).sum(1)).mean(),
               same_soft=(indices == direct).mean())
    return out, aux


def one(job):
    world, r = job
    x, y, seed = assessment.draw("repeat", 1, world, r, N)
    query = np.random.default_rng([SEED, 91, 1, r]).normal(size=(512, 12))
    forecasts, diagnostics = learn(x, y, query, seed)
    truth = assessment.generate(query, 1, world).target[:, 0]
    normalized = {k: (1 + np.mean((f - truth)**2)) / np.var(y, ddof=1)
                  for k, f in forecasts.items()}
    return dict(world=world, r=r, seed=seed, **normalized, **diagnostics)


def compute(jobs):
    keys = [(world, r) for r in range(R) for world in WORLDS]
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, record in enumerate(pool.map(one, keys), 1):
            results.append(record)
            if i % 32 == 0:
                print(i, "of", 2 * R, flush=True)
    return pd.DataFrame(results)


def summarize(raw):
    keys = ["world", "r", "seed"]
    old = pd.read_csv(OLD / "repeat-runs.csv")[keys + BASE]
    frame = old.merge(raw, on=keys, suffixes=("_old", ""), validate="one_to_one")
    assert len(frame) == len(raw) == 2 * R
    for k in REPLAY:
        print("replay", k, abs(frame[k] - frame[k + "_old"]).max())
        np.testing.assert_allclose(frame[k], frame[k + "_old"], rtol=0., atol=1e-12)
    results = []
    for world, tab in frame.groupby("world"):
        assert sorted(tab.r) == list(range(R))
        assert np.isfinite(tab[BASE + EXTRA].to_numpy()).all()
        print(world, tab[["mass", "end_mass", "ess", "same_soft"]].mean().to_dict())
        print("selected column 5", (tab.j_loss == 5).sum(), (tab.j_energy == 5).sum())
        for left in ["post", "hard", "group_loss", "group_energy", "bag", "direct_soft"]:
            for right in BASE + EXTRA:
                if left == right:
                    continue
                d = tab[left] - tab[right]
                h = d.std(ddof=1) * student.ppf(.975, R - 1) / np.sqrt(R)
                results.append(dict(world=world, left=left, right=right,
                                    A=tab[left].mean(), B=tab[right].mean(),
                                    delta=d.mean(), lo=d.mean()-h, hi=d.mean()+h,
                                    wins=(d < -1e-12).sum(), ties=(abs(d) <= 1e-12).sum(),
                                    q95=d.quantile(.95)))
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
    a = p.parse_args()
    sample, table = [HERE / name for name in ("local_runs.csv", "local_effects.csv")]
    raw = compute(a.jobs) if a.refit else pd.read_csv(sample)
    effects = summarize(raw)
    if a.refit:
        for dst, df in ((sample, raw), (table, effects)):
            df.to_csv(dst, index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(effects, pd.read_csv(table), atol=1.e-12, rtol=0.)
    print(effects[effects.left == "post"].to_string(index=False, float_format="%.6f"))


if __name__ == "__main__":
    main()
