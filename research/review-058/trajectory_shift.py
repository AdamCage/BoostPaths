"""Exploratory n=1000 replays of 052 shift and 053, fixed 80 trees.

Use the native 051 build and snapshots 053. No individual predictions are saved.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from boostpaths import penalty_trials as pt, penalty_real as real, penalty_oracle


DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1] / "results"
ARMS = ("lightgbm", "path", "zero", "shuffle", "l2", "catboost")
RAYS = np.random.default_rng(530588).standard_normal((80, 16))
RAYS /= np.linalg.norm(RAYS, axis=0)


def shape(z):
    v = np.diff(z, axis=1)
    curve = (np.diff(v, axis=1)**2).sum(axis=1)
    ref = 2*np.square(v-v.mean(axis=1, keepdims=True)).sum(axis=1).mean()
    residual = z-z[:, :1]-(z[:, -1:]-z[:, :1])*np.linspace(0, 1, 80)
    norms = np.linalg.norm(residual, axis=1, keepdims=True)
    normalized = np.divide(residual, norms, out=np.zeros_like(residual), where=norms > 1e-12)
    return curve, ref, residual @ RAYS, normalized @ RAYS


def project_distance(x, y):
    return np.mean([wasserstein_distance(a, b) for a, b in zip(x.T, y.T, strict=True)])


def cell(job):
    stage, source, window, repeat = job
    if stage == 52:
        b = pt.simulation(source, window, 1000)
        b["holdout"] = b["shift"]
        seed = pt.c.seed_for(52, source, window) + 9
    else:
        b = real.blocks(source, window, 1000, repeat)
        seed = 53000000 + 100000 * int(source == "prosper") + 100*window + repeat
    names = ("train", "test", "holdout")
    all_x = np.vstack([b[k].X for k in names])
    split = np.cumsum([len(b[k].y) for k in names])[:-1]
    out = []
    for arm in ARMS:
        engine = "catboost" if arm == "catboost" else "lightgbm"
        z = pt.fit_paths(engine, b["train"].X, b["train"].y, all_x, seed=seed, **pt.METHODS[arm])
        parts = np.split(z, split)
        row = dict(stage=stage, source=source, window=window, repeat=repeat, method=arm)
        tc, base, raw, unit = shape(parts[0])
        row.update(train_C=tc.mean(), train_Cpi=base, train_norm=tc.mean()/base if base else np.nan,
                   flat_train=np.mean(np.linalg.norm(unit, axis=1) < 1e-12))
        for name, logits in zip(names, parts, strict=True):
            row[name+"_loss"] = pt.loss(b[name].y, logits[:, -1])
            if name == "train":
                continue
            c, cp, r, u = shape(logits)
            row.update({name+"_C": c.mean(), name+"_Cpi": cp,
                        name+"_gap": abs(c.mean()-tc.mean()),
                        name+"_w1": wasserstein_distance(tc, c),
                        name+"_sw": project_distance(raw, r),
                        name+"_unit": project_distance(unit, u)})
        out.append(row)
    return out


def main():
    if not penalty_oracle.has_patch():
        raise RuntimeError("Run with the native BoostPaths ABI 1 build")
    keys = ["stage", "source", "window", "repeat", "method"]
    df = []
    for s, h in ((52, "shift"), (53, "real")):
        verify_cols = ("train_C", "train_Cpi", "train_loss", "test_loss", "holdout_loss",
                       "holdout_C", "holdout_Cpi")
        t = pd.read_csv(ROOT / f"0{s}/runs.csv.gz", converters=dict.fromkeys(verify_cols, float))
        t = t[(t.n == 1000) & (t["mode"] == "fixed") & (t.horizon == h) & t.method.isin(ARMS)]
        df.append(t.assign(stage=s))
    archive = pd.concat(df).set_index(keys)
    jobs = list(dict.fromkeys(k[:-1] for k in archive.index))
    assert len(jobs) == 207
    rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for i, block in enumerate(pool.map(cell, jobs), 1):
            rows.extend(block)
            if i % 36 == 0:
                print(i, "cells", flush=True)
    fresh = pd.DataFrame(rows).set_index(keys)
    assert fresh.index.equals(archive.index)
    common = list(fresh.columns.intersection(archive.columns))
    print("Verified", common, (fresh[common]-archive[common]).abs().max(), flush=True)
    np.testing.assert_allclose(fresh[common], archive[common], rtol=0., atol=1e-12)
    data = fresh.reset_index()
    stats = [k for k in fresh.columns]
    out = []
    for (stage, grp), q in data.groupby(["stage", data.source.where(data.stage == 53, "shift")]):
        window = q.groupby(["source", "window", "method"])[stats].mean()
        mean = window.groupby(level="method").mean()
        for arm in ARMS:
            row = dict(stage=stage, group=grp, method=arm, windows=len(window)//len(ARMS),
                       **mean.loc[arm].to_dict())
            m = window.xs(arm, level="method")
            for ref in ("lightgbm", "zero", "shuffle", "l2", "catboost"):
                base = window.xs(ref, level="method")
                diff = m-base
                okay = (diff.test_loss <= .01) & (diff.holdout_loss <= .01)
                simple = (diff.train_C < 0) & (diff.test_w1 < 0) & (diff.holdout_w1 < 0)
                stable = (diff.test_unit < 0) & (diff.holdout_unit < 0)
                row["ll_ok_"+ref] = int(okay.sum())
                row["joint_"+ref] = int((okay & simple).sum())
                row["joint_unit_"+ref] = int((okay & simple & stable).sum())
            out.append(row)
    data.to_csv(DIR/"trajectory_shift_cells.csv", index=False, lineterminator="\n")
    pd.DataFrame(out).to_csv(DIR/"trajectory_shift.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
