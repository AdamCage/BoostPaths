"""Reanalysis of the 054 development tasks. Run from repository root."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from boostpaths import label_budget as b
from boostpaths.local_phase import GRID
from boostpaths.local_prefix import LocalPrefixBoost

OUT = Path(__file__).parent
REF = Path("results/054")
STEPS = b.STEPS[:8]
assert STEPS == [5, 10, 20, 40, 80, 160, 320, 640]


def features(z):
    step = np.diff(z, axis=1)
    length = abs(step).sum(axis=1)
    h = np.divide(abs(np.diff(step, axis=1)).sum(axis=1), length,
                  where=length > 0, out=np.zeros(len(z)))
    return np.column_stack((abs(z[:, 3]), abs(z[:, 5]), abs(z[:, 7]-z[:, 5]), h))


def smooth(f, q, loss):
    scale = f.std(axis=0)
    scale[scale <= 1e-14] = 1.
    d = (q[:, None, :] - f[None, :, :]) / scale
    w = np.exp(-.5 * (d*d).sum(axis=2))
    return (w @ loss + 24*loss.mean(0)) / (w.sum(1, keepdims=True)+24)


def predictions(z, oof_loss, local, magnitude=None):
    rows = np.arange(len(z))
    base = oof_loss.mean(0)
    t = base.argmin()
    idx = local.argmin(1)
    freq = np.bincount(idx, minlength=z.shape[1]) / len(z)
    p = expit(z)
    out = dict(cv=p[:, t], hard=p[rows, idx], full=p[:, -1],
               post=expit(.85*z[rows, idx]+.15*z[:, -1]),
               global15=expit(.85*z[:, t]+.15*z[:, -1]),
               batchmix=p @ freq, uniform=p.mean(1),
               soft=p @ softmax(-32*base),
               soft_local=(p*softmax(-32*local, axis=1)).sum(1))
    if magnitude is not None:
        out["amplitude"] = p[rows, magnitude.argmin(1)]
    info = dict(changed=np.mean(idx != t), diverse=int(np.ptp(idx) > 0),
                cv_index=t, last=int(t == z.shape[1]-1))
    return out, freq, info


def native(x, y, test, seed):
    m = LocalPrefixBoost(2, seed=seed, shrink=0).fit(x, y)
    path, risk = zip(*m._batches(test))
    score = np.concatenate(path, axis=1)[GRID]
    z = (score[:, :, 1]-score[:, :, 0]).T
    pred, freq, info = predictions(z, m.rule_.losses, np.concatenate(risk))
    np.testing.assert_allclose(pred["hard"], m.predict_proba(test)[:, 1], atol=1e-12, rtol=0)
    assert m.global_transition_ == GRID[info["cv_index"]]
    return pred, freq, info, z


def cat(x, y, test, seed, folds):
    oof = np.full((len(y), len(STEPS)), np.nan)
    for k, (a, v) in enumerate(folds):
        oof[v], _ = b.predict("cat_random", x[a], y[a], x[v], seed+k*8192, steps=STEPS)
    z, _ = b.predict("cat_random", x, y, test, seed+3*8192, steps=STEPS)
    assert np.isfinite(oof).all()
    loss = np.logaddexp(0., oof)-y[:, None]*oof
    curves = smooth(features(oof), features(z), loss)
    amp = smooth(abs(oof[:, -1:]), abs(z[:, -1:]), loss)
    pred, freq, info = predictions(z, loss, curves, amp)
    return pred, freq, info, z


def one(job):
    panel, name, x, y, r = job
    i = b.NAMES.index(name)
    tr, te, folds = b.partition(i, r, y)
    seed = b.model_seed(i, r, 0, 0)
    row = dict(panel=panel, task=name, repeat=r, n_test=len(te),
               train_hash=sha256(tr.astype("<i8").tobytes()).hexdigest())
    with threadpool_limits(limits=1):
        for kind in ("pilot", "cat"):
            args = x[tr], y[tr].astype(int), x[te]
            pred, freq, info, z = (native(*args, seed+3*8192) if kind == "pilot"
                                    else cat(*args, seed, folds))
            for key, p in pred.items():
                assert np.all((0 < p) & (p < 1))
                row[kind+"_"+key] = -np.where(y[te], np.log(p), np.log1p(-p)).mean()
            row[kind+"_shuffle"] = b.loss(y[te], z) @ freq
            for key, v in info.items():
                row[kind+"_"+key] = v
            assert row[kind+"_batchmix"] <= row[kind+"_shuffle"]+1e-12
    return row


def verify(raw):
    splits = pd.read_csv(REF/"splits.csv")
    keys = ["task", "repeat", "panel"]
    assert len(raw) == 336
    v = raw.merge(splits, on=keys, validate="1:1")
    assert len(v) == 336 and (v.n_test == v.n_eval).all() and (v.train_hash_x == v.train_hash_y).all()
    control = pd.read_csv(REF/"choices.csv").query("cap == 640 and draw == 0")
    c = control.pivot(index=keys, columns="method", values="logloss")
    d = raw.set_index(keys).join(c[["cat_random", "cat_default", "portfolio", "extra", "path", "logit"]])
    assert not d.isna().any().any()
    np.testing.assert_allclose(d.cat_cv, d.cat_random, atol=1e-11, rtol=0)
    print("Maximum CatBoost replay error", (d.cat_cv-d.cat_random).abs().max())
    return d.drop(columns=["train_hash", "n_test"]).groupby(["panel", "task"]).mean()


def summarize(task):
    reg = pd.read_csv("research/development-registry.csv")
    lookup = reg[reg.kind.str.startswith("uci-")].set_index("task")
    assert lookup.index.is_unique
    meta = lookup.loc[task.index.get_level_values("task")]
    pairs = []
    for k in ("pilot_", "cat_"):
        pairs += [(k+a, k+c) for a, c in [
            ("hard", "cv"), ("hard", "shuffle"), ("hard", "batchmix"), ("post", "global15"),
            ("soft_local", "soft"), ("soft", "cv"), ("full", "cv"), ("uniform", "cv"),
            ("batchmix", "cv"), ("shuffle", "cv"), ("hard", "soft"), ("soft_local", "hard")]]
        pairs += [(k+a, c) for a in ("hard", "cv", "soft", "soft_local", "full")
                  for c in ("cat_default", "portfolio")]
    pairs += [("cat_hard", "cat_amplitude"), ("cat_amplitude", "cat_cv"),
              ("path", "cat_default"), ("portfolio", "cat_default"), ("extra", "cat_default")]
    lines = []
    for subset, mask in [("all", np.ones(len(task), bool)), ("observed", meta.kind=="uci-observed"),
                         ("028", task.index.get_level_values(0)==28), ("033",task.index.get_level_values(0)==33)]:
        s = task.loc[np.asarray(mask)]
        n = len(s)
        ids = np.random.default_rng(81571).integers(n, size=(20000, n))
        for a, c in pairs:
            delta = (s[a]-s[c]).values
            loo = (delta.sum()-delta)/(n-1)
            lo, hi = np.quantile(delta[ids].mean(1), [.025, .975])
            lines.append(dict(subset=subset, left=a, right=c, n=n, left_mean=s[a].mean(),
                              right_mean=s[c].mean(), delta=delta.mean(), sd=delta.std(ddof=1),
                              low=lo, high=hi, median=np.median(delta), wins=(delta < -1e-12).sum(),
                              ties=(abs(delta) <= 1e-12).sum(), harm01=(delta > .01).sum(),
                              loo_min=loo.min(), loo_max=loo.max()))
    return pd.DataFrame(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    file = OUT/"bridge_runs.csv"
    if args.refit:
        jobs = [(*data, r) for data in b.panels() for r in range(8)]
        records = []
        with ProcessPoolExecutor(args.jobs) as pool:
            for j, row in enumerate(pool.map(one, jobs), 1):
                records.append(row)
                if j % 16 == 0:
                    print(j, "of", len(jobs), flush=True)
        raw = pd.DataFrame(records)
        verify(raw)
        raw.to_csv(file, index=False, lineterminator="\n")
    task = verify(pd.read_csv(file))
    summary = summarize(task)
    for name, df in (("tasks", task.reset_index()), ("effects", summary)):
        f = OUT / f"bridge_{name}.csv"
        if args.refit:
            df.to_csv(f, index=False, lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(df, pd.read_csv(f), atol=1e-12, rtol=0)
    print(summary.query("subset == 'all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
