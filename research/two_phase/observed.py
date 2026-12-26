"""Exploratory paired trials on the three fixed, built-in development examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import platform

import catboost
import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp, softmax
from scipy.stats import wasserstein_distance
import sklearn
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from boostpaths import phase_model

HERE = Path(__file__).parent
DESIGN = "f654e4d1f4b7aedd858fd64f3f13115ff14b7b4f2c30e50f5fe77b366e7c0036"
DATA = ("breast_cancer", "digits", "diabetes")
MODES = ("plain", "shrink", "late", "fast", "push", "early", "even", "inertia",
         "constant", "short", "slow", "damp", "all_memory", "reset")
STOP = ("constant", "frequency", "short", "stop")
METHODS = MODES + ("stop", "frequency", "cat750", "cat1000")
B = 128
REPS = 16


def digest(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(j):
    x, y = (load_breast_cancer, load_digits, load_diabetes)[j](
        return_X_y=True, **({"scaled": False} if j == 2 else {}))
    k = (2, 10, 1)[j]
    assert x.shape == ((569, 30), (1797, 64), (442, 10))[j]
    return np.asarray(x, dtype=np.float64), y.astype(float if k == 1 else int), k


def indices(j, r, n):
    order = np.random.default_rng([593041, j, r]).permutation(n)
    np.testing.assert_array_equal(np.sort(order), np.arange(n))
    return order[:B], order[B:2*B], order[2*B:]


def metadata():
    assert digest(HERE/"observed-design.md") == DESIGN
    sources = {}
    for j, task in enumerate(DATA):
        x, y, k = load(j)
        sources[task] = dict(n=len(y), d=x.shape[1], k=k,
                             arrays=sha256(x.astype("<f8").tobytes()+y.astype("<f8").tobytes()).hexdigest())
    return dict(design=DESIGN, addendum=digest(HERE/"observed-addendum.md"), engine=digest(phase_model.__file__),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, catboost=catboost.__version__, pandas=pd.__version__,
                sources=sources)


def center(z, k):
    if k == 1:
        return z
    if k == 2:
        return np.concatenate([-.5*z, .5*z], axis=-1)
    return z-z.mean(axis=-1, keepdims=True)


def reference(x, y, test, k, seed):
    cls = catboost.CatBoostRegressor if k == 1 else catboost.CatBoostClassifier
    model = cls(random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False).fit(x, y)
    assert model.tree_count_ == 1000
    if k > 1:
        np.testing.assert_array_equal(model.classes_, np.arange(k))
    both = np.vstack([x, test])
    ids = model.calc_leaf_indexes(both, thread_count=1)
    count = model.get_tree_leaf_counts().astype(int)
    scale, bias = model.get_scale_and_bias()
    width = k if k > 2 else 1
    values = model.get_leaf_values().reshape(-1, width)
    assert len(values) == count.sum()
    raw = np.empty((1001, len(both), width))
    raw[0] = bias
    raw[1:] = scale * values[(ids + (count.cumsum()-count)).T]
    np.cumsum(raw, axis=0, out=raw)
    err = 0.
    for t in (1, 375, 500, 750, 1000):
        pred = model.predict(both, ntree_end=t, prediction_type="RawFormulaVal", thread_count=1)
        err = max(err, np.max(abs(raw[t]-pred.reshape(len(both), width))))
    assert err < 1e-9, err
    return center(raw, k), err


def metrics(z, y, k, scale):
    if k == 1:
        sq = (y-z[:, 0])**2
        return dict(risk=sq.mean(), norm_mse=sq.mean()/scale)
    loss = logsumexp(z, axis=1)-z[np.arange(len(y)), y]
    out = dict(risk=loss.mean(), acc=(np.argmax(z, axis=1) == y).mean())
    if k == 2:
        out["auc"] = roc_auc_score(y, z[:, 1]-z[:, 0])
    return out


def ratio(a, b):
    return np.divide(a, b, where=b > 1.e-12, out=np.zeros_like(a))


def geometry(z, start, end):
    # The first measured update is z[start+1]-z[start], after a preceding tree.
    v = np.diff(z[start:end+1], axis=0)
    prev = z[start]-z[start-1]
    total = np.linalg.norm(v, axis=2).sum(axis=0)
    jumps = np.linalg.norm(np.diff(v, axis=0), axis=2).sum(axis=0)
    boundary = np.linalg.norm(v[0]-prev, axis=1)
    net = np.linalg.norm(z[end]-z[start], axis=1)
    fields = dict(amp=total/(end-start), h=ratio(jumps+boundary, total),
                  inner=ratio(jumps, total), q=ratio(np.maximum(total-net, 0), total))
    fields["zero"] = (total <= 1e-12).astype(float)
    for bins, tag in [(8,"coarse"), (32,"grid")]:
        if end-start < bins:
            continue
        idx = start + np.arange(bins+1)*(end-start)//bins
        grouped = np.diff(z[idx], axis=0)
        fields[tag] = ratio(np.linalg.norm(np.diff(grouped, axis=0), axis=2).sum(axis=0),
                               np.linalg.norm(grouped, axis=2).sum(axis=0))
    out = {}
    for key, vals in fields.items():
        a, b = vals[:B], vals[B:]
        out["train_"+key], out["test_"+key] = a.mean(), b.mean()
        out["w1_"+key] = wasserstein_distance(a, b)
        if key == "h":
            n = min(len(b)//2, B)
            out["test_test_h"] = wasserstein_distance(b[:n], b[n:2*n])
    return out


def assess(name, z, y, k, scale):
    t = len(z)-1
    assert z.shape == (t+1, len(y), k) and np.isfinite(z).all()
    if k > 1:
        assert np.max(abs(z.sum(axis=2))) < 1.e-9
    mid = t//2 if name.startswith("cat") else min(33, t)
    out = dict(method=name, trees=t)
    for step, prefix in [(0, "init"), (min(1, t), "one"), (mid, "mid"), (t, "end")]:
        for side, s in [("train", slice(None,B)), ("test", slice(B,None))]:
            values = metrics(z[step, s], y[s], k, scale)
            out.update({f"{prefix}_{side}_{key}": val for key,val in values.items()})
    if mid > 1:
        out.update({"early_"+key:val for key,val in geometry(z, 1, mid).items()})
    if mid < t:
        out.update({"late_"+key:val for key,val in geometry(z, mid, t).items()})
    u = np.linspace(mid, t, 17)
    f = (u-u.astype(int))[:, None, None]
    sample = z[u.astype(int), B:]*(1-f) + z[np.ceil(u).astype(int), B:]*f
    return out, sample


def single(j, r, side, x, y, test, test_y, k):
    seed = 5935000+100000*j+1000*r+100*side
    assert k == 1 or np.array_equal(np.unique(y), np.arange(k))
    yy = np.r_[y, test_y]
    scale = np.var(y, ddof=1) if k == 1 else 1.
    results, samples = [], {}

    def store(name, z, err=0.):
        vals, samples[name] = assess(name, z, yy, k, scale)
        results.append(dict(task=DATA[j], repeat=r, side=side, seed=seed, n_test=len(test),
                            variance=scale, cat_check=err, **vals))

    plain = phase_model.fit_path(x, y, test, k, "plain", seed)
    for mode in MODES:
        z = plain if mode == "plain" else phase_model.fit_path(x, y, test, k, mode, seed)
        assert z.shape == (66, len(yy), k)
        if mode not in ("short", "constant"):
            np.testing.assert_array_equal(z[:2], plain[:2])
        if mode in ("shrink", "late", "inertia", "damp", "reset"):
            np.testing.assert_array_equal(z[:34], plain[:34])
        if mode == "constant":
            assert (z == z[0]).all()
            z = z[:1]
        if mode == "short":
            assert (z[33:] == z[33]).all()
            z = z[:34]
        store(mode, z)
    store("stop", plain[:34])
    freq = plain[:1].copy()
    if k > 1:
        f = np.log((np.bincount(y, minlength=k)+.5)/(len(y)+.5*k))
        freq[:] = f-f.mean()
    store("frequency", freq)
    cat, err = reference(x, y, test, k, seed)
    store("cat750", cat[:751], err)
    store("cat1000", cat, err)
    return results, samples


def compare(name, a, b, k):
    out = {}
    for tag in (["raw", "prob"] if k > 1 else ["raw"]):
        d = a-b if tag == "raw" else softmax(a, axis=2)-softmax(b, axis=2)
        out[tag+"_final"] = np.linalg.norm(d[-1], axis=1).mean()
        if name not in STOP:
            w = np.linspace(0., 1., 17)[:, None, None]
            e = d-(1-w)*d[:1]-w*d[-1:]
            out[tag+"_bend"] = np.linalg.norm(e[1:-1], axis=2).mean()
            out[tag+"_distance"] = np.linalg.norm(d, axis=2).mean()
    return out


def trial(job):
    j, r = job
    x, y, k = load(j)
    a, b, te = indices(j, r, len(y))
    with threadpool_limits(limits=1):
        ra, sa = single(j, r, 0, x[a], y[a], x[te], y[te], k)
        rb, sb = single(j, r, 1, x[b], y[b], x[te], y[te], k)
    pairs = [dict(task=DATA[j], repeat=r, method=name, **compare(name, sa[name], sb[name], k))
             for name in METHODS]
    divisor = np.sqrt(k if k > 1 else (ra[0]["variance"]+rb[0]["variance"])/2)
    for p in pairs:
        p["d"] = p.get("raw_bend", np.nan)/divisor
        p["final_scaled"] = p["raw_final"]/divisor
    return ra+rb, pairs


def refit(jobs):
    info = metadata()
    assert 1 <= jobs <= 4
    runs, pairs = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, (rs, ps) in enumerate(pool.map(trial, [(j,r) for r in range(REPS) for j in range(3)]), 1):
            runs.extend(rs)
            pairs.extend(ps)
            if j % 3 == 0:
                print(j, "of", 3*REPS, "pairs", flush=True)
    assert info == metadata()
    for name, rows in [("runs", runs), ("pairs", pairs)]:
        pd.DataFrame(rows).to_csv(HERE/f"observed_{name}.csv", index=False, lineterminator="\n")
    (HERE/"observed_meta.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


def coverage(frame, keys, ranges):
    observed = frame.set_index(keys).sort_index()
    expected = pd.MultiIndex.from_product(ranges, names=keys).sort_values()
    pd.testing.assert_index_equal(observed.index, expected)


def verify(runs, pairs, replay=False):
    info = json.loads((HERE/"observed_meta.json").read_text(encoding="utf-8"))
    current = metadata()
    for key in ["design", "addendum", "sources"]:
        assert current[key] == info[key], key
    for key in ["sklearn", "numpy", "scipy", "catboost", "pandas", "python", "engine"]:
        if current[key] != info[key]:
            print("Changed since recorded fit", key, current[key], "vs", info[key])
    keys = ["task","repeat","method"]
    coverage(runs, keys+["side"], [DATA, range(REPS), METHODS, (0,1)])
    coverage(pairs, keys, [DATA, range(REPS), METHODS])
    assert runs.cat_check.max() < 1.e-9
    assert np.isfinite(runs[["end_train_risk","end_test_risk","variance"]].to_numpy()).all()
    assert (runs.end_test_risk >= 0.).all()
    mask = runs.method.isin(STOP)
    assert runs.late_train_h.isna().equals(mask)
    assert pairs.d.isna().equals(pairs.method.isin(STOP))
    for phase in ["early","late"]:
        for val in ["h","inner","q","amp","coarse","zero"]:
            train, test, w = [runs[f"{phase}_{q}_{val}"].to_numpy() for q in ["train","test","w1"]]
            use = ~np.isnan(train)
            assert np.isfinite(w[use]).all() and (abs(train-test)[use] <= w[use]+1.e-10).all()
            if val in ["q","zero","inner","coarse"]:
                limit = 1. if val in ["q","zero"] else 2.
                all_vals = np.r_[train[use], test[use]]
                assert (all_vals >= 0.).all() and (all_vals <= limit+1.e-10).all()
    small = runs[runs.method.isin(set(MODES)-{"short","constant"})]
    np.testing.assert_allclose(small.late_train_grid, small.late_train_inner, atol=1e-10, rtol=0)
    for field in ["one_test_risk","one_train_risk"]:
        assert small.groupby(["task","repeat","side"])[field].nunique().max() == 1
    small = runs[runs.method.isin(["shrink","late","plain","damp","inertia","reset","stop"])]
    for field in ["mid_test_risk","mid_train_risk","early_train_h","early_test_h"]:
        assert small.groupby(["task","repeat","side"])[field].nunique().max() == 1
    for j, task in enumerate(DATA):
        x,y,k = load(j)
        sub = runs[runs.task==task]
        assert (sub.n_test == len(y)-2*B).all()
        assert (sub.seed == 5935000+100000*j+1000*sub.repeat+100*sub.side).all()
        const = sub[sub.method=="constant"]
        if k > 1:
            np.testing.assert_allclose(const.end_test_risk, np.log(k), atol=1e-11, rtol=0)
        else:
            np.testing.assert_allclose(const.end_train_norm_mse, (B-1)/B, atol=1e-12, rtol=0)
        for r in range(REPS):
            a,b,te = indices(j,r,len(y))
            for side,tr in enumerate([a,b]):
                block = sub[(sub.repeat==r) & (sub.side==side)].set_index("method")
                if k > 1:
                    p = (np.bincount(y[tr], minlength=k)+.5)/(B+.5*k)
                    loss = -np.log(p[y[te]]).mean()
                else:
                    loss = np.mean((y[te]-y[tr].mean())**2)
                    np.testing.assert_allclose(block.variance, np.var(y[tr],ddof=1))
                np.testing.assert_allclose(block.loc["frequency","end_test_risk"], loss, atol=1e-9, rtol=0)
        if replay:
            for records, saved, index in zip(trial((j,0)), [runs,pairs], [keys+["side"],keys]):
                expected = saved[(saved.task==task) & (saved.repeat==0)].set_index(index).sort_index()
                actual = pd.DataFrame(records).set_index(index).sort_index().reindex(columns=expected.columns)
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1.e-9, rtol=1.e-10)
            print("Refit parity for pair 0:", task, flush=True)


def tables(runs,pairs):
    keys = ["task","repeat","method"]
    per_pair = runs.drop(columns=["side","seed","cat_check"]).groupby(keys).mean()
    per_pair = per_pair.join(pairs.set_index(keys), how="left", validate="1:1")
    # Additional harmonization only. Keep d as defined in observed-addendum.md.
    for j, task in enumerate(DATA):
        x,y,k = load(j)
        for r in range(REPS):
            a,b,_ = indices(j,r,len(y))
            scale = np.sqrt(2/(k-1)) if k > 1 else 1/np.std(y[np.r_[a,b]],ddof=1)
            ix = (task, r, slice(None))
            for dest, source in [("d_engine","raw_bend"), ("final_engine","raw_final")]:
                per_pair.loc[ix,dest] = scale*per_pair.loc[ix,source].values
    for suffix in ["risk","norm_mse"]:
        for split in ["test","train"]:
            for lo,hi,phase in [("one","mid","early"),("mid","end","late")]:
                per_pair[f"{phase}_change_{split}_{suffix}"] = (
                    per_pair[f"{hi}_{split}_{suffix}"]-per_pair[f"{lo}_{split}_{suffix}"])
    per_pair.loc[per_pair.index.get_level_values("method").isin(STOP),
                 [k for k in per_pair if k.startswith("late_change_")]] = np.nan
    means = per_pair.groupby(["task","method"]).mean().reset_index()
    comparisons = [("late",m) for m in METHODS if m != "late"]
    comparisons += [("push","fast"), ("fast","late"), ("cat750","cat1000"), ("shrink","plain")]
    requested = [
        "end_test_risk","end_train_risk","end_test_norm_mse","end_train_norm_mse",
        "end_test_acc","end_test_auc","mid_test_risk","early_train_h","early_test_h",
        "late_train_h","late_test_h","late_w1_h","late_train_inner","late_train_coarse",
        "late_train_grid","late_train_q","late_train_amp","late_w1_inner","late_w1_grid",
        "late_w1_coarse","d","final_scaled","raw_bend","raw_final","prob_bend","prob_final",
        "d_engine","final_engine",
    ]
    idx = np.random.default_rng(593042).integers(0, REPS, size=(20_000, REPS))
    results = []
    for task in DATA:
        panel = per_pair.loc[task]
        for left,right in comparisons:
            a,b = [panel.xs(m,level="method").sort_index() for m in (left,right)]
            contrasts = {name:(a[name]-b[name]) for name in requested}
            for field in ["late_train_h","late_w1_h"]:
                contrasts[field+"_goal"] = a[field]-.9*b[field]
            for name, vec in contrasts.items():
                if vec.isna().all():
                    continue
                assert len(vec) == REPS and vec.notna().all()
                sample = vec.to_numpy()[idx].mean(axis=1)
                lo,hi = np.quantile(sample, [.025,.975])
                results.append(dict(task=task, left=left, right=right, metric=name,
                                    mean=vec.mean(), low=lo, high=hi,
                                    lower_count=int((vec < 0.).sum()), n=len(vec)))
    return means, pd.DataFrame(results)


def report(replay,export):
    runs,pairs = [pd.read_csv(HERE / f"observed_{name}.csv") for name in ("runs","pairs")]
    verify(runs,pairs,replay)
    means, effects = tables(runs,pairs)
    for name, frame in [("means",means),("contrasts",effects)]:
        path = HERE / f"observed_{name}.csv"
        if export:
            frame.to_csv(path, index=False, lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), check_dtype=False, atol=1e-10, rtol=0)
    print("Validated",len(runs),"runs and",len(pairs),"paired observations. Maximum CatBoost prefix error",
          runs.cat_check.max())
    print(means[["task","method","end_train_risk","end_test_risk","end_test_norm_mse",
                 "late_train_h","late_test_h","late_w1_h","late_train_grid","d","final_scaled"]]
          .to_string(index=False,float_format="%.6f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Refit both sides of pair 0 on each task")
    parser.add_argument("--export", action="store_true", help="Recompute means and paired contrasts")
    parser.add_argument("--jobs", type=int, default=3, choices=[1,2,3,4])
    args = parser.parse_args()
    if args.refit:
        refit(args.jobs)
    report(args.replay, args.refit or args.export)
