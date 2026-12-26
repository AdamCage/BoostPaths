"""Exploratory train/test trajectory diagnostics on existing 054 splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score

from boostpaths import label_budget as b
from boostpaths.engines import _lgb_values

DIR = Path(__file__).parent
OLD = Path("results/054")
METHODS = ["lgb", "path", "zero", "extra", "cat_random", "xgb", "cat_default"]


def recover(x, y, both, seed, kind, t):
    base = float(logit(y.mean()))
    if kind.startswith("cat"):
        from catboost import CatBoostClassifier
        params = {}
        if kind == "cat_random":
            params = dict(loss_function="Logloss", boost_from_average=True, learning_rate=.07,
                          iterations=1280, grow_policy="SymmetricTree", depth=4, border_count=64,
                          boosting_type="Plain", bootstrap_type="No", random_strength=1.,
                          l2_leaf_reg=3., leaf_estimation_method="Newton", leaf_estimation_iterations=1)
        if kind == "cat_auto250":
            params = dict(iterations=250)
        m = CatBoostClassifier(random_seed=seed, thread_count=1, verbose=False,
                               allow_writing_files=False, **params).fit(x, y)
        counts = m.get_tree_leaf_counts().astype(int)[:t]
        scale, base = m.get_scale_and_bias()
        ids = m.calc_leaf_indexes(both, ntree_end=t, thread_count=1)
        v = m.get_leaf_values()[ids + (counts.cumsum()-counts)] * scale
        z = m.predict(both, prediction_type="RawFormulaVal", ntree_end=t, thread_count=1)
        check = m.predict(both, prediction_type="RawFormulaVal", ntree_end=t//2, thread_count=1)
    elif kind == "xgb":
        import xgboost as xgb
        params = dict(objective="binary:logistic", base_score=float(y.mean()), eta=.07, max_depth=4,
                      tree_method="hist", max_bin=64, min_child_weight=1., reg_lambda=3., seed=seed, nthread=1)
        m = xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=t)
        dm = xgb.DMatrix(both, nthread=1)
        ids = m.predict(dm, pred_leaf=True).astype(int).reshape(len(both), t)
        trees = json.loads(m.save_raw(raw_format="json"))["learner"]["gradient_booster"]["model"]["trees"]
        lut = np.zeros((t, 31), np.float32)
        for j, tree in enumerate(trees):
            arr = tree["split_conditions"]
            lut[j, :len(arr)] = arr
        v = lut[np.arange(t), ids].astype(float)
        z = m.predict(dm, output_margin=True).astype(float)
        check = m.predict(dm, iteration_range=(0, t//2), output_margin=True).astype(float)
    else:
        import lightgbm as lgb
        params = dict(objective="binary", boost_from_average=True, learning_rate=.07, max_depth=4,
                      num_leaves=16, max_bin=64, min_data_in_leaf=10, min_sum_hessian_in_leaf=1.,
                      lambda_l2=3., seed=seed, num_threads=1, force_col_wise=True, deterministic=True,
                      verbosity=-1, use_missing=False, zero_as_missing=False, is_enable_sparse=False,
                      enable_bundle=False)
        if kind in ["path", "zero"]:
            params.update(trajectory_penalty=.5, trajectory_history=int(kind == "zero"))
        if kind == "extra":
            params["extra_trees"] = True
        m = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=1280, keep_training_booster=True)
        t = min(m.current_iteration(), t)
        ids = m.predict(both, pred_leaf=True, num_iteration=t, num_threads=1).reshape(len(both), t)
        trees = m.dump_model(num_iteration=t)["tree_info"]
        v = np.column_stack([_lgb_values(tree)[ids[:, j]] for j, tree in enumerate(trees)])
        v[:, 0] -= base
        z = m.predict(both, raw_score=True, num_iteration=t, num_threads=1)
        check = m.predict(both, raw_score=True, num_iteration=t//2, num_threads=1)
    assert t >= 2 and v.shape == (len(both), t)
    error = max(abs(v.sum(axis=1)+base-z).max(), abs(v[:, :t//2].sum(axis=1)+base-check).max())
    return v, float(base), z, error


def ratio(a, b):
    return np.divide(a, b, where=b > 1e-14, out=np.zeros_like(a, dtype=float))


def features(v):
    t = v.shape[1]
    tv = np.abs(v).sum(axis=1)
    net = np.abs(v.sum(axis=1))
    excess = np.maximum(0., tv-net)
    flips = ((v[:, :-1]*v[:, 1:]) < 0).sum(axis=1)
    dv = np.diff(v, axis=1)
    curv = np.einsum("ij,ij->i", dv, dv)
    values = dict(tv=tv, tv_step=tv/t, net=net, excess=excess, cancel=ratio(excess, tv),
                  flips=flips, flip_rate=flips/(t-1), curv=curv, rough=ratio(abs(dv).sum(axis=1), tv),
                  energy=ratio(curv, np.einsum("ij,ij->i", v, v)), curv_tv2=ratio(curv, tv**2))
    # Sum consecutive full updates at floor(k*T/16). Empty bins are zero.
    edges = np.arange(17)*t//16
    coarse = np.column_stack([v[:, a:b_].sum(axis=1) for a,b_ in zip(edges, edges[1:])])
    length = abs(coarse).sum(axis=1)
    values.update(tv16=length, cancel16=ratio(np.maximum(length-net, 0), length),
                  rough16=ratio(abs(np.diff(coarse, axis=1)).sum(axis=1), length))
    return values


def summarize(task, r, name, y, v, base, z, error):
    out = dict(task=task, repeat=r, method=name, trees=v.shape[1], base=base,
               prefix_error=error, n_test=len(y)-128)
    loss = np.logaddexp(0., z) - y*z
    out.update(train_ll=loss[:128].mean(), test_ll=loss[128:].mean(),
               test_auc=roc_auc_score(y[128:], z[128:]))
    for k,a in features(v).items():
        train, test = a[:128], a[128:]
        out["train_"+k], out["test_"+k] = train.mean(), test.mean()
        out["gap_"+k] = abs(train.mean()-test.mean())
        out["w1_"+k] = wasserstein_distance(train, test)
    return out


def fit(job):
    task, x, y, r, lengths = job
    i = b.NAMES.index(task)
    tr, te, _ = b.partition(i, r, y)
    order = np.r_[tr, te]
    args = x[tr], y[tr], x[order], b.model_seed(i, r, 0, 3)
    rows = []
    for kind in METHODS + ["cat_auto250"]:
        v, base, z, err = recover(*args, kind, lengths.get(kind, 250))
        rows.append(summarize(task, r, kind, y[order], v, base, z, err))
        if kind == "cat_default":
            rows.append(summarize(task, r, "cat_pre750", y[order], v[:, :750],
                                  base, base+v[:, :750].sum(axis=1), err))
    return rows


def refit(jobs):
    manifest = json.loads((OLD / "manifest.json").read_bytes())
    if b.environment() != manifest["environment"] or b.inputs() != manifest["inputs"]:
        raise ValueError("This numerical check requires the 054 environment")
    for m in b.MODULES.values():
        if not all((m._CACHE / f"{s.uci_id}.csv").is_file() for s in m._SOURCES.values()):
            raise FileNotFoundError("Prepare original offline data caches for 028/033 first")
    choices = pd.read_csv(OLD / "choices.csv")
    chosen = choices[(choices.draw == 0) & (choices.cap == 640) & choices.method.isin(METHODS)]
    lengths = chosen.pivot(index=["task", "repeat"], columns="method", values="param").astype(int)
    tasks = [(name, x, y, r, lengths.loc[name, r].to_dict())
             for _, name, x, y in b.panels() for r in range(8)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, result in enumerate(pool.map(fit, tasks), 1):
            rows.extend(result)
            if j % 48 == 0:
                print(j, "splits", flush=True)
    pd.DataFrame(rows).to_csv(DIR / "trajectory_real.csv", index=False, lineterminator="\n")


def report():
    d = pd.read_csv(DIR / "trajectory_real.csv")
    keys = ["task", "repeat", "method"]
    original = pd.read_csv(OLD / "choices.csv")
    orig = original[(original.draw == 0) & (original.cap == 640) & original.method.isin(METHODS)]
    size = pd.read_csv(DIR / "size_runs.csv")
    new = size[size.method.isin(["cat_pre750", "cat_auto250"])].rename(columns={"trees":"actual"})
    ref = pd.concat([v[keys + ["logloss", "auc", "actual"]] for v in [orig, new]]).set_index(keys)
    restored = d.set_index(keys)
    assert len(d) == 42 * 8 * 9 and restored.index.is_unique and np.isfinite(restored).values.all()
    pd.testing.assert_index_equal(ref.index.sort_values(), restored.index.sort_values())
    np.testing.assert_array_equal(restored.trees, ref.loc[restored.index, "actual"])
    print("Maximum errors against primary tables")
    for col, key in [("test_ll", "logloss"), ("test_auc", "auc")]:
        err = (restored[col]-ref[key]).abs()
        print(key, err.groupby(level="method").max())
        assert err.max() < 1e-10
    print("Errors at half and full prefix", d.groupby("method").prefix_error.max())
    assert (d.loc[d.method != "xgb", "prefix_error"] < 1e-10).all()
    assert (d.loc[d.method == "xgb", "prefix_error"] < 1e-4).all()
    for part in ["train_", "test_"]:
        assert (d[part+"cancel16"] <= d[part+"cancel"]+1e-12).all()
        assert (d[part+"rough"] <= 2+1e-12).all()
        assert (d[part+"energy"] <= 4+1e-12).all()
    for k in [x[4:] for x in d if x.startswith("gap_")]:
        assert (d["w1_"+k] >= d["gap_"+k]-1e-10).all()
    print(d.groupby("method").mean(numeric_only=True).T.to_string(float_format="%.8f"))
    print("T < 16", d[d.trees < 16].groupby("method").size())
    for control in ["lgb", "zero"]:
        features = ["train_rough","w1_rough","train_cancel","w1_cancel","train_rough16",
                    "w1_rough16","train_cancel16","w1_cancel16","test_ll"]
        a = restored.xs("path", level="method")
        z = restored.xs(control, level="method")
        for mode, keep in [("both >=16", (a.trees >= 16) & (z.trees >= 16)),
                           ("equal >=16", (a.trees == z.trees) & (a.trees >= 16))]:
            delta = (a[features]-z[features])[keep].groupby("task").mean()
            print("path minus", control, mode, keep.sum(), len(delta), delta.mean().round(7))
    rng = np.random.default_rng(541954)
    idx = np.hstack([
        rng.choice([b.NAMES.index(n) for n in src.TASKS], (20_000, len(src.TASKS)))
        for src in b.MODULES.values()
    ])
    cells = d.groupby(["method","task"]).mean(numeric_only=True)
    contrast = []
    for left, right in [
            ("path","lgb"), ("path","zero"), ("zero","lgb"),
            ("cat_auto250","cat_default"), ("cat_pre750","cat_default"),
            ("path","cat_default"), ("extra","cat_default"), ("cat_random","cat_default"),
            ("xgb","cat_default"), ("lgb","cat_default"), ("zero","cat_default"),
            ("path","extra"), ("path","cat_random")]:
        diff = (cells.loc[left]-cells.loc[right]).loc[list(b.NAMES)]
        for k in ["test_ll", "test_auc", "train_ll", "train_cancel", "test_cancel", "w1_cancel",
                  "gap_cancel", "train_rough", "w1_rough", "train_curv", "train_cancel16",
                  "w1_cancel16", "gap_cancel16", "train_rough16", "w1_rough16"]:
            x = diff[k].values
            lo,hi = np.quantile(x[idx].mean(axis=1), [.025, .975])
            contrast.append(dict(left=left, right=right, metric=k, mean=x.mean(), low=lo, high=hi,
                                 lower_count=int((x < 0).sum())))
    tab = pd.DataFrame(contrast)
    print(tab.pivot(index=["left","right"], columns="metric", values="mean").to_string())
    return tab


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.refit:
        refit(args.jobs)
    pairs = report()
    path = DIR / "trajectory_pairs.csv"
    if args.refit or not path.exists():
        pairs.to_csv(path, index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(path), pairs, atol=1e-10, rtol=0)
