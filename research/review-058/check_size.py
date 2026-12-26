"""Exploratory complexity check on 054. No extra tasks and no CV refits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from boostpaths import label_budget as b

HERE = Path(__file__).parent
OLD = Path("results/054")
POOL = ["extra", "cat_random", "xgb"]
CAT = ["cat_pre250", "cat_pre500", "cat_pre750", "cat_default", "cat_auto250"]
SIZE = ["trees", "leaves", "occupied", "split_rules", "path_tests"]


def occupied(indices):
    """Total distinct leaf indices reached by training rows, summed over trees."""
    return int(indices.shape[1] + np.count_nonzero(np.diff(np.sort(indices, axis=0), axis=0)))


def cat(x, y, query, seed, kind, limits):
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
    assert m.get_all_params()["grow_policy"] == "SymmetricTree"
    counts = m.get_tree_leaf_counts().astype(np.int64)
    train_leaves = m.calc_leaf_indexes(x, ntree_end=max(limits.values()), thread_count=1)
    out = {}
    for label, t in limits.items():
        assert t <= len(counts)
        depth = np.log2(counts[:t]).astype(int)
        np.testing.assert_array_equal(2**depth, counts[:t])
        z = m.predict(query, ntree_end=t, prediction_type="RawFormulaVal", thread_count=1)
        out[label] = (z, dict(trees=t, leaves=int(counts[:t].sum()),
                               occupied=occupied(train_leaves[:, :t]), split_rules=int(depth.sum()),
                               path_tests=float(depth.sum()), rate=m.learning_rate_))
    return out


def depths(node, typ, level=0):
    if typ == "extra":
        if "leaf_value" in node:
            return {node.get("leaf_index", 0): level}
        children = [node["left_child"], node["right_child"]]
    else:
        if "leaf" in node:
            return {node["nodeid"]: level}
        children = node["children"]
    assert len(children) == 2
    return {i: d for child in children for i, d in depths(child, typ, level+1).items()}


def asymmetric(x, y, query, seed, kind, t):
    both = np.vstack([x, query])
    if kind == "extra":
        import lightgbm as lgb
        params = dict(objective="binary", boost_from_average=True, learning_rate=.07, max_depth=4,
                      num_leaves=16, max_bin=64, min_data_in_leaf=10, min_sum_hessian_in_leaf=1.,
                      lambda_l2=3., seed=seed, num_threads=1, force_col_wise=True, deterministic=True,
                      verbosity=-1, use_missing=False, zero_as_missing=False, is_enable_sparse=False,
                      enable_bundle=False, extra_trees=True)
        m = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=1280, keep_training_booster=True)
        t = min(m.current_iteration(), t)
        z = m.predict(query, raw_score=True, num_iteration=t, num_threads=1)
        ids = m.predict(both, pred_leaf=True, num_iteration=t, num_threads=1)
        trees = [a["tree_structure"] for a in m.dump_model(num_iteration=t)["tree_info"]]
    else:
        import xgboost as xgb
        params = dict(objective="binary:logistic", base_score=float(y.mean()), eta=.07, max_depth=4,
                      tree_method="hist", max_bin=64, min_child_weight=1., reg_lambda=3., seed=seed, nthread=1)
        m = xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=t)
        dm = xgb.DMatrix(both, nthread=1)
        z = m.predict(dm, output_margin=True)[len(y):].astype(float)
        ids = m.predict(dm, pred_leaf=True).astype(int)
        trees = [json.loads(a) for a in m.get_dump(dump_format="json")]
    assert len(trees) == t
    ids = ids.reshape(len(both), t)
    lut = np.full((t, 31), -1, dtype=np.int8)
    for j, tree in enumerate(trees):
        for i, d in depths(tree, kind).items():
            lut[j, i] = d
    d = lut[np.arange(t), ids]
    assert d.min() >= 0 and d.max() <= 4
    leaves = int((lut >= 0).sum())
    return z, dict(trees=t, leaves=leaves, occupied=occupied(ids[:len(y)]),
                   split_rules=leaves-t, path_tests=float(d[len(y):].sum(axis=1).mean()), rate=.07)


def fit(job):
    task, x, y, r, lengths = job
    i = b.NAMES.index(task)
    train, test, _ = b.partition(i, r, y)
    args = x[train], y[train], x[test], b.model_seed(i, r, 0, 3)
    models = cat(*args, "cat_default", dict(zip(CAT[:4], [250, 500, 750, 1000])))
    models.update(cat(*args, "cat_auto250", {"cat_auto250": 250}))
    models.update(cat(*args, "cat_random", {"cat_random": lengths["cat_random"]}))
    for kind in ["extra", "xgb"]:
        models[kind] = asymmetric(*args, kind, lengths[kind])
    p = np.mean([expit(models[k][0]) for k in POOL], axis=0)
    comp = {c: sum(models[k][1][c] for k in POOL) for c in SIZE}
    models["blend3"] = (logit(p), dict(**comp, rate=None))
    scores = b.scores(y[test], np.column_stack([v[0] for v in models.values()]))
    return [dict(task=task, repeat=r, method=k, **values[1],
                 **{s: scores[s][j] for s in ["logloss", "auc", "brier"]})
            for j, (k, values) in enumerate(models.items())]


def refit(jobs):
    manifest = json.loads((OLD / "manifest.json").read_bytes())
    if b.environment() != manifest["environment"] or b.inputs() != manifest["inputs"]:
        raise ValueError("This numerical check requires the 054 environment")
    for m in b.MODULES.values():
        if not all((m._CACHE / f"{s.uci_id}.csv").is_file() for s in m._SOURCES.values()):
            raise FileNotFoundError("Prepare original offline data caches for 028/033 first")
    choices = pd.read_csv(OLD / "choices.csv")
    chosen = choices[(choices.draw == 0) & (choices.cap == 640) & choices.method.isin(POOL)]
    lengths = chosen.pivot(index=["task", "repeat"], columns="method", values="param").astype(int)
    tasks = [(name, x, y, r, lengths.loc[name, r].to_dict())
             for _, name, x, y in b.panels() for r in range(8)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, result in enumerate(pool.map(fit, tasks), 1):
            rows.extend(result)
            if j % 48 == 0:
                print(j, "splits", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "size_runs.csv", index=False, lineterminator="\n")


def report():
    keys = ["task", "repeat", "method"]
    runs = pd.read_csv(HERE / "size_runs.csv").set_index(keys).sort_index()
    ref = pd.read_csv(HERE / "real_runs.csv").query("design == 'strat'").set_index(keys)
    keep = ref.index.get_level_values("method").isin(POOL + ["cat_default", "blend3"])
    metrics = ["logloss", "auc", "brier"]
    expected = ref.loc[keep, metrics]
    delta = (runs.loc[expected.index, metrics] - expected).abs().max()
    print("Maximum errors against real_runs", delta)
    assert delta.max() < 1e-12
    assert len(runs) == 336 * 9 and runs.index.is_unique
    assert (runs.occupied <= runs.leaves).all() and (runs.occupied >= runs.trees).all()
    members = runs.loc[runs.index.get_level_values("method").isin(POOL), SIZE]
    np.testing.assert_allclose(members.groupby(["task", "repeat"]).sum(),
                               runs.xs("blend3", level="method")[SIZE], atol=1e-9, rtol=0)
    if (HERE / "compression.csv").exists():
        control = pd.read_csv(HERE / "compression.csv").set_index(["task", "repeat"]).sort_index()
        cat_default = runs.xs("cat_default", level="method")
        pd.testing.assert_index_equal(control.index, cat_default.index)
        np.testing.assert_allclose(control[["trees", "full", "checks", "logloss"]],
                                   cat_default[["trees", "leaves", "path_tests", "logloss"]],
                                   atol=1e-12, rtol=0)
        print("Matched CatBoost before compression on 336 splits")
    print(runs.groupby("method").mean().to_string(float_format="%.8f"))
    rng = np.random.default_rng(541954)
    idx = np.hstack([
        rng.choice([b.NAMES.index(n) for n in src.TASKS], (20_000, len(src.TASKS)))
        for src in b.MODULES.values()
    ])
    per_task = runs.groupby(["method", "task"]).mean()
    rows = []
    for right in ("cat_default", "blend3"):
        for left in [*CAT, "blend3", *POOL]:
            if left == right:
                continue
            a, z = [per_task.loc[k].loc[list(b.NAMES)] for k in (left, right)]
            ll, auc = [(a[c] - z[c]).values for c in ["logloss", "auc"]]
            row = dict(left=left, right=right, wins_ll=int((ll < 0).sum()),
                       wins_auc=int((auc > 0).sum()),
                       close_ll=int((ll < .0001 * z.logloss.values).sum()),
                       close_auc=int((auc > -.0001).sum()),
                       close_both=int(((ll < .0001 * z.logloss.values) & (auc > -.0001)).sum()))
            for name, value, sample in [
                ("ll", ll.mean(), ll[idx].mean(axis=1)),
                ("relative_pct", 100*ll.mean()/z.logloss.mean(),
                 100*ll[idx].mean(axis=1)/z.logloss.values[idx].mean(axis=1)),
                ("auc_pp", 100*auc.mean(), 100*auc[idx].mean(axis=1)),
            ]:
                row[name] = value
                row[name + "_low"], row[name + "_high"] = np.quantile(sample, [.025, .975])
            row.update({name + "_reduction_pct": 100*(1-a[name].mean()/z[name].mean())
                        for name in SIZE})
            rows.append(row)
    pairs = pd.DataFrame(rows)
    print(pairs.iloc[:, :16].to_string(index=False, float_format="%.7f"))
    a = per_task.loc["cat_pre750"].logloss
    z = per_task.loc["cat_default"].logloss
    omitted = 100*((a.sum()-a)/(z.sum()-z)-1)
    print("Relative log loss, 750 against 1000, dropping one task at a time",
          omitted.min(), omitted.max(), "passing:", (omitted < .01).sum())
    for panel, source in b.MODULES.items():
        names = list(source.TASKS)
        print("Relative log loss, 750 against 1000 on", panel,
              100*(a.loc[names].mean()/z.loc[names].mean()-1))
    print("Learning-rate range", runs.groupby("method").rate.agg(["min", "max"]))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.refit:
        refit(args.jobs)
    result = report()
    path = HERE / "size_pairs.csv"
    if args.refit or not path.exists():
        result.to_csv(path, index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(path), result, atol=1e-10, rtol=0)
