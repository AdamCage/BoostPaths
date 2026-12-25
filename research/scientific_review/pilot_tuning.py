"""Post hoc tuning sensitivity. Same panels and splits as pilot.py."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from pilot import ROOT, BOOST, all_jobs, loss
from boostpaths.penalty_engines import HISTORY

# Depth, learning rate, L2, minimum rows for LightGBM, minimum Hessian sum (LGB, XGB).
PROFILES = [(4,.07,3.,10,1.), (2,.10,1.,5,.5), (4,.12,1.,5,.5), (5,.05,8.,15,2.)]
STEPS = [5, 10, 20, 40, 80, 160]
METHODS = ("lgb", "path", "zero", "shuffle", "cat", "xgb")
LGB_SENSITIVITY = {
    "feature": dict(feature_fraction_bynode=.65),
    "bag": dict(bagging_fraction=.75, bagging_freq=1),
    "extra": dict(extra_trees=True),
    "smooth": dict(path_smooth=10.),
}
SENSITIVITY = ("shuffle2", *LGB_SENSITIVITY, "cat_random")


def predict(method, profile, x, y, tr, query, seed, steps):
    if method == "shuffle2":
        method, seed = "shuffle", seed+5000000
    depth, eta, reg, min_rows, min_h = PROFILES[profile]
    a, b, q = x[tr], y[tr], x[query]
    if method in ("cat","cat_random"):
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            loss_function="Logloss", boost_from_average=True, learning_rate=eta,
            iterations=max(steps), grow_policy="SymmetricTree", depth=depth, border_count=64,
            boosting_type="Plain", bootstrap_type="No", random_strength=float(method=="cat_random"),
            l2_leaf_reg=reg, leaf_estimation_method="Newton", leaf_estimation_iterations=1,
            random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False,
        ).fit(a, b)
        raw = [model.predict(q, ntree_end=t, prediction_type="RawFormulaVal", thread_count=1)
               for t in steps]
    elif method == "xgb":
        import xgboost as xgb
        params = dict(objective="binary:logistic", base_score=float(b.mean()), eta=eta,
                      max_depth=depth, tree_method="hist", max_bin=64, min_child_weight=min_h,
                      reg_lambda=reg, seed=seed, nthread=1)
        model = xgb.train(params, xgb.DMatrix(a, label=b, nthread=1), num_boost_round=max(steps))
        dm = xgb.DMatrix(q, nthread=1)
        raw = [model.predict(dm, iteration_range=(0, t), output_margin=True) for t in steps]
    else:
        import lightgbm as lgb
        params = dict(objective="binary", boost_from_average=True, learning_rate=eta,
                      max_depth=depth, num_leaves=2**depth, max_bin=64, min_data_in_leaf=min_rows,
                      min_sum_hessian_in_leaf=min_h, lambda_l2=reg, seed=seed, num_threads=1,
                      force_col_wise=True, deterministic=True, verbosity=-1,
                      use_missing=False, zero_as_missing=False, is_enable_sparse=False,
                      enable_bundle=False)
        if method in LGB_SENSITIVITY:
            params.update(LGB_SENSITIVITY[method])
        elif method != "lgb":
            if lgb.basic._LIB.LGBM_BoostPathsABI() != 1:
                raise RuntimeError("ABI mismatch")
            params.update(trajectory_penalty=.5,
                          trajectory_history=HISTORY[BOOST[method][1].get("history","previous")])
        model = lgb.train(params, lgb.Dataset(a, label=b), num_boost_round=max(steps),
                          keep_training_booster=True)
        raw = [model.predict(q, raw_score=True, num_iteration=t, num_threads=1) for t in steps]
    z = np.column_stack(raw).astype(float)
    assert z.shape == (len(q), len(steps)) and np.isfinite(z).all()
    return z


def task(job, methods=METHODS):
    panel, i, name, x, y = job
    rows = []
    b = 512 if len(y) >= 640 else 128
    for repeat in range(6):
        seed = 8540000 + 100000 * panel + 100 * i + 10 * repeat
        train, test = next(StratifiedShuffleSplit(1, train_size=b, random_state=seed).split(x, y))
        budgets = [train]
        if b == 512:
            sub, _ = next(StratifiedShuffleSplit(1, train_size=128, random_state=seed+1)
                          .split(x[train], y[train]))
            budgets.insert(0, train[sub])
        for tr in budgets:
            assert not np.intersect1d(tr, test).size
            folds = list(StratifiedKFold(3, shuffle=True, random_state=seed+2).split(x[tr], y[tr]))
            for m in methods:
                cv = np.zeros((len(PROFILES), len(STEPS)))
                for p in range(len(PROFILES)):
                    for k, (a, v) in enumerate(folds):
                        raw = predict(m, p, x, y, tr[a], tr[v], seed+3+k, STEPS)
                        cv[p] += loss(y[tr[v]], raw).sum(axis=0) / len(tr)
                p, j = np.unravel_index(cv.argmin(), cv.shape)
                z = predict(m, p, x, y, tr, test, seed+6, [STEPS[j]])[:,0]
                rows.append(dict(panel=(28,33)[panel], task=name, repeat=repeat, split_seed=seed,
                                 budget=len(tr), n_test=len(test), positives=int(y[tr].sum()),
                                 method=m, profile=p, trees=STEPS[j], cv_loss=cv.min(),
                                 logloss=loss(y[test],z[:,None]).mean(),
                                 brier=np.mean((expit(z)-y[test])**2),
                                 auc=roc_auc_score(y[test],z), constant=int(np.ptp(z)==0),
                                 cv_grid=" ".join(map(str, cv.ravel()))))
    return rows


if __name__ == "__main__":
    from functools import partial
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    methods = SENSITIVITY if args.sensitivity else METHODS
    if args.out is None:
        args.out = ROOT / ("random_runs.csv" if args.sensitivity else "tuning_runs.csv")
    jobs = all_jobs()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, batch in enumerate(pool.map(partial(task, methods=methods), jobs), 1):
            rows.extend(batch)
            print(i, batch[0]["task"], len(batch), flush=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
