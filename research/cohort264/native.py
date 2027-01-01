"""Rebuild both 263 library ensembles with equal total weight per natural unit."""
from time import process_time_ns

import numpy as np

from research.capped246 import libraries
from research.capped246.data import digest
from research.capped246.ledger import CAP, LIBS, path_hash, require
from research.carte258.run import Schema
from research.crest260.native import halves
from research.external263 import data


def _train(m, params, train, valid, cats, cap):
    """Supply the training weights and independently normalized stopping weights."""
    x, y, w = train
    v, z, s = valid
    history = {}
    if m == "catboost":
        from catboost import CatBoostClassifier, Pool
        base = Pool(x, y, cat_features=cats, weight=w, thread_count=1)
        stop = Pool(v, z, cat_features=cats, weight=s, thread_count=1)
        model = CatBoostClassifier(**params, iterations=cap)
        model.fit(base, eval_set=stop, early_stopping_rounds=50)
        actual = model.get_all_params()
        require(actual["leaf_estimation_iterations"] == 10 and actual["leaf_estimation_method"] == "Newton",
                "Unexpected leaf configuration")
        return model, model.get_evals_result()["validation"]["Logloss"]
    if m == "lightgbm":
        import lightgbm as lgb
        base = lgb.Dataset(x, label=y, weight=w)
        stop = lgb.Dataset(v, label=z, weight=s, reference=base)
        model = lgb.train(params, base, num_boost_round=cap, valid_sets=[stop], valid_names=["val"],
                          keep_training_booster=True, callbacks=[
                              lgb.record_evaluation(history), lgb.early_stopping(50, verbose=False)])
        return model, history["val"]["binary_logloss"]
    require(m == "xgboost", "Unknown library")
    import xgboost as xgb
    base = xgb.DMatrix(x, label=y, weight=w, nthread=1, enable_categorical=bool(cats))
    stop = xgb.DMatrix(v, label=z, weight=s, nthread=1, enable_categorical=bool(cats))
    model = xgb.train(params, base, num_boost_round=cap, evals=[(stop, "val")],
                      early_stopping_rounds=50, evals_result=history, verbose_eval=False)
    return model, history["val"]["logloss"]


def _path(m, params, train, valid, cats, cap):
    model, trace = _train(m, params, train, valid, cats, cap)
    curve = [float(v) for v in trace]
    require(0 < len(curve) <= cap and np.isfinite(curve).all(), "Invalid weighted loss curve")
    keep = int(np.argmin(curve)) + 1
    if m == "lightgbm":
        # Remove the patience tail in memory. A round may add no physical tree.
        for _ in range(model.num_trees() - keep):
            model.rollback_one_iter()
        model.free_dataset()
        model.best_iteration = keep
    elif libraries.count(m, model) > keep:
        if m == "catboost":
            model.shrink(ntree_end=keep)
        else:
            model = model[:keep]
            model.set_param({"nthread": 1})
    kept = libraries.count(m, model)
    require(1 <= kept <= keep and (m == "lightgbm" or kept == keep), "Unexpected prefix")
    wrapped = libraries.wrap(m, model)
    v, z, s = valid
    raw = wrapped.decision_function(v)
    loss = float(np.average(np.logaddexp(0., (1. - 2.*z)*raw), weights=s))
    require(abs(loss - curve[keep-1]) < 2.e-5, "Weighted validation loss disagrees with prefix")
    path = dict(params=params, curve=curve, best=curve[keep-1], rounds=keep, kept=kept,
                hash=path_hash(curve), checked=loss, digest=digest(raw))
    return path, wrapped


def _mean(models, encoded):
    return np.mean([model.decision_function(encoded) for model in models], axis=0)


def fit(task, j, m, grid, info):
    """Fit 12 paths from scratch using only training and validation rows."""
    from boostpaths.cohort_paths.calibration import calibrate, unit_weights

    require(task in ("circor", "musk") and m in LIBS and len(grid) == 6, "Weighted library grid")
    x, y, _, u = data.part(task, j, 0, info)
    v, z, group, units = data.part(task, j, 1, info)
    g, assign = halves(v, group)
    require(not np.intersect1d(units[assign == 0], units[assign == 1]).size, "Split validation unit")
    schema = Schema(x, info)
    start = process_time_ns()
    train = (schema.convert(x, m), y, unit_weights(u))
    traces, parts = [], []
    for side in range(2):
        take = assign == side
        valid = (schema.convert(v[take], m), z[take], unit_weights(units[take]))
        paths, models = zip(*(_path(m, p, train, valid, schema.cats, CAP) for p in grid))
        mu = float(np.average(_mean(models, train[0]), weights=train[2]))
        raw = _mean(models, schema.convert(v[~take], m))
        weights = unit_weights(units[~take])
        b, w, alpha, stats = calibrate((raw-mu)[:, None], np.zeros((len(raw), 3)), z[~take],
                                       mu, g[~take], weights)
        require(not np.any(alpha), "Unexpected table coefficient in scale calibration")
        hashes = dict(train=digest(train[2]), stop=digest(valid[2]), calibrate=digest(weights))
        traces.append(dict(paths=list(paths), stop=int(take.sum()), calibrate=len(raw),
                           groups=len(np.unique(g[~take])), digest=digest(raw), weight_hashes=hashes,
                           mu=mu, b=b, w=float(w[0]), **stats))
        parts.append((models, mu+b-mu*w[0], w[0]))
    cpu = process_time_ns()-start

    def predictor(a):
        encoded = schema.convert(a, m)
        return np.mean([shift+scale*_mean(models, encoded) for models, shift, scale in parts], axis=0)

    return x, dict(fold=digest(g, assign), traces=traces), cpu, predictor
