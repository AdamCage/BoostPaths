"""056. Fixed profiles for stock boosters and two Train-only logistic controls."""
from numbers import Integral

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits


METHODS = ("lgb", "lgb_extra", "cat_random", "xgb", "logit", "spline")


def _trees(method, x, y, query, seed, steps):
    rounds = max(steps)
    if method in ("lgb", "lgb_extra"):
        import lightgbm as lgb

        if hasattr(lgb.basic._LIB, "LGBM_BoostPathsABI"):
            raise RuntimeError("056 requires stock LightGBM. Remove the patched build from PYTHONPATH")
        params = dict(
            objective="binary", boost_from_average=True, learning_rate=.07, max_depth=3,
            num_leaves=6, max_bin=16, min_data_in_leaf=10, min_sum_hessian_in_leaf=1.,
            lambda_l2=3., seed=seed, num_threads=1, force_col_wise=True, deterministic=True,
            verbosity=-1, use_missing=False, zero_as_missing=False, is_enable_sparse=False,
            enable_bundle=False, extra_trees=(method == "lgb_extra"),
        )
        model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=rounds,
                          keep_training_booster=True)
        # A request beyond the last admissible tree returns the final margin.
        predict = lambda t: model.predict(query, num_iteration=t, raw_score=True, num_threads=1)
    elif method == "cat_random":
        from catboost import CatBoostClassifier, Pool

        model = CatBoostClassifier(
            loss_function="Logloss", boost_from_average=True, learning_rate=.07,
            iterations=rounds, grow_policy="SymmetricTree", depth=3, border_count=15,
            boosting_type="Plain", bootstrap_type="No", random_strength=1., l2_leaf_reg=3.,
            leaf_estimation_method="Newton", leaf_estimation_iterations=1, random_seed=seed,
            thread_count=1, verbose=False, allow_writing_files=False,
        ).fit(x, y)
        pool = Pool(np.asarray(query, dtype=np.float32), thread_count=1)
        predict = lambda t: model.predict(pool, ntree_end=min(t, model.tree_count_),
                                          prediction_type="RawFormulaVal", thread_count=1)
    else:
        import xgboost as xgb

        params = dict(objective="binary:logistic", base_score=float(y.mean()), eta=.07,
                      max_depth=3, tree_method="hist", max_bin=16, min_child_weight=1.,
                      reg_lambda=3., seed=seed, nthread=1)
        model = xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=rounds)
        dm = xgb.DMatrix(query, nthread=1)
        predict = lambda t: model.predict(dm, iteration_range=(0, t), output_margin=True)
    out = np.empty((len(query), len(steps)))
    for j, t in enumerate(steps):
        out[:, j] = predict(t)
    return out


def _logistic(method, x, y, query):
    from scipy.interpolate import BSpline
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    spline = method == "spline"
    transform = (SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)
                 if spline else StandardScaler())
    with threadpool_limits(limits=1):
        model = LogisticRegression(C=1. if spline else .1, max_iter=5000, tol=1e-9)
        model.fit(transform.fit_transform(x), y)
        if not spline:
            out = np.empty(len(query))
            for start in range(0, len(out), 2048):
                block = slice(start, start + 2048)
                out[block] = model.decision_function(transform.transform(query[block]))
            return out

        # Linear combination of the fitted cubic basis, one column at a time.
        # include_bias=False drops the last basis in each group. Its weight is
        # zero. Clip to the training domain for sklearn's constant extrapolation.
        out = np.full(len(query), model.intercept_[0])
        weights = model.coef_[0].reshape(x.shape[1], -1)
        for values, basis, coef in zip(query.T, transform.bsplines_, weights, strict=True):
            knots, degree = basis.t, basis.k
            lower, upper = knots[degree], knots[-degree - 1]
            coef = np.append(coef, 0.)
            curve = BSpline.construct_fast(knots, coef, degree, extrapolate=False)
            contribution = curve(np.clip(values, lower, upper))
            # With coincident boundary knots sklearn copies only the outer
            # degree basis values beyond the training range.
            if knots[degree + 1] == lower:
                contribution[values < lower] = basis(lower)[:degree] @ coef[:degree]
            if knots[-degree - 2] == upper:
                contribution[values > upper] = basis(upper)[-degree:] @ coef[-degree:]
            out += contribution
        return out


def controls(x, y, query, seed, steps):
    """Yield (method, raw logits) in METHODS order, one column per requested step."""
    x, query = (np.asarray(a, dtype=np.float64) for a in (x, query))
    y = np.asarray(y)
    steps = tuple(steps)
    if (x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1]
            or not x.size or not query.size or not np.isfinite(x).all() or not np.isfinite(query).all()):
        raise ValueError("Expected finite nonempty matrices with equal column counts")
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary label per training row")
    if not steps or not all(isinstance(t, Integral) and t > 0 for t in steps):
        raise ValueError("Expected positive integer prefixes")
    seed, steps = int(seed), tuple(map(int, steps))
    y = np.ascontiguousarray(y, dtype=np.int32)
    shape = (len(query), len(steps))
    if y.min() == y.max():
        margin = logit((float(y.sum()) + .5) / (len(y) + 1))
        for name in METHODS:
            yield name, np.full(shape, margin)
        return
    for name in METHODS:
        if name in ("logit", "spline"):
            z = _logistic(name, x, y, query)
            out = np.repeat(z[:, None], len(steps), axis=1)
        else:
            out = _trees(name, x, y, query, seed, steps)
        if out.shape != shape or not np.isfinite(out).all():
            raise RuntimeError(f"Invalid control logits for {name}")
        yield name, out
