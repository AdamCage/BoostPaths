"""Binary CPU boosters for cross-engine comparisons, with zero initial margin."""

import json

from catboost import CatBoostClassifier, Pool
import numpy as np

from .features import _bag, _distance, _leaves, _ordered, _ratio, _score
from .paths import PredictionPath, extract_path


ALGORITHMS = ("catboost", "xgboost", "lightgbm")


def fit(algorithm: str, X, y, seed: int, *, iterations: int = 100):
    """Fit one binary log-loss model, sampling 80% of rows per boosting round."""
    seed = int(seed) % (2**31)
    if iterations < 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected positive iterations and training labels 0 and 1")
    if algorithm == "catboost":
        return CatBoostClassifier(
            iterations=iterations, learning_rate=.07, depth=4, border_count=64,
            loss_function="Logloss", boost_from_average=False, l2_leaf_reg=3,
            bootstrap_type="Bernoulli", subsample=.8, sampling_frequency="PerTree",
            random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False,
        ).fit(X, y)
    if algorithm == "xgboost":
        import xgboost as xgb

        params = dict(
            objective="binary:logistic", base_score=.5, eta=.07, max_depth=4,
            tree_method="hist", max_bin=64, reg_lambda=3, min_child_weight=1,
            subsample=.8, sampling_method="uniform", seed=seed, nthread=1,
        )
        return xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), num_boost_round=iterations)
    if algorithm == "lightgbm":
        import lightgbm as lgb

        params = dict(
            objective="binary", boost_from_average=False, learning_rate=.07,
            max_depth=4, num_leaves=16, max_bin=64, lambda_l2=3,
            min_data_in_leaf=5, min_sum_hessian_in_leaf=1,
            bagging_fraction=.8, bagging_freq=1, bagging_seed=seed, seed=seed,
            force_col_wise=True, num_threads=1, verbosity=-1,
        )
        return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=iterations,
                         keep_training_booster=True).free_dataset()
    raise ValueError(f"Unknown algorithm: {algorithm}")


def margin(algorithm: str, model, X) -> np.ndarray:
    """Native raw predictions. Keep float64 for dispersion across fits."""
    if algorithm == "catboost":
        raw = model.predict(X, prediction_type="RawFormulaVal", thread_count=1)
    elif algorithm == "xgboost":
        raw = model.inplace_predict(X, predict_type="margin")
    elif algorithm == "lightgbm":
        raw = model.predict(X, raw_score=True, num_threads=1)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return np.asarray(raw, dtype=float).reshape(len(X))


def _leaf(algorithm, model, X):
    if algorithm == "catboost":
        return model.calc_leaf_indexes(X, thread_count=1)
    if algorithm == "xgboost":
        import xgboost as xgb

        ids = model.predict(xgb.DMatrix(X, nthread=1), pred_leaf=True)
    elif algorithm == "lightgbm":
        ids = model.predict(X, pred_leaf=True, num_threads=1)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return np.asarray(ids, dtype=np.int64).reshape(len(X), -1)


def _lgb_values(tree):
    """LightGBM numbers leaves separately from internal nodes, not by DFS order."""
    values = np.empty(tree["num_leaves"])
    stack = [tree["tree_structure"]]
    while stack:
        node = stack.pop()
        if "leaf_value" in node:
            values[node.get("leaf_index", 0)] = node["leaf_value"]
        else:
            stack.extend([node["left_child"], node["right_child"]])
    return values


def prediction_path(algorithm: str, model, X) -> PredictionPath:
    """Recover tree contributions for models produced by fit, in fit order."""
    if algorithm == "catboost":
        return extract_path(model, X)
    ids = _leaf(algorithm, model, X)
    if algorithm == "xgboost":
        # A leaf ID is the original node number. For a terminal node the
        # split_conditions entry is the learning-rate-adjusted leaf output.
        forest = json.loads(model.save_raw(raw_format="json"))["learner"]["gradient_booster"]
        values = (np.asarray(tree["split_conditions"], dtype=np.float32)
                  for tree in forest["model"]["trees"])
    else:
        values = (_lgb_values(tree) for tree in model.dump_model()["tree_info"])
    increments = np.column_stack([v[i] for v, i in zip(values, ids.T, strict=True)])
    # XGBoost accumulates margins in float32. Preserve that rounding before
    # promotion, while retaining individual tree values for feature summaries.
    raw = increments.cumsum(axis=1).astype(float, copy=False)
    return PredictionPath(ids, increments.astype(float, copy=False), raw, 0.)


def _shap(algorithm, model, X):
    """Native TreeSHAP in logit space, including the last-column baseline."""
    if algorithm == "catboost":
        result = model.get_feature_importance(
            Pool(X, thread_count=1), type="ShapValues", thread_count=1
        )
    elif algorithm == "xgboost":
        import xgboost as xgb

        result = model.predict(xgb.DMatrix(X, nthread=1), pred_contribs=True)
    elif algorithm == "lightgbm":
        result = model.predict(X, pred_contrib=True, num_threads=1)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return np.asarray(result, dtype=float)


def blocks(algorithm: str, model, X_train, X, seed: int) -> dict[str, np.ndarray]:
    """Fixed-width features for numeric matrices, without any query labels."""
    train, query = np.asarray(X_train, dtype=float), np.asarray(X, dtype=float)
    if (train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]
            or not train.size or not query.size or not np.isfinite(train).all()
            or not np.isfinite(query).all()):
        raise ValueError("Expected finite non-empty numeric train and query matrices")
    path = prediction_path(algorithm, model, query)
    final = margin(algorithm, model, query)
    contributions = _shap(algorithm, model, query)
    tol = 2e-5 if algorithm == "xgboost" else 1e-10
    np.testing.assert_allclose(path.raw[:, -1], final, atol=tol, rtol=0, equal_nan=False)
    np.testing.assert_allclose(contributions.sum(axis=1), final, atol=tol, rtol=0, equal_nan=False)

    abs_shap = np.abs(contributions[:, :-1])
    total = abs_shap.sum(axis=1)
    shap = np.column_stack((
        total, abs_shap.max(axis=1), abs_shap.mean(axis=1), abs_shap.std(axis=1),
        _ratio((abs_shap ** 2).sum(axis=1), total ** 2),
    ))
    train_leaf = _leaf(algorithm, model, train)
    # Offset each tree by its ID span, accounting for skipped XGBoost node IDs.
    sizes = 1 + np.maximum(train_leaf.max(axis=0), path.leaf.max(axis=0))
    perm = np.random.default_rng(seed).permutation(path.increments.shape[1])
    tail, order = _ordered(path.increments, path.bias, final)
    _, shuffle = _ordered(path.increments[:, perm], path.bias, final)
    return {
        "score": _score(final),
        "tail": tail,
        "bag": _bag(path.increments),
        "order": order,
        "shuffle": shuffle,
        "leaves": _leaves(train_leaf, path.leaf, sizes),
        "distance": _distance(train, query),
        "shap": shap,
    }
