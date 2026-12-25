"""Single-threaded binary tree ensembles with a common prefix margin API."""

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits


ENGINES = ("lightgbm", "catboost", "xgboost", "sklearn")
HISTORY = {"previous": 0, "zero": 1, "shuffle": 2}


def _fit(engine, x, y, *, rounds, seed, penalty, l2, history):
    if engine == "lightgbm":
        import lightgbm as lgb

        params = dict(
            objective="binary", boost_from_average=True, learning_rate=.07,
            max_depth=4, num_leaves=16, max_bin=64, min_data_in_leaf=10,
            min_sum_hessian_in_leaf=1., lambda_l2=l2, seed=seed, num_threads=1,
            force_col_wise=True, deterministic=True, verbosity=-1,
            use_missing=False, zero_as_missing=False, is_enable_sparse=False,
            enable_bundle=False,
        )
        if penalty:
            # Stock LightGBM accepts unknown parameters with only a warning.
            abi = getattr(lgb.basic._LIB, "LGBM_BoostPathsABI", None)
            if abi is None or abi() != 1:
                raise RuntimeError("trajectory_penalty requires the BoostPaths ABI 1 build")
            params.update(trajectory_penalty=penalty, trajectory_history=HISTORY[history])
        return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=rounds,
                         keep_training_booster=True).free_dataset()

    if engine == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            loss_function="Logloss", boost_from_average=True, learning_rate=.07,
            iterations=rounds, grow_policy="SymmetricTree", depth=4, border_count=64,
            boosting_type="Plain", bootstrap_type="No", random_strength=0.,
            l2_leaf_reg=l2, leaf_estimation_method="Newton", leaf_estimation_iterations=1,
            random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False,
        ).fit(x, y)

    if engine == "xgboost":
        import xgboost as xgb

        params = dict(
            objective="binary:logistic", base_score=float(y.mean()), eta=.07,
            max_depth=4, tree_method="hist", max_bin=64, min_child_weight=1.,
            reg_lambda=l2, seed=seed, nthread=1,
        )
        return xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=rounds)

    if engine == "sklearn":
        from sklearn.ensemble import HistGradientBoostingClassifier

        # HistGradientBoostingClassifier has no n_jobs parameter.
        with threadpool_limits(limits=1):
            return HistGradientBoostingClassifier(
                loss="log_loss", learning_rate=.07, max_iter=rounds,
                max_depth=4, max_leaf_nodes=16, max_bins=64,
                min_samples_leaf=10, l2_regularization=l2,
                categorical_features=None, early_stopping=False, random_state=seed,
            ).fit(x, y)
    raise ValueError(f"Unknown engine {engine!r}")


def _prefixes(engine, model, query, rounds):
    if engine in ("lightgbm", "catboost"):
        from .engines import prediction_path

        # LightGBM folds the initial intercept into the first tree. CatBoost
        # stores it separately. prediction_path.raw includes it once in both.
        raw = prediction_path(engine, model, query).raw
        if engine == "lightgbm" and raw.shape[1] < rounds:
            # No admissible split left. Native predict at t > current_iteration
            # returns the last margin, i.e. every unused round adds zero.
            raw = np.pad(raw, ((0, 0), (0, rounds - raw.shape[1])), mode="edge")
    elif engine == "xgboost":
        import xgboost as xgb

        # Reuse the same DMatrix so XGBoost can cache incremental predictions.
        dm = xgb.DMatrix(query, nthread=1)
        raw = np.column_stack([
            model.predict(dm, iteration_range=(0, t), output_margin=True)
            for t in range(1, rounds + 1)
        ]).astype(float)
    elif engine == "sklearn":
        with threadpool_limits(limits=1):
            raw = np.column_stack(list(model.staged_decision_function(query)))
    else:
        raise ValueError(f"Unknown engine {engine!r}")
    if raw.shape != (len(query), rounds) or not np.isfinite(raw).all():
        raise RuntimeError(f"Invalid {engine} prediction path")
    return raw


def fit_paths(engine, X_train, y_train, X_all, *, rounds=80, seed=51,
              penalty=0., l2=3., history="previous", return_base=False):
    """Return n × rounds float64 native logit prefixes, with no bias column.

    If return_base is set, also return the common starting logit of the Train
    event rate. With raw, base = fit_paths(..., return_base=True), contributions
    are np.diff(raw, axis=1, prepend=base), including the first correction.
    """
    x, query = (np.ascontiguousarray(v, dtype=float) for v in (X_train, X_all))
    y = np.asarray(y_train)
    if (x.ndim != 2 or query.ndim != 2 or not x.size or not query.size
            or x.shape[1] != query.shape[1] or not np.isfinite(x).all()
            or not np.isfinite(query).all()):
        raise ValueError("Expected finite non-empty numeric matrices with matching columns")
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected one binary label per Train row and both classes")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("Expected a positive integer number of rounds")
    if not np.isfinite([penalty, l2]).all() or min(penalty, l2) < 0:
        raise ValueError("Expected finite nonnegative penalty and l2")
    if history not in HISTORY:
        raise ValueError(f"Unknown trajectory history {history!r}")
    if penalty and engine != "lightgbm":
        raise ValueError("Only LightGBM supports trajectory_penalty")
    if history != "previous" and not penalty:
        raise ValueError("A history control requires positive trajectory_penalty")
    y = np.ascontiguousarray(y, dtype=np.int32)
    model = _fit(engine, x, y, rounds=int(rounds), seed=int(seed) % 2**31,
                 penalty=float(penalty), l2=float(l2), history=history)
    raw = _prefixes(engine, model, query, int(rounds))
    return (raw, float(logit(y.mean()))) if return_base else raw
