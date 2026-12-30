"""071. One common inner split, validation log loss, then a fresh full-data fit."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import expit


MAX_ROUNDS = 768
PATIENCE = 50


def _configs(name, size, seed):
    """Keep the same parameters for tuning and refit, including the leaf minimum."""
    if name == "catboost":
        base = dict(
            loss_function="Logloss", learning_rate=0.07, boost_from_average=True,
            random_seed=seed, thread_count=1, allow_writing_files=False, verbose=False,
        )
        return [
            dict(base, depth=6, l2_leaf_reg=3.0),
            dict(base, depth=4, l2_leaf_reg=6.0),
        ]
    if name == "lightgbm":
        base = dict(
            objective="binary", metric="binary_logloss", learning_rate=0.07,
            min_data_in_leaf=max(2, min(20, size // 20)), seed=seed, num_threads=1,
            deterministic=True, force_col_wise=True, verbosity=-1,
        )
        return [
            dict(base, num_leaves=31, lambda_l2=1.0),
            dict(base, num_leaves=7, lambda_l2=3.0, feature_fraction=0.85),
        ]
    if name == "xgboost":
        base = dict(
            objective="binary:logistic", eval_metric="logloss", learning_rate=0.07,
            tree_method="hist", seed=seed, nthread=1,
        )
        return [
            dict(base, max_depth=6, reg_lambda=1.0),
            dict(base, max_depth=3, reg_lambda=3.0, subsample=0.9, colsample_bytree=0.9),
        ]
    raise ValueError(f"Unknown baseline {name!r}")


@dataclass
class _Classifier:
    """Use one prediction thread too. CatBoost otherwise changes the thread count."""

    name: str
    model: object

    def predict_proba(self, X):
        if self.name == "catboost":
            return self.model.predict_proba(X, thread_count=1)
        if self.name == "lightgbm":
            p = self.model.predict(X, num_threads=1)
        else:
            # Float32 probabilities can round to 1 even for finite margins near 17.
            margin = self.model.inplace_predict(X, predict_type="margin")
            p = expit(margin.astype(float))
        return np.column_stack((1 - p, p))


def _train(name, params, X, y, rounds, valid=None):
    """Return a native model and validation curve. Refit has no evaluation data."""
    history = {}
    if name == "catboost":
        model = CatBoostClassifier(**params, iterations=rounds)
        if valid is None:
            model.fit(X, y)
        else:
            model.fit(X, y, eval_set=valid, early_stopping_rounds=PATIENCE)
            return model, model.get_evals_result()["validation"]["Logloss"]
    elif name == "lightgbm":
        train = lgb.Dataset(X, label=y)
        kwargs = {}
        if valid is not None:
            kwargs = dict(
                valid_sets=[lgb.Dataset(valid[0], label=valid[1], reference=train)],
                valid_names=["val"],
                callbacks=[
                    lgb.record_evaluation(history),
                    lgb.early_stopping(PATIENCE, verbose=False),
                ],
            )
        model = lgb.train(params, train, num_boost_round=rounds, **kwargs)
        if valid is not None:
            return model, history["val"]["binary_logloss"]
    else:
        train = xgb.DMatrix(X, label=y, nthread=1)
        kwargs = {}
        if valid is not None:
            holdout = xgb.DMatrix(valid[0], label=valid[1], nthread=1)
            kwargs = dict(
                evals=[(holdout, "val")], early_stopping_rounds=PATIENCE,
                evals_result=history, verbose_eval=False,
            )
        model = xgb.train(params, train, num_boost_round=rounds, **kwargs)
        if valid is not None:
            return model, history["val"]["logloss"]
    return model, None


def fit_baseline(name, X, y, train_idx, val_idx, seed, *, fast=False):
    """Fit on outer training rows only. The supplied indices must partition them."""
    X, y = np.asarray(X), np.asarray(y)
    train_idx, val_idx = np.asarray(train_idx), np.asarray(val_idx)
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected finite 2D numeric X and one label per row")
    indices = train_idx, val_idx
    valid_indices = all(i.ndim == 1 and i.dtype.kind in "iu" and i.size for i in indices)
    if not valid_indices or not np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(y))):
        raise ValueError("Inner split must be a disjoint partition of the training rows")
    if not np.isin(y, [0, 1]).all() or np.unique(y[train_idx]).size != 2:
        raise ValueError("Expected 0/1 labels and both classes in inner training")

    configs = _configs(name, len(train_idx), int(seed))
    inner = X[train_idx], y[train_idx]
    valid = X[val_idx], y[val_idx]
    trials = []
    for i, params in enumerate(configs[:1] if fast else configs):
        model, curve = _train(name, params, *inner, MAX_ROUNDS, valid)
        del model
        if not np.isfinite(curve).all():
            raise FloatingPointError(f"Nonfinite {name} validation loss")
        best = int(np.argmin(curve))
        trials.append(dict(
            config=i, rounds=best + 1, val_loss=float(curve[best]),
            evaluated=len(curve), params=params,
        ))
    del inner, valid
    chosen = min(trials, key=lambda trial: trial["val_loss"])
    model, _ = _train(name, chosen["params"], X, y, chosen["rounds"])
    diagnostics = {key: chosen[key] for key in ("config", "rounds", "val_loss")}
    return _Classifier(name, model), dict(diagnostics, trials=trials)
