"""Calibrated single-threaded CatBoost controls for binary numeric data."""

import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from boostpaths.direction import _data, _integer, _matrix, calibration_params
from boostpaths.symmetric import _folds

# The order and defaults of the four 061 / 063 CatCV candidates matter for ties.
STRONG = (
    {},
    {"depth": 3},
    {"depth": 3, "iterations": 512, "learning_rate": 0.04},
    {"depth": 6, "iterations": 512, "learning_rate": 0.04},
)
STOP = {"short": (48,), "fast": (96,), "full": (64, 128, 256)}
RATE = {"short": 0.18, "fast": 0.12, "full": 0.07}


class _OneCPU(CatBoostClassifier):
    def get_feature_importance(self, *args, **kwargs):
        # CatBoost also requests this internally after fitting, defaulting to -1.
        if len(args) >= 4:
            args = (*args[:3], 1, *args[4:])
        else:
            kwargs["thread_count"] = 1
        return super().get_feature_importance(*args, **kwargs)


def _constant(y):
    return float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))


def _train(x, y, seed, config):
    if not np.any(x != x[0]):
        return _constant(y)
    model = _OneCPU(
        **config,
        random_seed=seed,
        thread_count=1,
        task_type="CPU",
        verbose=False,
        allow_writing_files=False,
    ).fit(Pool(x, y, thread_count=1))
    if model.tree_count_ != config.get("iterations", 1000):
        raise RuntimeError("Unexpected CatBoost tree count")
    return model


def _margin(model, query, end=0):
    if isinstance(model, float):
        return np.full(query.num_row(), model)
    z = model.predict(
        query, prediction_type="RawFormulaVal", thread_count=1, ntree_end=end
    )
    if z.shape != (query.num_row(),) or not np.isfinite(z).all():
        raise ValueError("Invalid CatBoost prediction")
    return z


def _oof(x, y, folds, seed, config, stops=(0,)):
    z = np.full((len(stops), len(y)), np.nan)
    count = 0
    for k, (a, v) in enumerate(folds):
        model = _train(x[a], y[a], seed + 8192 * k, config)
        count += int(not isinstance(model, float))
        query = Pool(x[v], thread_count=1)
        for i, end in enumerate(stops):
            z[i, v] = _margin(model, query, end)
    if not np.isfinite(z).all():
        raise RuntimeError("Incomplete OOF predictions")
    return z, count


def _select(x, y, folds, seed, profile):
    if profile == "strong":
        configs = STRONG
        runs = [_oof(x, y, folds, seed, c) for c in configs]
    else:
        stops = STOP[profile]
        configs = [
            {
                "iterations": n,
                "depth": 2 if profile == "short" else 3,
                "learning_rate": RATE[profile],
                "border_count": 16 if profile == "short" else 32,
            }
            for n in stops
        ]
        runs = [_oof(x, y, folds, seed, configs[-1], stops)]
    count = sum(n for _, n in runs)
    scores = np.vstack([s for s, _ in runs])
    losses = (np.logaddexp(0.0, scores) - scores * y).mean(axis=1)
    choice = int(np.argmin(losses))
    best = configs[choice]
    inner = [scores[choice]]
    if profile == "strong":
        for m in (1, 2):
            z, n = _oof(x, y, folds, seed + m, best)
            count += n
            inner.append(z[0])
    coef = calibration_params(np.mean(inner, axis=0), y)
    models = [_train(x, y, seed + 24576 + m, best) for m in range(len(inner))]
    count += sum(not isinstance(m, float) for m in models)
    return choice, losses, coef, models, count, best.get("iterations", 1000)


class Cat64Classifier(ClassifierMixin, BaseEstimator):
    """Use three supplied validation folds or stratify the labelled rows by seed."""

    def __init__(self, *, seed=0, profile="fast"):
        self.seed = seed
        self.profile = profile

    def fit(self, X, y, *, folds=None):
        x, y = _data(X, y, False)
        if self.profile not in (*STOP, "strong") or not _integer(self.seed, 0):
            raise ValueError(
                "Use short, fast, full or strong and a nonnegative integer seed"
            )
        seed = int(self.seed)
        fallback = min(y.sum(), len(y) - y.sum()) < 3
        if fallback:
            result = (-1, np.array([]), np.array([1.0, 0.0]), [_constant(y)], 0, 0)
        else:
            checked = _folds(x, y, seed, folds)
            if any(np.ptp(y[a]) == 0 for a, _ in checked):
                raise ValueError("Each training split must contain both classes")
            with threadpool_limits(limits=1):
                result = _select(x, y, checked, seed, self.profile)
        (
            self.choice_,
            self.losses_,
            self.coef_,
            self.models_,
            self.fit_count_,
            self.iterations_,
        ) = result
        self.classes_ = np.arange(2)
        self.fallback_ = fallback
        self.n_features_in_ = x.shape[1]
        return self

    def raw_margin(self, X):
        check_is_fitted(self, "models_")
        query = Pool(_matrix(X, self.n_features_in_), thread_count=1)
        return np.mean([_margin(model, query) for model in self.models_], axis=0)

    def decision_function(self, X):
        z = self.raw_margin(X)
        return self.coef_[0] * z + self.coef_[1]

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def fit(x, y, folds, seed, profile="fast"):
    """Fit exclusively on the supplied 0/1 data and return a sklearn-style estimator."""
    return Cat64Classifier(seed=seed, profile=profile).fit(x, y, folds=folds)
