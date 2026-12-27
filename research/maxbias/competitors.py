"""Single-threaded comparison models for study 061. See competitors.md."""
from hashlib import sha256
from pathlib import Path

import catboost
import lightgbm as lgb
import numpy as np
import sklearn
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from boostpaths.direction import _data, _integer, _matrix, calibration_params
from boostpaths.symmetric import _folds


METHODS = ("Cat", "CatCV", "LGB", "ET")
CAT_GRID = (
    {},
    dict(depth=3),
    dict(depth=3, iterations=512, learning_rate=.04),
    dict(depth=6, iterations=512, learning_rate=.04),
)
LGB_GRID = (
    dict(max_depth=3, num_leaves=8, min_data_in_leaf=2, lambda_l2=1.),
    dict(max_depth=3, num_leaves=8, min_data_in_leaf=5, lambda_l2=3.),
    dict(max_depth=6, num_leaves=31, min_data_in_leaf=2, lambda_l2=1.),
    dict(max_depth=6, num_leaves=31, min_data_in_leaf=5, lambda_l2=3.),
)
ET_TREES = 256


def versions():
    """Include the actual native LightGBM library, even for a patched wheel."""
    lib = lgb.basic._LIB
    abi = getattr(lib, "LGBM_BoostPathsABI", None)
    return dict(catboost=catboost.__version__, lightgbm=lgb.__version__,
                sklearn=sklearn.__version__, boostpaths_abi=abi() if abi else None,
                lightgbm_sha256=sha256(Path(lib._name).read_bytes()).hexdigest())


def _constant(y, count):
    p = (y.sum()+.5)/(len(y)+1.)
    return np.full(count, np.log(p/(1.-p)))


def _cat(x, y, query, seed, config):
    model = catboost.CatBoostClassifier(
        **config, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False
    ).fit(x, y)
    if model.tree_count_ != config.get("iterations", 1000):
        raise RuntimeError("Unexpected number of CatBoost trees")
    return model.predict(query, prediction_type="RawFormulaVal", thread_count=1)


def _lgb(x, y, query, seed, config):
    params = dict(
        **config, objective="binary", boosting_type="gbdt", extra_trees=True,
        learning_rate=.04, max_bin=255, min_data_in_bin=1, enable_bundle=False,
        deterministic=True, num_threads=1, force_col_wise=True, verbosity=-1,
        seed=seed % 2**31, extra_seed=seed % 2**31,
    )
    model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=256,
                      keep_training_booster=True)
    return model.predict(query, raw_score=True, num_threads=1)


def _et(x, y, query, seed, config):
    model = ExtraTreesClassifier(
        n_estimators=ET_TREES, max_features="sqrt", min_samples_leaf=1,
        bootstrap=False, random_state=seed % 2**32, n_jobs=1,
    ).fit(x, y)
    p = model.predict_proba(query)[:, 1]
    bound = .5/(ET_TREES+1.)
    return logit(np.clip(p, bound, 1.-bound))


def _fit(predictor, x, y, query, seed, config):
    # CatBoost cannot fit a completely constant design. Use one rule for all
    # competitors whenever this happens inside a calibration split.
    if not np.any(x != x[0]):
        return _constant(y, len(query))
    margin = np.asarray(predictor(x, y, query, seed, config), dtype=float)
    if margin.shape != (len(query),) or not np.isfinite(margin).all():
        raise ValueError("Invalid comparison margin")
    return margin


def _select(predictor, configs, x, y, folds, seed):
    """Test features and labels are unavailable throughout model selection."""
    oof = np.full((len(configs), len(y)), np.nan)
    for i, config in enumerate(configs):
        for k, (a, v) in enumerate(folds):
            oof[i, v] = _fit(predictor, x[a], y[a], x[v], seed+k*8192, config)
    if not np.isfinite(oof).all():
        raise ValueError("Missing out-of-fold margins")
    losses = (np.logaddexp(0., oof)-y*oof).mean(axis=1)
    return oof, int(np.argmin(losses))


def predict(x, y, xt, folds, seed, *, methods=METHODS):
    """Return {name: (uncalibrated logits, calibrated logits, zero-based index)}.

    All folds use relative training indices. Empty folds signal the common
    small-minority fallback. No validation labels beyond the original y enter.
    """
    x, y = _data(x, y, False)
    xt = _matrix(xt, x.shape[1])
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("Unknown, empty or duplicate comparison methods")
    if not _integer(seed, 0):
        raise ValueError("Invalid seed")
    seed = int(seed)
    folds = list(folds)
    if not folds:
        z = _constant(y, len(xt))
        return {name: (z.copy(), z.copy(), 0) for name in methods}
    folds = _folds(x, y, seed, folds)
    if any(np.ptp(y[a]) == 0 for a, _ in folds):
        raise ValueError("Each calibration fit needs both classes")

    results = {}
    with threadpool_limits(limits=1):
        for predictor, configs, names in (
            (_cat, CAT_GRID if "CatCV" in methods else CAT_GRID[:1], ("Cat", "CatCV")),
            (_lgb, LGB_GRID, ("LGB",)),
            (_et, ({},), ("ET",)),
        ):
            required = [name for name in names if name in methods]
            if not required:
                continue
            oof, best = _select(predictor, configs, x, y, folds, seed)
            refits = {}
            for name in required:
                index = 0 if name == "Cat" else best
                if index not in refits:
                    a, b = calibration_params(oof[index], y)
                    z = _fit(predictor, x, y, xt, seed+3*8192, configs[index])
                    refits[index] = (z, a*z+b)
                raw, calibrated = refits[index]
                results[name] = raw.copy(), calibrated.copy(), index
    return {name: results[name] for name in methods}
