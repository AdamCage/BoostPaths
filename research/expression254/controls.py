"""254. Single-threaded baselines fitted on training rows only."""

import json
import pickle
from dataclasses import dataclass
from functools import lru_cache

import catboost as cb
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from boostpaths.canopy_paths.model import _encode
from boostpaths.cycle_paths import CycleBoost
from boostpaths.direction_kernel import njit
from boostpaths.geometry import GeometryBoost
from boostpaths.geometry_kernel import _scalar

HISTORY = ("geometry", "axis", "common", "cycle")
LIBS = ("catboost", "lightgbm", "xgboost")


def config(name, attempt):
    """Trajectory parameters, excluding the common seed, cap and patience."""
    if name not in HISTORY + LIBS or attempt < 0:
        raise ValueError("Invalid benchmark configuration")
    if name == "geometry":
        return dict(depth=3, learning_rate=.10, l2=3., min_leaf=8, families="all")
    # Start with the common post-pilot setting, then vary size and regularization.
    prefix = ((6, .10, 6., 31), (6, .12, 2., 31), (4, .07, 6., 15),
              (8, .09, 2., 127), (6, .07, 3., 63), (3, .10, 1., 7))
    fraction, rows, minimum = 1., 1., 20
    if attempt < len(prefix):
        depth, rate, l2, leaves = prefix[attempt]
    else:
        rng = np.random.default_rng([254, attempt])
        depth = int(rng.integers(3, 10))
        leaves = 2 ** (depth - 1) - 1
        rate = float(np.exp(rng.uniform(np.log(.025), np.log(.25))))
        l2 = float(np.exp(rng.uniform(np.log(.25), np.log(32.))))
        fraction = float(rng.choice([.6, .8, 1.]))
        rows = float(rng.choice([.65, .85, 1.]))
        minimum = int(rng.choice([5, 10, 20, 40]))
    if name in HISTORY:
        return dict(mode=name, max_depth=depth, learning_rate=rate, min_leaf=8,
                    l2=l2, max_bins=128)
    if name == "catboost":
        bootstrap = dict(bootstrap_type="Bernoulli", subsample=rows) if rows < 1 else {}
        return dict(depth=depth, loss_function="Logloss", learning_rate=rate, rsm=fraction,
                    boost_from_average=True, l2_leaf_reg=l2, leaf_estimation_iterations=10,
                    thread_count=1, allow_writing_files=False, verbose=False, **bootstrap)
    if name == "lightgbm":
        return dict(objective="binary", metric="binary_logloss", learning_rate=rate,
                    num_leaves=leaves, min_data_in_leaf=minimum, lambda_l2=l2,
                    bagging_fraction=rows, bagging_freq=int(rows < 1), feature_fraction=fraction,
                    deterministic=True, force_col_wise=True, num_threads=1, verbosity=-1)
    return dict(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                max_depth=depth, learning_rate=rate, reg_lambda=l2, colsample_bytree=fraction,
                subsample=rows, min_child_weight=1. if attempt < len(prefix) else minimum / 5,
                nthread=1)


@dataclass
class _Input:
    name: str
    vocabulary: dict
    fill: np.ndarray | None

    @classmethod
    def learn(cls, name, x, cats):
        if len(cats) and name not in LIBS:
            raise ValueError("Historical estimators accept only numeric inputs")
        vocabulary = {int(j): np.unique(x[np.isfinite(x[:, j]), j]) for j in cats}
        fill = None
        if name in HISTORY:
            fill = np.zeros(x.shape[1])
            for j, col in enumerate(x.T):
                finite = col[np.isfinite(col)]
                if finite.size:
                    fill[j] = np.median(finite)
        return cls(name, vocabulary, fill)

    def __call__(self, x):
        z = np.asarray(x, dtype=float, order="C")
        if self.fill is not None:
            return np.where(np.isfinite(z), z, self.fill)
        if not self.vocabulary and not np.isinf(z).any():
            return z
        z = np.where(np.isfinite(z), z, np.nan)
        if self.name == "catboost" and self.vocabulary:
            z = z.astype(object)
        for j, vocabulary in self.vocabulary.items():
            # Unknown or absent levels share one bucket, independent of validation data.
            col = np.asarray(x[:, j], dtype=float)
            code = np.searchsorted(vocabulary, col)
            known = np.isin(col, vocabulary)
            if self.name == "catboost":
                z[:, j] = np.where(known, code, -1).astype(str)
            else:
                z[:, j] = np.where(known, code, np.nan)
        return z


@dataclass
class Benchmark:
    inputs: _Input
    model: object
    best_iteration: int
    attempted: int

    def decision_function(self, X):
        z = self.inputs(X)
        name, model = self.inputs.name, self.model
        if name == "catboost":
            raw = model.predict(z, prediction_type="RawFormulaVal", thread_count=1)
        elif name == "lightgbm":
            raw = model.predict(z, raw_score=True, num_threads=1)
        elif name == "xgboost":
            raw = model.inplace_predict(z, predict_type="margin")
        else:
            raw = model.decision_function(z)
        return np.asarray(raw, dtype=float).reshape(len(z))

    def stats(self, X, costs=None):
        """Maximum retained tree depth and mean logical field reads over paths."""
        z = self.inputs(X)
        weights = np.ones(z.shape[1]) if costs is None else np.asarray(costs, dtype=float)
        if weights.shape != (z.shape[1],):
            raise ValueError("One read cost per model input required")
        depth, reads = _usage(self.inputs.name, self.model, z, weights)
        return dict(bytes=len(pickle.dumps(self, protocol=5)), depth=int(depth), reads=float(reads))


def _geometry(params, train, valid, rounds, patience, seed):
    # fit(validation_indices=...) would refit on train + validation. Use its
    # validation pass directly and retain the actual minimizing prefix.
    model = GeometryBoost(**params, n_estimators=rounds, patience=patience, random_state=seed)
    model.n_features_in_ = train[0].shape[1]
    model.classes_ = np.array([0, 1])
    model.center_, model.scale_, model.intercept_, trees, curve = model._train(
        *train, rounds, model._check(), valid)
    model.rounds_ = int(np.argmin(curve)) + 1
    model.estimators_ = trees[:model.rounds_]
    model.validation_loss_ = curve
    return model, curve


def fit(name, attempt, X, y, Xv, yv, *, cats=(), rounds=1536, patience=50, seed=42):
    """Train one path. No access to outer inputs, outcomes, or latent probabilities."""
    params = config(name, attempt)
    inputs = _Input.learn(name, X, cats)
    x, v = inputs(X), inputs(Xv)
    y, yv = np.asarray(y, dtype=float), np.asarray(yv, dtype=float)
    cats = list(inputs.vocabulary)
    if name == "geometry":
        model, curve = _geometry(params, (x, y), (v, yv), rounds, patience, seed)
    elif name in HISTORY:
        model = CycleBoost(n_estimators=rounds, patience=patience, **params)
        model.fit(x, y, eval_set=(v, yv))
        curve = model.validation_curve_
    elif name == "catboost":
        model = cb.CatBoostClassifier(**params, iterations=rounds, random_seed=seed,
                                      cat_features=cats, use_best_model=False)
        model.fit(x, y, eval_set=(v, yv), early_stopping_rounds=patience)
        curve = model.get_evals_result()["validation"]["Logloss"]
    elif name == "lightgbm":
        tr = lgb.Dataset(x, y, categorical_feature=cats)
        va = lgb.Dataset(v, yv, reference=tr)
        record = {}
        callbacks = [lgb.record_evaluation(record), lgb.early_stopping(patience, verbose=False)]
        model = lgb.train(dict(params, seed=seed), tr, num_boost_round=rounds,
                          valid_sets=[va], valid_names=["v"], callbacks=callbacks)
        curve = record["v"]["binary_logloss"]
    else:
        types = ["c" if j in cats else "q" for j in range(x.shape[1])] if cats else None
        tr = xgb.DMatrix(x, label=y, feature_types=types, nthread=1)
        va = xgb.DMatrix(v, label=yv, feature_types=types, nthread=1)
        record = {}
        model = xgb.train(dict(params, seed=seed), tr, num_boost_round=rounds,
                          evals=[(va, "v")], evals_result=record, verbose_eval=False,
                          early_stopping_rounds=patience)
        curve = record["v"]["logloss"]
    if not 1 <= len(curve) <= rounds or not np.isfinite(curve).all():
        raise ArithmeticError("Invalid validation trajectory")
    best = int(np.argmin(curve)) + 1
    if name == "catboost" and model.tree_count_ > best:
        model.shrink(ntree_end=best)
    elif name == "xgboost" and model.num_boosted_rounds() > best:
        model = model[:best]
        model.set_param({"nthread": 1})
    elif name == "lightgbm":
        # A step with no eligible split can leave the number of trees unchanged.
        if model.num_trees() > best:
            model.model_from_string(model.model_to_string(num_iteration=best))
            model.best_iteration = best
        best = model.num_trees()
    return Benchmark(inputs, model, int(best), len(curve))


@lru_cache(maxsize=1)
def warm():
    """Call in each process before timing, with data outside the study."""
    x = np.random.default_rng(254000).normal(size=(300, 6))
    x[:, 1] = np.floor(x[:, 1])
    y = (x[:, 0] + x[:, 2] * x[:, 3] > 0).astype(float)
    for name in HISTORY + LIBS:
        for cats in ([(), (1,)] if name in LIBS else [()]):
            model = fit(name, 0, x[:200], y[:200], x[200:], y[200:], rounds=3, cats=cats)
            model.decision_function(x[200:])


@njit(cache=True)
def _geometry_reads(z, costs, kind, arity, cols, weights, cuts):
    reads = 0.
    for row in z:
        j = 0
        while kind[j]:
            for k in range(arity[j]):
                reads += costs[cols[j, k]]
            value = _scalar(kind[j], row, cols[j], weights[j], arity[j])
            j = 2 * j + 1 + int(value > cuts[j])
    return reads


@njit(cache=True)
def _cycle_reads(z, costs, rules):
    reads = 0.
    for tree in rules:
        for row in z:
            j = 0
            while j < len(tree) and tree[j, 0] >= 0:
                a, u, b, v, mask = tree[j]
                reads += costs[a]
                if mask != 12:
                    reads += costs[b]
                bit = 2 * int(row[a] > u) + int(row[b] > v)
                j = 2 * j + 1 + ((mask >> bit) & 1)
    return reads


def _paths(node, costs, table, depth=0, reads=0.):
    """Map LightGBM or XGBoost leaf IDs to the read costs of their paths."""
    if "children" in node:
        children = node["children"]
        field = int(node["split"].removeprefix("f"))
    elif "left_child" in node:
        children = (node["left_child"], node["right_child"])
        field = node["split_feature"]
    else:
        table[node.get("nodeid", node.get("leaf_index", 0))] = reads
        return depth
    return max(_paths(child, costs, table, depth + 1, reads + costs[field])
               for child in children)


def _usage(name, model, z, costs):
    if name == "geometry":
        rows = model._input(z)
        depth, reads = 0, 0.
        for tree in model.estimators_:
            active = np.flatnonzero(tree.kind)
            if active.size:
                depth = max(depth, int(active[-1] + 1).bit_length())
            reads += _geometry_reads(rows, costs, *tree.arrays()[:-1])
        return depth, reads / len(z)
    if name in HISTORY:
        active = np.flatnonzero((model.rules_[:, :, 0] >= 0).any(axis=0))
        depth = int(active[-1] + 1).bit_length() if active.size else 0
        return depth, _cycle_reads(_encode(z, model.thresholds_), costs, model.rules_) / len(z)
    if name == "catboost":
        depths = np.log2(model.get_tree_leaf_counts()).astype(int)
        if np.all(costs == 1):
            return depths.max(), depths.sum()
        if model.get_cat_feature_indices():
            raise ValueError("Weighted CatBoost usage requires numeric features")
        # All paths of an oblivious tree visit the same predicates.
        reads = sum(costs[int(split.partition(",")[0])] for t in range(len(depths))
                    for split in model._get_tree_splits(t, None))
        return depths.max(), reads
    if name == "xgboost":
        matrix = xgb.DMatrix(z, feature_types=model.feature_types, nthread=1)
        leaf = model.predict(matrix, pred_leaf=True)
        trees = map(json.loads, model.get_dump(dump_format="json"))
    else:
        leaf = model.predict(z, pred_leaf=True, num_threads=1)
        trees = (t["tree_structure"] for t in model.dump_model()["tree_info"])
    depth, reads = 0, 0.
    for tree, ids in zip(trees, leaf.reshape(len(z), -1).astype(int).T, strict=True):
        table = {}
        depth = max(depth, _paths(tree, costs, table))
        freq = np.bincount(ids)
        reads += sum(table[k] * freq[k] for k in np.flatnonzero(freq))
    return depth, reads / len(z)
