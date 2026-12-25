"""Exhaustive, row-based check of native LightGBM's first penalized tree.

The five fixtures were selected using the unmodified library and the oracle to
exercise different decisions. They say nothing about the frequency of changes.
The model dump exposes the winning splits, not scores of rejected thresholds.
"""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from scipy.special import expit

ETA = .07
L2 = 3.
LAMBDA = .5
SEEDS = (4, 7, 9, 34, 35)
MODES = ("standard", "history", "zero")


def has_patch() -> bool:
    abi = getattr(lgb.basic._LIB, "LGBM_BoostPathsABI", None)
    return abi is not None and abi() == 1


def _fixture(seed):
    rng = np.random.default_rng(seed)
    # All six levels occur on every feature. The five midpoints
    # 1.5, 2.5, ..., 5.5 define every distinct nontrivial split at the root.
    X = rng.integers(1, 7, size=(192, 4)).astype(float)
    y = rng.integers(0, 2, size=len(X))
    return X, y


def _fit(X, y, mode):
    params = dict(objective="binary", verbosity=-1, learning_rate=ETA,
                  lambda_l2=L2, num_leaves=4, min_data_in_leaf=1,
                  min_data_in_bin=1, use_missing=False, zero_as_missing=False,
                  is_enable_sparse=False, enable_bundle=False,
                  num_threads=1, force_col_wise=True)
    if mode != "standard":
        if not has_patch():
            raise RuntimeError("The audit requires BoostPaths ABI 1")
        params.update(trajectory_penalty=LAMBDA, trajectory_history=int(mode == "zero"))
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=3, keep_training_booster=True)


def _state(model, X, y):
    def raw(n):
        return model.predict(X, raw_score=True, num_iteration=n, num_threads=1)

    z = raw(2)
    p = expit(z)
    # The binary objective supplies float32 derivatives to the CPU learner.
    grad = np.float32(p - y).astype(float)
    hess = np.float32(p * (1. - p)).astype(float)
    return grad, hess, z - raw(1)


@dataclass(frozen=True)
class _Candidate:
    node: str
    feature: int
    threshold: float
    gain: float
    delta: float
    score: float


def _solutions(X, state, mode):
    """Rebuild all partitions on every step, without histograms or cached scores."""
    g, h, previous = state
    d = previous if mode == "history" else np.zeros_like(previous)
    lam = 0. if mode == "standard" else LAMBDA

    def objective(rows):
        G, H = g[rows].sum(), h[rows].sum() + L2
        step = -ETA * G / H
        # Sum the squared distances themselves, including the constant d_i^2.
        return float(G * G / H), float(np.sum((step - d[rows])**2)), step

    leaves = {"root": np.arange(len(X))}
    rounds = []
    for _ in range(3):
        candidates = []
        for node, rows in leaves.items():
            pg, pr, _ = objective(rows)
            for f in range(X.shape[1]):
                for cut in (5.5, 4.5, 3.5, 2.5, 1.5):
                    left = X[rows, f] <= cut
                    if left.all() or not left.any():
                        continue
                    lg, lr, _ = objective(rows[left])
                    rg, rr, _ = objective(rows[~left])
                    gain, delta = lg + rg - pg, lr + rr - pr
                    score = gain - lam / ETA * max(0., delta)
                    candidates.append(_Candidate(node, f, cut, gain, delta, score))
        ordered = sorted(candidates, key=lambda x: -x.score)
        best = ordered[0]
        if best.score <= 0. or best.score - ordered[1].score < 1e-6:
            raise AssertionError("Fixture must have an unambiguous positive winner")
        rounds.append(ordered)
        rows = leaves.pop(best.node)
        left = X[rows, best.feature] <= best.threshold
        leaves[best.node + "L"], leaves[best.node + "R"] = rows[left], rows[~left]
    predicted = np.empty(len(X))
    for rows in leaves.values():
        predicted[rows] = objective(rows)[2]
    return rounds, predicted


def _splits(node, path="root"):
    if "split_index" in node:
        yield node["split_index"], path, node
        yield from _splits(node["left_child"], path + "L")
        yield from _splits(node["right_child"], path + "R")


def _check(seed, X, state, mode, native):
    rounds, v = _solutions(X, state, mode)
    tree = native.dump_model()["tree_info"][2]["tree_structure"]
    actual = native.predict(X, start_iteration=2, num_iteration=1,
                            raw_score=True, num_threads=1)
    np.testing.assert_allclose(actual, v, rtol=0., atol=1e-12)
    for step, (ordered, (idx, node, split)) in enumerate(
            zip(rounds, sorted(_splits(tree)), strict=True)):
        winner = ordered[0]
        plain = max(ordered, key=lambda x: x.gain)
        if (idx, node, split["split_feature"]) != (step, winner.node, winner.feature):
            raise AssertionError((seed, mode, step, node, split, winner))
        np.testing.assert_allclose(split["threshold"], winner.threshold, atol=1e-12, rtol=0.)
        # LightGBM stores the winning gain in its tree as a float32.
        np.testing.assert_allclose(split["split_gain"], winner.score, atol=1e-7, rtol=1e-7)
        change = ("leaf" if plain.node != winner.node else
                  "feature" if plain.feature != winner.feature else
                  "threshold" if plain.threshold != winner.threshold else "same")
        yield dict(seed=seed, mode=mode, step=step + 1, candidates=len(ordered),
                   branch=node, feature=winner.feature, threshold=winner.threshold,
                   plain_branch=plain.node, plain_feature=plain.feature,
                   plain_threshold=plain.threshold, change=change,
                   plain_best_gain=plain.gain, plain_best_adjusted=plain.score,
                   gain=winner.gain, delta=winner.delta, oracle_gain=winner.score,
                   runner_up=ordered[1].score, native_gain=split["split_gain"],
                   gain_error=abs(split["split_gain"] - winner.score),
                   step_error=float(np.max(abs(actual - v))))


def audit() -> list[dict]:
    """Verify all 45 decisions and all row updates, returning one record per decision."""
    if not has_patch():
        raise RuntimeError("The audit requires BoostPaths ABI 1")
    records = []
    for seed in SEEDS:
        X, y = _fixture(seed)
        base = _fit(X, y, "standard")
        prefix = base.dump_model()["tree_info"][:2]
        state = _state(base, X, y)
        for mode in MODES:
            model = base if mode == "standard" else _fit(X, y, mode)
            if model.dump_model()["tree_info"][:2] != prefix:
                raise AssertionError("First two trees changed before the penalty was enabled")
            records.extend(_check(seed, X, state, mode, model))
    return records
