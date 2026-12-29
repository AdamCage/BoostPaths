"""Reproduce the 062 prefix, logistic, LightGBM and Extra Trees comparisons."""

from pathlib import Path
from dev_controls import (
    HERE, fallback, np, perf_counter, ref, run, score, study, threadpool_limits, vector_hash,
)
from prefix import PrefixBoost
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from boostpaths.search import SearchBoost
from boostpaths.maxbias_kernel import njit

MODEL_NAMES = ("Gate", "Early", "FB", "Gate3", "FB3", "F", "LRcv", "ET", "LGB")
CS = (0.01, 0.1, 1., 10.)


def estimator(name, seed, exit_early=True):
    if name == "F":
        return SearchBoost(policy="profile", center=False, seed=seed)
    return PrefixBoost(mode=name.rstrip("3").lower(), fixed3=name.endswith("3"),
                       seed=seed, exit_early=exit_early)


def lr(x, y, query, seed, config):
    scaler = StandardScaler().fit(x)
    fit = LogisticRegression(C=config, max_iter=2000, tol=1e-8).fit(scaler.transform(x), y)
    assert fit.n_iter_.max() < 2000
    return fit.decision_function(scaler.transform(query))


@njit(cache=True)
def cell_counts(x, splits, cuts):
    """Nonempty terminal cells reached by training rows after pruning."""
    rounds, depth = splits.shape
    hits = np.zeros(1 << depth, np.int32)
    total = 0
    for r in range(rounds):
        hits.fill(0)
        for i in range(len(x)):
            index = 0
            for d in range(depth):
                j = splits[r, d]
                if j < 0:
                    break
                index += (1 << d) * int(x[i, j] > cuts[r, d])
            hits[index] += 1
        total += np.count_nonzero(hits)
    return total


def details(model, name, x):
    """Diagnostics use only complete training fits and stay outside the timer."""
    depth = np.array([np.sum(p.splits >= 0, axis=1) for p in model.paths_])
    assert depth.shape == (3, 512)
    cells = sum(cell_counts(x, p.splits, p.cuts) for p in model.paths_)
    assert cells <= np.sum(2 ** depth)
    info = dict(profile=model.depth_, attempts=int(model.attempts_.sum()),
                inner_attempts=model.inner_trials_, trees=depth.size, occupied=cells,
                depth=depth.mean(), **{f"depth{i}": int((depth == i).sum()) for i in range(8)})
    if name in ("Gate", "Gate3", "Early"):
        valid = model.trace_[..., 3] > 0
        positive = valid & (model.trace_[..., 0] > 1e-12)
        levels = np.arange(1, model.depth_ + 1)
        chosen = np.max(positive * levels, axis=2)
        np.testing.assert_array_equal(depth, chosen)
        early = np.cumprod(positive, axis=2).sum(axis=2)
        if name == "Early":
            np.testing.assert_array_equal(depth, early)
        info.update(recovered=int((depth > early).sum()), first_depth=early.mean(),
                    scored=valid.sum(axis=2).mean())
    return info


def warm_models():
    rng = np.random.default_rng(620123)
    with threadpool_limits(limits=1):
        x = rng.normal(size=(64, 5))
        y = (np.arange(64) % 2).astype(np.int8)
        for name in ("Gate", "Early", "FB", "F"):
            model = estimator(name, 19).fit(x, y)
            model.raw_margin(x)
            details(model, name, x)
        lr(x, y, x, 12, CS[0])
        ref._et(x, y, x, 12, {})
        ref._lgb(x, y, x, 12, ref.LGB_GRID[0])


def evaluate(job):
    meta = study.metadata(job)
    _, _, _, _, x, y, tr, te, folds, seed = job
    x, y, xt, yt = x[tr], y[tr], x[te], y[te]
    if not folds:
        return fallback(meta, MODEL_NAMES, y, yt)
    rows = []
    with threadpool_limits(limits=1):
        order = np.random.default_rng([620628, seed]).permutation(MODEL_NAMES[:6])
        for name in order:
            start = perf_counter()
            obj = estimator(str(name), seed).fit(x, y, folds=folds)
            z = obj.raw_margin(xt)
            a, b = obj.coef_
            cal = a * z + b
            elapsed = perf_counter() - start
            info = details(obj, name, x)
            if name == "Early":
                # Extra implementation check. No use in selection or timing.
                other = estimator(name, seed, False).fit(x, y, folds=folds)
                np.testing.assert_array_equal(other.raw_margin(xt), z)
                np.testing.assert_array_equal(other.coef_, obj.coef_)
                info.update(full_scan_trials=int(other.attempts_.sum()),
                            full_scan_inner=int(other.inner_trials_))
            rows.append(score(meta, str(name), yt, z, cal, a, b, elapsed, choice=-1, **info))
        for name, predictor, configs in (("LRcv", lr, CS), ("ET", ref._et, ({},)),
                                         ("LGB", ref._lgb, ref.LGB_GRID)):
            start = perf_counter()
            oof, best = ref._select(predictor, configs, x, y, folds, seed)
            a, b = ref.calibration_params(oof[best], y)
            z = ref._fit(predictor, x, y, xt, seed + 24576, configs[best])
            cal = a * z + b
            elapsed = perf_counter() - start
            losses = (np.logaddexp(0., oof) - y * oof).mean(axis=1)
            rows.append(score(meta, name, yt, z, cal, a, b, elapsed, choice=best,
                              oof_hash=vector_hash(oof[best]),
                              **{f"oof{i}": v for i, v in enumerate(losses)}))
    return sorted(rows, key=lambda row: MODEL_NAMES.index(row["model"]))


if __name__ == "__main__":
    run("dev_models", MODEL_NAMES, warm_models, evaluate, [Path(__file__), HERE / "prefix.py"])
