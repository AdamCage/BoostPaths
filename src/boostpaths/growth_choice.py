"""Paired size by growth interaction for the selection policy (023)."""
from hashlib import sha256
import itertools

import numpy as np

from . import engines
from .noise import loss
from .selection import KEYS, curvature, design, estimate, execute, fit_default, parser, training_stats
from .validation_choice import aggregate, choose, compare
from .worlds import generate

PROFILES = ("bounded", "free", "conservative")
SIZES = (300, 1000, 3000)


def fit_regime(engine, X, y, seed, profile):
    import lightgbm as lgb

    if profile == "bounded":
        return fit_default(engine, X, y, seed, profile)
    if profile not in PROFILES:
        raise ValueError(profile)
    regular = profile == "conservative"
    params = dict(objective="binary", boost_from_average=False, learning_rate=.07, max_depth=-1,
                  num_leaves=8 if regular else 16, max_bin=64, lambda_l2=8 if regular else 3,
                  min_data_in_leaf=20 if regular else 5, min_sum_hessian_in_leaf=1,
                  bagging_fraction=.8, bagging_freq=1, bagging_seed=seed, seed=seed,
                  force_col_wise=True, num_threads=1, verbosity=-1)
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=100,
                     keep_training_booster=True).free_dataset()


def actual_stats(model, X, y):
    count = model.num_trees()
    if count == 100:
        return dict(trees=count, **training_stats("lightgbm", model, X, y))
    if not 1 <= count < 100:
        raise ValueError("Unexpected tree count")
    v = engines.prediction_path("lightgbm", model, X).increments
    z = engines.margin("lightgbm", model, X)
    np.testing.assert_allclose(v.sum(axis=1), z, atol=1e-9, rtol=0)
    leaves = sum(t["num_leaves"] for t in model.dump_model()["tree_info"])
    return dict(trees=count, fingerprint=sha256(z.astype("<f8").tobytes()).hexdigest(),
                leaves=leaves, train=loss(z, y).mean(), **curvature(v))


def simulate(task):
    world, rep, engine, profile, size, s = task
    train = generate(world, 3000, s)
    X, y = train.X[:size], train.y[:size]
    val = generate(world, 400, s+2)
    rows, models = [], []
    for j in range(16):
        model = fit_regime(engine, X, y, s+10+j, profile)
        row = dict(zip(KEYS, task[:5]), start=j, seed=s+10+j, **actual_stats(model, X, y))
        row["validation"] = loss(engines.margin(engine, model, val.X), val.y).mean()
        rows.append(row)
        models.append(model)
    decision = choose(rows)
    test = generate(world, 3000, s+1)
    for row, model in zip(rows, models, strict=True):
        z = engines.margin(engine, model, test.X)
        row.update(test=loss(z, test.y).mean(), risk=loss(z, test.p).mean())
        if not all(np.isfinite(v) for v in row.values() if not isinstance(v, str)):
            raise ValueError("Nonfinite score")
    if decision != choose(rows):
        raise ValueError("Unstable decision")
    return rows


def interaction(panel):
    delta = []
    for (world, rep), group in itertools.groupby(panel, key=lambda x: (x["world"], x["rep"])):
        cells = {(r["size"], r["profile"]): r for r in group}
        diff = dict(world=world, rep=rep)
        for k in ("C_test", "C_risk", "Cpi_test", "residual_test", "random_test"):
            diff[k] = (cells[300, "free"][k] - cells[300, "bounded"][k]
                       - cells[3000, "free"][k] + cells[3000, "bounded"][k])
        delta.append(diff)
    return delta


def summarize(panel):
    groups = {f"{p}_{n}": aggregate([r for r in panel if (r["profile"], r["size"]) == (p, n)],
                                    23001)
              for p, n in itertools.product(PROFILES, SIZES)}
    delta = interaction(panel)
    out = {k: estimate(delta, k, 23001) for k in delta[0] if k.endswith(("_risk", "_test"))}
    return dict(primary=out["C_test"], interaction=out, groups=groups)


if __name__ == "__main__":
    execute(23, design(23, 24, list(itertools.product(["lightgbm"], PROFILES, SIZES))),
            16, simulate, compare, summarize, ["validation_choice", "growth_choice"],
            parser().parse_args())
