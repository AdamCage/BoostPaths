"""Identify the effect of replacing only the full refit's spare-slot policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from analysis66 import HERE, SPLIT, compare, load, output
from budget66 import digest, jobs, profile, ss
from threadpoolctl import threadpool_limits

from boostpaths.signalpair import SignalPairBoost

POLICIES = ["auto", "final_fresh", "final_always", "local"]


def one(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    row = {k: meta[k] for k in SPLIT + ["fallback", "seed"]}
    models = [
        SignalPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
        for policy in POLICIES
    ]
    target = models[0]
    for model in models:
        np.testing.assert_array_equal(model.coef_, target.coef_)
        assert model.rho_ == target.rho_
    z = [m.decision_function(test) for m in models]
    if not target.replay_:
        np.testing.assert_array_equal(z[0], z[1])
    row.update(
        digest=digest(z[0]),
        approved=len(target.approved_),
        active=int(target.active_),
        extra=target.repeat_count_,
        different=int(not np.array_equal(z[0], z[1])),
    )
    row.update(
        {
            name: ss.study.metrics(yt, logit)["loss"]
            for name, logit in zip(POLICIES, z, strict=True)
        }
    )
    return row


def verify(d, tag, check):
    z, _, _ = load(tag)
    points = z[z.model.eq("Signal") & ((z.step == 1) | z.fallback.eq(1))].set_index(
        SPLIT
    )
    f = d.set_index(SPLIT).reindex(points.index)
    assert len(d) == len(points) and f.digest.eq(points.digest).all()
    for col, name in [
        ("active", "active"),
        ("extra", "repeat_count"),
        ("seed", "seed"),
        ("approved", "approved"),
    ]:
        assert f[col].eq(points[name]).all()
    np.testing.assert_allclose(f.auto, points.loss, rtol=0, atol=1e-12)
    out = []
    for b in (0, 64, 128):
        take = d if not b else d[d.B == b]
        scores = take.groupby("task")[POLICIES].mean()
        for other in POLICIES[1:]:
            out.append(
                {
                    "other": other,
                    "B": b,
                    "splits": len(take),
                    "fallback": take.fallback.sum(),
                    "n_active": take.active.sum(),
                    "n_allowed": take.approved.gt(0).sum(),
                    "n_replayed": take.extra.gt(0).sum(),
                    "n_changed": take.different.sum(),
                    **compare(scores.auto, scores[other]),
                }
            )
    output(pd.DataFrame(out), tag + "_isolated", check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("transfer", "external"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    file = args.tag + "_isolation"
    if args.check:
        data = pd.read_csv(HERE / (file + ".csv"))
    else:
        with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool:
            data = pd.DataFrame(pool.map(one, jobs(*profile(args.tag)[1:])))
        output(data, file, False)
    verify(data, args.tag, args.check)
