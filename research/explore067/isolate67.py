"""Joint effect of the full refit's spare-slot rule and the targeted step."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from analysis67 import HERE, SPLIT, compare, load, output
from budget67 import digest, jobs, profile, ss
from threadpoolctl import threadpool_limits

from boostpaths.blendpair import BlendPairBoost

POLICIES = ["auto", "final_fresh", "final_always", "local"]


def one(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    row = {k: meta[k] for k in SPLIT + ["fallback", "seed"]}
    models = [
        BlendPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
        for policy in POLICIES
    ]
    target = models[0]
    for model in models:
        np.testing.assert_array_equal(model.coef_, target.coef_)
        assert model.rho_ == target.rho_
        assert model.simple_weight_ == target.simple_weight_
        np.testing.assert_array_equal(model.linear_weights_, target.linear_weights_)
    z = [m.decision_function(test) for m in models]
    signal, correction, simple, target_step = target.predict_components(test).T
    linear = signal + correction
    guard = linear + target.simple_weight_ * (simple - linear)
    np.testing.assert_allclose(
        z[0], guard + (1 - target.simple_weight_) * target_step, rtol=0.0, atol=1e-12
    )
    row.update(
        signal=ss.study.metrics(yt, signal)["loss"],
        linear=ss.study.metrics(yt, linear)["loss"],
        guard=ss.study.metrics(yt, guard)["loss"],
    )
    if not target.replay_ and not target.target_weight_:
        np.testing.assert_array_equal(z[0], z[1])
    row.update(
        digest=digest(z[0]),
        approved=len(target.approved_),
        active=int(target.active_),
        extra=target.repeat_count_,
        targeted=int(target.target_weight_ > 0),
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
    signal = z[z.model.eq("Signal") & ((z.step == 1) | z.fallback.eq(1))].set_index(
        SPLIT
    )
    np.testing.assert_allclose(
        d.set_index(SPLIT).reindex(signal.index).signal,
        signal.loss,
        rtol=0.0,
        atol=1e-12,
    )
    points = z[z.model.eq("Blend") & ((z.step == 1) | z.fallback.eq(1))].set_index(
        SPLIT
    )
    f = d.set_index(SPLIT).reindex(points.index)
    assert len(d) == len(points) and f.digest.eq(points.digest).all()
    for col, name in [
        ("active", "active"),
        ("extra", "repeat_count"),
        ("seed", "seed"),
        ("targeted", "targeted"),
        ("approved", "approved"),
    ]:
        assert f[col].eq(points[name]).all()
    np.testing.assert_allclose(f.auto, points.loss, rtol=0, atol=1e-12)
    out, parts = [], []
    for b in (0, 64, 128):
        take = d if not b else d[d.B == b]
        scores = take.groupby("task")[POLICIES].mean()
        subset = take.groupby("task")[["signal", "linear", "guard", "auto"]].mean()
        for a, b0 in [
            ("linear", "signal"),
            ("guard", "linear"),
            ("auto", "guard"),
            ("auto", "signal"),
        ]:
            parts.append(
                {"B": b, "left": a, "right": b0, **compare(subset[a], subset[b0])}
            )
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
                    "n_targeted": take.targeted.sum(),
                    "n_changed": take.different.sum(),
                    **compare(scores.auto, scores[other]),
                }
            )
    output(pd.DataFrame(out), tag + "_isolated", check)
    output(pd.DataFrame(parts), tag + "_steps", check)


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
