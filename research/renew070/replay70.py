"""Complete prediction replay and alternatives on exactly the Pursuit seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import budget70 as budget
import numpy as np
import pandas as pd
from analysis70 import HERE, SPLIT, compare, load, output, stop
from pilot69 import loss
from scipy.special import expit

from boostpaths.pursuit_search import Projections, nominate

OTHERS = ["Off", "Force", "Smooth", "Binary"]


def oracle(y, a, b):
    """Hindsight diagnostic. Never returned to the learning procedure."""
    delta = b - a

    def derivative(w):
        return delta @ (expit(a + w * delta) - y)

    if derivative(0) >= 0:
        w = 0.0
    elif derivative(1) <= 0:
        w = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if derivative(mid) < 0:
                lo = mid
            else:
                hi = mid
        w = (lo + hi) / 2
        assert abs(derivative(w)) / len(a) < 1.0e-11
    best = loss(y, a + w * delta)
    assert best <= min(loss(y, a), loss(y, b)) + 1.0e-12
    return best, w


def alternatives(model, x, y, test):
    base = model.base_margin(test)
    pairs = model.pairs_ if model.replay_ else nominate(x, y, int(model.seed) + 24576)
    expert = model.target_ if model.replay_ else Projections.fit(x, y, pairs)
    if expert is None:
        return [base] * 4
    pred = expert.margin(test)
    delta = pred - base
    return [
        base,
        base + delta,
        base + model.vote_.weight("plain") * delta,
        base + delta if model.replay_ else base,
    ]


def replay(item):
    tag, (meta, (x, y, test, yt, first, seed)), table = item
    for k, v in meta.items():
        assert table[k].eq(v).all(), k
    init = np.full(len(test), budget.baseline(y))
    limit = budget.old.ceiling(x.shape[1])
    checked = common = kept = active = 0
    max_error = 0.0
    worst = 0.0
    alt = {name: np.zeros(len(test)) for name in OTHERS}
    refs = {}
    final = init
    ready = {}
    for name in budget.METHODS:
        prefix = np.zeros(len(test))
        for r in table[table.model == name].sort_values("step").itertuples():
            i = int(r.step)
            if not i:
                z = init
            else:
                s = budget.old.stream_seed(seed, i - 1)
                assert r.member_seed == s
                folds = budget.split(x, y, s, first, i - 1)
                assert (
                    budget.old.digest(
                        np.concatenate(
                            [v + len(y) * k for k, (_, v) in enumerate(folds)]
                        )
                    )
                    == r.block_hash
                )
                model = budget.fit(name, x, y, folds, s)
                assert int(getattr(model, "target_", None) is not None) == r.active
                assert abs(r.weight - getattr(model, "target_weight_", 0)) < 1.0e-12
                if name == "Pursuit":
                    assert len(model.pairs_) == r.pairs
                    assert abs(model.vote_.score - r.score) < 1.0e-10
                    assert abs(model.vote_.radius - r.radius) < 1.0e-10
                prefix += model.decision_function(test)
                z = prefix / i
                if name == "Pursuit" and r.fit_ns <= limit:
                    assert i == kept + 1
                    kept = i
                    active += int(model.replay_)
                    final = z
                    for k, v in zip(
                        OTHERS, alternatives(model, x, y, test), strict=True
                    ):
                        alt[k] += v
                        if k in ("Off", "Force"):
                            refs[k, i] = alt[k] / i
                if (name, i) in refs:
                    max_error = max(max_error, np.abs(z - refs[name, i]).max())
                    assert max_error < 1.0e-11
                    common += 1
            assert budget.old.digest(z) == r.digest, (meta, name, i)
            if r.fit_ns <= limit:
                ready[name] = z
            computed = (
                {"loss": loss(yt, z)}
                if tag == "laws"
                else budget.old.ss.study.metrics(yt, z)
            )
            for k, val in computed.items():
                target = getattr(r, k)
                if np.isnan(val):
                    assert np.isnan(target)
                else:
                    worst = max(worst, abs(target - val))
                    assert worst < 1.0e-10
            checked += 1
    assert checked == len(table)
    record = {k: meta[k] for k in SPLIT}
    record.update(
        points=checked,
        common=common,
        worst=worst,
        logit_error=max_error,
        members=kept,
        active=active,
        digest=budget.old.digest(final),
        Pursuit=loss(yt, final),
    )
    for k, v in alt.items():
        alt[k] = v / kept if kept else init
        record[k] = loss(yt, alt[k])
    record["Oracle"], record["ideal_weight"] = oracle(yt, alt["Off"], alt["Force"])
    for method in ("Pursuit", "Gate", "CatWide"):
        z = ready[method]
        direction = z - init
        score = (expit(z) - yt) @ direction / len(yt)
        best, w = oracle(yt, init, init + 2 * direction)
        record[method + "_original"] = loss(yt, z)
        record[method + "_deriv"] = score
        record[method + "_min"] = best
        record[method + "_at"] = 2 * w
        for u, k in [(0.8, "_lower"), (1.2, "_higher")]:
            record[method + k] = loss(yt, init + u * direction)
    return record


def audit(tag, workers, check):
    z, _, cap = load(tag)
    kept = stop(z, "cpu", cap)
    retained = kept[kept.model == "Pursuit"].set_index(SPLIT)
    name = tag + "_replay"
    if check:
        df = pd.read_csv(HERE / (name + ".csv"))
    else:
        groups = {k: g for k, g in z.groupby(SPLIT)}
        jobs = budget.cases(tag)
        work = ((tag, j, groups[budget.key(j[0])]) for j in jobs)
        rows = []
        with ProcessPoolExecutor(workers, initializer=budget.warm) as pool:
            for i, rec in enumerate(pool.map(replay, work), 1):
                rows.append(rec)
                if i % 80 == 0:
                    print(tag, i, flush=True)
        df = pd.DataFrame(rows)
        output(df, name, (HERE / (name + ".csv")).exists())
    f = df.set_index(SPLIT).reindex(retained.index)
    assert len(df) == len(f) == len(retained)
    assert f.digest.eq(retained.digest).all() and f.members.eq(retained.step).all()
    np.testing.assert_allclose(f.Pursuit, retained.loss, rtol=0, atol=1.0e-12)
    assert int(df.points.sum()) == len(z) and df.worst.max() < 1.0e-10
    assert df.active.between(0, df.members).all() and df.logit_error.max() < 1.0e-11
    assert df.ideal_weight.between(0, 1).all()
    assert df.Oracle.le(df[["Off", "Force"]].min(axis=1) + 1.0e-12).all()
    print(
        tag,
        "points",
        len(z),
        "common",
        df.common.sum(),
        "max error",
        df.worst.max(),
        df.logit_error.max(),
        flush=True,
    )
    data = []
    for group, g in [("all", df), *df.groupby("panel")]:
        for b in (0, 64, 128):
            h = g if not b else g[g.B == b]
            q = h.groupby("task")[["Pursuit", *OTHERS, "Oracle"]].mean()
            for a, c in [
                *(("Pursuit", k) for k in OTHERS),
                ("Binary", "Off"),
                ("Force", "Off"),
                ("Oracle", "Off"),
            ]:
                data.append(
                    {
                        "group": group,
                        "B": b,
                        "left": a,
                        "right": c,
                        **compare(q[a], q[c]),
                    }
                )
    output(pd.DataFrame(data), tag + "_fixed", check)
    slopes = []
    for method in ("Pursuit", "Gate", "CatWide"):
        cols = [
            method + k
            for k in ("_original", "_lower", "_higher", "_min", "_deriv", "_at")
        ]
        compare_to = kept[kept.model == method].set_index(SPLIT).reindex(f.index)
        np.testing.assert_allclose(f[cols[0]], compare_to.loss, rtol=0, atol=1.0e-12)
        assert f[cols[3]].le(f[cols[:3]].min(axis=1) + 1.0e-12).all()
        assert f[cols[-1]].between(0, 2).all()
        for group, g in [("all", df), *df.groupby("panel")]:
            q = g.groupby("task")[cols].mean()
            for col in cols[1:4]:
                slopes.append(
                    {
                        "group": group,
                        "method": method,
                        "change": col.split("_")[-1],
                        "derivative": q[cols[4]].mean(),
                        "ideal_scale": q[cols[5]].mean(),
                        **compare(q[col], q[cols[0]]),
                    }
                )
    output(pd.DataFrame(slopes), tag + "_slopes", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=["transfer", "laws"])
    cli.add_argument("--workers", type=int, default=20)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    audit(args.tag, args.workers, args.check)
