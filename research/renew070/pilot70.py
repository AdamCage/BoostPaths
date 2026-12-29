"""Paired one-fit search on 67 development tasks, not a budget comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import data66
import numpy as np
import pandas as pd
from pilot69 import loss
from threadpoolctl import threadpool_limits

from boostpaths.blendpair import BlendPairBoost
from boostpaths.decisionpair import baseline
from boostpaths.pursuit_base import BASES, Basis, aggregate
from boostpaths.pursuit_search import RULES, Projections, Vote, assess, nominate
from boostpaths.pursuitpair import heldout

HERE = Path(__file__).resolve().parent


def one(j):
    _panel, task, rep, b = j[:4]
    x, y, test, yt, folds, seed = data66.unpack(j)
    init = baseline(y)
    if folds:
        cv, expert, _proposals = heldout(x, y, folds, seed)
        matrix = Basis.fit(x, y, seed + 24576).matrix(test)
        pairs = nominate(x, y, seed + 24576)
        alt = Projections.fit(x, y, pairs)
        if alt is not None:
            pred = alt.margin(test)
    else:
        pairs = ()
    rows = []
    for base in BASES:
        if folds:
            a, c = aggregate(y, cv, base)
            start = matrix @ a + c
            vote = assess(y, cv @ a + c, expert + init)
        else:
            start = np.full(len(test), init)
            vote = Vote(0.0, 0.0, 0.0)
        if base == "classic" and rep == 0:
            anchor = BlendPairBoost(seed=seed, policy="off").fit(x, y, folds=folds)
            np.testing.assert_allclose(
                start, anchor.decision_function(test), rtol=0, atol=1e-12
            )
        for rule in RULES:
            w = vote.weight(rule) if pairs else 0.0
            ll = loss(yt, start + w * (pred - start) if w else start)
            rows.append(
                (
                    task,
                    rep,
                    b,
                    base,
                    rule,
                    seed,
                    int(not folds),
                    len(pairs),
                    vote.score,
                    vote.radius,
                    w,
                    ll,
                )
            )
    return rows


def frame(items):
    return pd.DataFrame(
        [row for block in items for row in block],
        columns=[
            "task",
            "repeat",
            "B",
            "base",
            "rule",
            "seed",
            "fallback",
            "pairs",
            "score",
            "radius",
            "weight",
            "loss",
        ],
    )


def write(df, name, check):
    path = HERE / (name + ".csv")
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            df,
            check_dtype=False,
            check_exact=False,
            atol=1e-11,
            rtol=1e-11,
        )
    else:
        df.to_csv(path, index=False, float_format="%.17g")
    print(name, len(df), flush=True)


def choose(q):
    base = min(BASES, key=lambda a: q.loc[a, "off", 0])
    cand = []
    for rule in RULES[:4]:
        worst = max(q.loc[base, rule, b] - q.loc[base, "off", b] for b in (64, 128))
        cand.append((max(0, worst - 0.0005), q.loc[base, rule, 0], rule))
    return base, min(cand)[-1]


def select(df, check):
    assert not df.duplicated(["task", "repeat", "B", "base", "rule"]).any()
    assert len(df) == 67 * 8 * len(BASES) * len(RULES)
    assert df.task.nunique() == 67 and df.groupby("task").size().nunique() == 1
    assert df.weight.between(0, 1).all()
    assert np.isfinite(df.loss).all()
    by_task = df.groupby(["task", "base", "rule", "B"]).loss.mean().unstack()
    by_task[0] = by_task.mean(axis=1)
    means = by_task.groupby(["base", "rule"]).mean()
    q = means.stack()
    base, rule = choose(q)
    rows = []
    for (a, k), r in means.iterrows():
        h = df[(df.base == a) & (df.rule == k)]
        rows.append(
            {
                "base": a,
                "rule": k,
                "active": int((h.weight > 0).sum()),
                "mean_weight": h.weight.mean(),
                "loss": r[0],
                "change": r[0] - means.loc[(a, "off"), 0],
                "d64": r[64] - means.loc[(a, "off"), 64],
                "d128": r[128] - means.loc[(a, "off"), 128],
                "selected": (a, k) == (base, rule),
            }
        )
    result = pd.DataFrame(rows)
    write(result, "pilot_selection", check)
    print(result.round(6).to_string(index=False), flush=True)
    leaves = []
    for t, part in by_task.groupby(level=0):
        dropped = (67 * means - part.droplevel("task")) / 66
        a, k = choose(dropped.stack())
        leaves.append((t, a, k))
    out = pd.DataFrame(leaves, columns=["exclude", "base", "rule"])
    write(out, "pilot_exclude", check)
    print(out.groupby(["base", "rule"]).size())


def warm():
    global _threads
    _threads = threadpool_limits(limits=1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    args = cli.parse_args()
    if args.check and not args.rebuild:
        df = pd.read_csv(HERE / "pilot_rows.csv")
    else:
        with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
            batches = []
            for n, results in enumerate(
                pool.map(one, data66.jobs("pilot", 700101, 4)), 1
            ):
                batches.append(results)
                if n % 100 == 0:
                    print(n, flush=True)
        df = frame(batches)
        write(df, "pilot_rows", args.check)
    select(df, args.check)
