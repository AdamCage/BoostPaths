"""What can an exact list of the true interacting coordinates buy?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import budget70 as budget
import laws70
import numpy as np
import pandas as pd
from analysis70 import HERE, SPLIT, load, output
from pilot69 import loss

from boostpaths.pursuit_search import Projections, nominate


def one(item):
    (task, law, r, b, x, y, test, yt, _, seed), indices, steps = item
    actual = tuple(
        tuple(sorted(int(j) for j in indices[i : i + 2]))
        for i in range(0, 2 if law == "smooth" else 6, 2)
    )
    hits = []
    for i, step in enumerate(steps, 1):
        assert i == step.step and step.member_seed == budget.old.stream_seed(
            seed, i - 1
        )
        predicted = nominate(x, y, step.member_seed + 24576)
        assert not step.active or len(predicted) == step.pairs
        hits.append((len(set(predicted) & set(actual)), int(step.active)))
    correct, active = np.array(hits).T
    pooled = Projections.fit(x, y, actual).margin(test)
    z0 = budget.baseline(y)
    additive = z0 + sum(
        Projections.fit(x, y, [pair]).margin(test) - z0 for pair in actual
    )
    if law == "smooth":
        np.testing.assert_allclose(additive, pooled, atol=1.0e-12)
    return {
        "panel": law,
        "task": task,
        "repeat": r,
        "B": b,
        "members": len(hits),
        "active": active.sum(),
        "any": (correct > 0).sum(),
        "all": (correct == len(actual)).sum(),
        "joint": ((correct > 0) & (active == 1)).sum(),
        "found": correct.sum(),
        "any_member": int(correct.max() > 0),
        "truth_size": len(actual),
        "pooled": loss(yt, pooled),
        "additive": loss(yt, additive),
        "known": loss(yt, np.log(yt) - np.log1p(-yt)),
    }


def run(workers, check, extract):
    if extract or not check:
        z, _, cap = load("laws")
        steps = z[z.model.eq("Pursuit") & z.step.gt(0) & z.fit_ns.le(cap)]
        rows = {
            k: [SimpleNamespace(**v) for v in g.to_dict("records")]
            for k, g in steps.groupby(SPLIT)
        }
        ix = {
            name + str(p): laws70._design(i, p)[1]
            for i, name in enumerate(laws70.REGIMES)
            for p in laws70.WIDTHS
        }
        jobs = [
            (j, ix[j[0]], rows[(j[1], j[0], j[2], j[3])])
            for j in laws70.cases()
            if j[1] in ("smooth", "multi")
        ]
        with ProcessPoolExecutor(workers) as pool:
            df = pd.DataFrame(pool.map(one, jobs))
        output(df, "recovery_rows", check)
    else:
        df = pd.read_csv(HERE / "recovery_rows.csv")
    assert len(df) == 96
    if not (HERE / "laws_replay.csv").exists():
        print("Exact nominations ready. Summary requires the complete replay.")
        return
    replay = pd.read_csv(HERE / "laws_replay.csv")
    f = df.merge(replay, on=[*SPLIT, "active", "members"], validate="one_to_one")
    assert len(f) == 96
    summary = []
    for law, g in f.groupby("panel"):
        for b, h in [(0, g), *g.groupby("B")]:
            assert h.groupby("task").size().nunique() == 1
            q = h.groupby("task")[
                ["Pursuit", "Off", "Force", "pooled", "additive", "known"]
            ].mean()
            assert len(q) == 12
            counts = ["members", "active", "any", "all", "joint", "found", "any_member"]
            summary.append(
                {
                    "law": law,
                    "B": b,
                    "splits": len(h),
                    **h[counts].sum().to_dict(),
                    **q.mean().to_dict(),
                }
            )
    output(pd.DataFrame(summary), "recovery_summary", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--extract", action="store_true")
    args = cli.parse_args()
    run(args.workers, args.check, args.extract)
