"""Aggregate independent method traces at predeclared CPU caps, one unit per task."""

import argparse
import json

import numpy as np
import pandas as pd
from budget70 import HERE, METHODS, old, signature
from version70 import measured

from analysis64 import FIELDS, KEY, SPLIT, compare  # isort: skip
from analysis66 import aggregates, costs, stop  # isort: skip

__all__ = ["HERE", "KEY", "SPLIT", "compare", "load", "output", "run", "stop"]


def load(tag):
    methods = METHODS
    run = json.loads((HERE / (tag + "_run.json")).read_text(encoding="utf-8"))
    assert run["methods"] == list(methods) and run["signature"] in (
        signature(),
        measured(),
    )
    assert run["tag"] == tag
    z = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
    assert set(z.model) == set(methods)
    assert len(z) == run["points"] and len(z.groupby(SPLIT)) == run["jobs"]
    assert not z.duplicated(KEY + ["step"]).any()
    assert z.groupby(SPLIT).model.nunique().eq(len(methods)).all()
    assert (
        z.groupby([*SPLIT, "step"])[["member_seed", "block_hash"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    first = z.drop_duplicates(SPLIT)
    assert np.isfinite(z.loss).all()
    if tag == "transfer":
        assert z.groupby(SPLIT)[FIELDS].nunique().eq(1).all().all()
        assert z.groupby(["task", "repeat"]).test_hash.nunique().eq(1).all()
        assert first.groupby("task").size().eq(8).all() and len(first) == 784
        assert not first.duplicated(["task", "B", "train_hash"]).any()
        assert np.isfinite(z.brier).all()
        assert z.groupby("task").data_hash.nunique().eq(1).all()
        assert z.data_hash.nunique() == z.task.nunique()
    else:
        assert len(first) == 240 and first.groupby("task").size().eq(20).all()
        assert z.groupby(SPLIT).data_hash.nunique().eq(1).all()
    assert z.step.eq(z.groupby(KEY).cumcount()).all()
    assert (
        z.groupby(KEY)[["fit_ns", "pred_ns", "wall_ns", "query_ns"]]
        .diff()
        .fillna(0.0)
        .ge(0.0)
        .all()
        .all()
    )
    assert z.loc[z.fallback == 1, "step"].eq(0).all()
    assert z.query("step==0").groupby(SPLIT).digest.nunique().eq(1).all()
    for r in (
        z[z.step > 0].drop_duplicates(["seed", "step", "member_seed"]).itertuples()
    ):
        assert r.member_seed == old.stream_seed(r.seed, r.step - 1)
    cap = (1 + 2 * z.p.gt(64).astype(int)) * 10**9
    ends = z[z.fallback == 0].groupby(KEY).tail(1)
    assert ends.fit_ns.ge(cap.loc[ends.index]).all()
    prefix = z.drop(ends.index)
    assert prefix.fit_ns.lt(cap.loc[prefix.index]).all()
    assert z.active.eq(z.weight > 0).all()
    assert z.replays.eq(z.groupby(KEY).active.cumsum()).all()
    a = z[z.model == "Pursuit"]
    w = np.clip((a.score - np.sqrt(a.radius)) / (a.radius + 4), 0, 1)
    np.testing.assert_allclose(a.weight, w * (a.pairs > 0), atol=1.0e-12, rtol=1.0e-12)
    assert a.pairs.between(0, 8).all()
    assert z.loc[z.model.isin(["Off", "Gate", "CatWide"]), "active"].eq(0).all()
    assert z.loc[z.model == "Force", "weight"].isin([0, 1]).all()
    return z, methods, cap


def output(df, name, check):
    path = HERE / (name + ".csv")
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            df,
            check_dtype=False,
            check_exact=False,
            atol=2e-10,
            rtol=2e-10,
        )
    else:
        df.to_csv(path, index=False, float_format="%.16g")
    print(name, len(df), flush=True)


def simulated(z, cap, check):
    f = stop(z, "cpu", cap)
    output(f.reset_index(drop=True), "laws_kept", check)
    rows = []
    for law, g in [("all", f), *f.groupby("panel")]:
        for b, h in [(0, g), *g.groupby("B")]:
            table = h.groupby(["task", "model"]).loss.mean().unstack()
            assert len(table) == 12
            for other in METHODS[1:]:
                rows.append(
                    {
                        "law": law,
                        "B": b,
                        "other": other,
                        **compare(table.Pursuit, table[other]),
                    }
                )
    output(pd.DataFrame(rows), "laws_summary", check)


def run(tag, check):
    z, methods, cap = load(tag)
    if tag == "laws":
        return simulated(z, cap, check)
    results, detail, resource = [], [], []
    for rule in ["cpu", "half", "query", "first", "second"]:
        f = stop(z, rule, cap)
        resource.extend(costs(f, rule))
        for summary, per in aggregates(z, rule, f, methods, tag):
            results.append(summary)
            detail.extend(per)
    for name, obj in [("effects", results), ("tasks", detail), ("costs", resource)]:
        output(pd.DataFrame(obj), tag + "_" + name, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.tag, args.check)
