"""Aggregate independent method traces at predeclared CPU caps, one unit per task."""

import argparse
import json

import numpy as np
import pandas as pd
import version69
from budget69 import HERE, profile, signature, stream_seed

from analysis64 import FIELDS, KEY, SPLIT, compare  # isort: skip
from analysis66 import aggregates, costs, stop  # isort: skip

__all__ = ["HERE", "KEY", "SPLIT", "compare", "load", "output", "run", "stop"]


def load(tag):
    methods, _, _, reps = profile(tag)
    run = json.loads((HERE / (tag + "_run.json")).read_text(encoding="utf-8"))
    version69.verify()
    assert run["methods"] == list(methods) and run["signature"] in (
        version69.INITIAL,
        signature(tag),
    )
    z = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
    assert set(z.model) == set(methods)
    assert len(z) == run["points"] and len(z.groupby(SPLIT)) == run["jobs"]
    assert not z.duplicated(KEY + ["step"]).any()
    assert z.groupby(SPLIT)[FIELDS].nunique().eq(1).all().all()
    assert z.groupby(SPLIT).model.nunique().eq(len(methods)).all()
    assert z.groupby(["task", "repeat"]).test_hash.nunique().eq(1).all()
    first = z.drop_duplicates(SPLIT)
    assert first.groupby("task").size().eq(2 * reps).all()
    assert not first.duplicated(["task", "B", "train_hash"]).any()
    assert np.isfinite(z[["loss", "brier"]]).all().all()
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
        assert r.member_seed == stream_seed(r.seed, r.step - 1)
    cap = (1 + 2 * z.p.gt(64).astype(int)) * 10**9
    assert z.groupby("task").data_hash.nunique().eq(1).all()
    assert z.data_hash.nunique() == z.task.nunique()
    ends = z[z.fallback == 0].groupby(KEY).tail(1)
    assert ends.fit_ns.ge(cap.loc[ends.index]).all()
    prefix = z.drop(ends.index)
    assert prefix.fit_ns.lt(cap.loc[prefix.index]).all()
    signal = z[z.model == "Blend"]
    assert signal.approved.le(signal.nominees).all() and signal.nominees.le(24).all()
    assert signal.repeat_count.le(signal.permits).all()
    assert signal.loc[signal.active == 0, "repeat_count"].eq(0).all()
    assert signal.loc[signal.approved == 0, "repeat_count"].eq(0).all()
    assert signal.active.eq(signal.main.gt(0) | signal.interaction.gt(0)).all()
    assert signal.targeted.le(signal.approved).all()
    assert z[~z.model.isin(["Probe", "Smooth", "Force", "Blend"])].targeted.eq(0).all()
    for model in ["Probe", "Smooth", "Force"]:
        a = z[z.model == model]
        assert a.replays.eq(a.targeted.groupby([a[k] for k in KEY]).cumsum()).all()
        w = (
            np.clip(
                (a.S - (np.sqrt(a.V) if model == "Probe" else 0)) / (a.V + 4.0),
                0.0,
                1.0,
            )
            if model != "Force"
            else 1.0
        )
        np.testing.assert_allclose(
            a.weight, w * a.candidate, atol=1.0e-12, rtol=1.0e-12
        )
        assert a.targeted.eq(a.weight > 0).all()
        assert a.support.between(0, 3).all()
    assert z[z.model.isin(["Fresh", "Off"])].repeat_count.eq(0).all()
    for model in ["Blend", "Always"]:
        a = z[z.model == model]
        assert a.replays.eq(
            a.repeat_count.gt(0).groupby([a[k] for k in KEY]).cumsum()
        ).all()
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


def run(tag, check):
    z, methods, cap = load(tag)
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
