"""Aggregate independent method traces at predeclared CPU caps, one unit per task."""

import argparse
import json

import numpy as np
import pandas as pd
from budget66 import HERE, profile, signature, stream_seed

from analysis64 import FIELDS, KEY, SPLIT, compare, matched  # isort: skip
from scipy.stats import t


def load(tag):
    methods, _, _, reps = profile(tag)
    run = json.loads((HERE / (tag + "_run.json")).read_text(encoding="utf-8"))
    assert run["methods"] == list(methods) and run["signature"] == signature(tag)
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
    signal = z[z.model == "Signal"]
    assert signal.approved.le(signal.nominees).all() and signal.nominees.le(24).all()
    assert signal.repeat_count.le(signal.permits).all()
    assert signal.loc[signal.active == 0, "repeat_count"].eq(0).all()
    assert signal.loc[signal.approved == 0, "repeat_count"].eq(0).all()
    assert signal.active.eq(signal.main.gt(0) | signal.interaction.gt(0)).all()
    assert z[z.model.isin(["Fresh", "Off"])].repeat_count.eq(0).all()
    for model in ["Signal", "Decision", "Always"]:
        a = z[z.model == model]
        assert a.replays.eq(
            a.repeat_count.gt(0).groupby([a[k] for k in KEY]).cumsum()
        ).all()
    return z, methods, cap


def stop(z, rule, cap):
    if rule == "first":
        take = z[(z.step == 1) | (z.fallback == 1)].copy()
    else:
        spend = z.fit_ns + (z.pred_ns if rule == "query" else 0)
        limit = {"cpu": cap, "half": cap // 2, "query": cap, "second": 10**9}[rule]
        take = z.loc[spend <= limit].groupby(KEY).tail(1).copy()
    assert len(take) == z.groupby(KEY).ngroups
    take["timeout"] = take.step.eq(0) & take.fallback.eq(0)
    return take


def groups(frame):
    yield "all", frame
    if frame.panel.nunique() > 1:
        yield from frame.groupby("panel")
    if frame.p.gt(64).any() and frame.p.le(64).any():
        yield "narrow", frame[frame.p <= 64]
        yield "wide", frame[frame.p > 64]


def costs(z, rule):
    for group, f in groups(z):
        for (b, method), rows in f.groupby(["B", "model"]):
            s = rows.loc[(rows.fallback == 0) & ~rows.timeout]
            yield {
                "panel": group,
                "B": b,
                "model": method,
                "rule": rule,
                "splits": len(rows),
                "fallbacks": rows.fallback.sum(),
                "missed": rows.timeout.sum(),
                "seeds": s.step.mean(),
                "cpu_ms": s.fit_ns.mean() / 1e6,
                "wall_ms": s.wall_ns.mean() / 1e6,
                "query_ms": s.pred_ns.mean() / 1e6,
                "loss": rows.loss.mean(),
                "calls": s.replays.sum(),
                "total_steps": s.step.sum(),
            }


def aggregates(z, rule, frame, methods, tag):
    primary = ("Gate", "CatWide")
    main_group = "all"
    target = methods[0]
    for other in methods[1:]:
        ref = frame[frame.model == other]
        for scope in ("normal", "complete", "strict") if rule == "cpu" else ("normal",):
            left = (
                matched(z, ref, target)
                if scope == "strict"
                else frame[frame.model == target]
            )
            cols = [*SPLIT, "timeout", "step", "fit_ns", "loss", "brier", "auc"]
            pairs = left[[*cols, "p"]].merge(
                ref[cols], on=SPLIT, suffixes=("_x", "_y"), validate="one_to_one"
            )
            if scope != "normal":
                pairs = pairs.loc[~pairs.timeout_x & ~pairs.timeout_y]
            if scope == "strict":
                assert (pairs.fit_ns_x <= pairs.fit_ns_y).all()
            for group, f in groups(pairs):
                for b in (0, 64, 128):
                    obs = (
                        f.loc[f.B == b]
                        if b
                        else f.loc[f.groupby("task").B.transform("nunique") == 2]
                    )
                    if obs.empty:
                        continue
                    for metric in (
                        ("loss", "brier", "auc")
                        if rule == "cpu"
                        and scope == "normal"
                        and not b
                        and group in ("all", main_group)
                        else ("loss",)
                    ):
                        nums = [metric + "_x", metric + "_y"]
                        units = obs.groupby(["task", "B"])[nums].mean().dropna()
                        if not b:
                            units = units[units.groupby(level=0).transform("size") == 2]
                        tasks = units.groupby(level=0).mean()
                        if tasks.empty:
                            continue
                        x, y = tasks[nums[0]], tasks[nums[1]]
                        main = (rule, scope, b, group, metric) == (
                            "cpu",
                            "normal",
                            0,
                            main_group,
                            "loss",
                        ) and other in primary
                        lev = 0.975 if main else 0.95
                        d = (
                            compare(-x, -y, lev)
                            if metric == "auc"
                            else compare(x, y, lev)
                        )
                        d["target_mean"], d["other_mean"] = x.mean(), y.mean()
                        meta = {
                            "target": target,
                            "other": other,
                            "panel": group,
                            "B": b,
                            "rule": rule,
                            "scope": scope,
                            "metric": metric,
                        }
                        if metric == "loss":
                            delta = x - 0.98 * y
                            d.update(
                                pct=100 * (1 - x.mean() / y.mean()),
                                gap_hi=delta.mean()
                                + t.ppf(0.5 + lev / 2, len(delta) - 1) * delta.sem()
                                if len(delta) > 1
                                else np.nan,
                            )
                        yield (
                            dict(
                                **meta,
                                primary=main,
                                splits=len(obs),
                                cpu_x=obs.fit_ns_x.mean() / 1e6,
                                cpu_y=obs.fit_ns_y.mean() / 1e6,
                                **d,
                            ),
                            [
                                dict(
                                    **meta,
                                    task=k,
                                    left=x[k],
                                    right=y[k],
                                    delta=(
                                        y[k] - x[k] if metric == "auc" else x[k] - y[k]
                                    ),
                                )
                                for k in tasks.index
                            ]
                            if group == "all"
                            else [],
                        )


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
