"""Audit CPU traces and derive contrasts at common and stricter paired budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

D = Path(__file__).resolve().parent
SPLIT = ["panel", "task", "repeat", "B"]
KEY = SPLIT + ["model"]
FIELDS = [
    "seed",
    "train_hash",
    "test_hash",
    "fold_hash",
    "p",
    "positives",
    "test_count",
    "fallback",
]
RIVALS = ["Gate", "GateFull", "CatFast", "CatFull"]
COSTS = {
    "cpu500": 500_000_000,
    "cpu750": 750_000_000,
    "cpu1000": 1_000_000_000,
    "query1000": 1_000_000_000,
}
METRICS = ["loss", "brier", "auc"]


def save(name, f, check):
    path = D / (name + ".csv")
    f = f.reset_index(drop=True)
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path, dtype={"best": str, "worst": str}),
            f,
            check_dtype=False,
            check_exact=False,
            atol=1.0e-10,
            rtol=1.0e-10,
        )
    else:
        f.to_csv(path, index=False, float_format="%.15g")
    print(name, len(f), flush=True)


def audit(z, expected, target="AutoPair", rivals=RIVALS):
    assert set(z.model) == set(rivals + [target])
    assert not z.duplicated(KEY + ["step"]).any()
    assert z.groupby(SPLIT)[FIELDS].nunique().eq(1).all().all()
    assert z.groupby(SPLIT).model.nunique().eq(5).all()
    assert z.groupby(["panel", "task", "repeat"]).test_hash.nunique().eq(1).all()
    assert z.groupby(["panel", "task", "repeat"]).B.nunique().eq(2).all()
    single = z.drop_duplicates(SPLIT)
    assert single.groupby(["panel", "task", "B"]).size().eq(6).all()
    assert not single.duplicated(["panel", "task", "B", "train_hash"]).any()
    assert len(single) == expected
    assert np.isfinite(z[["loss", "brier"]]).all().all()
    assert (z.step == z.groupby(KEY).cumcount()).all()
    assert (
        z.groupby(KEY)[["fit_ns", "wall_ns", "pred_ns", "query_ns"]]
        .diff()
        .fillna(0.0)
        .ge(0.0)
        .all()
        .all()
    )
    assert z[z.fallback == 1].step.eq(0).all()
    end = z[z.fallback == 0].groupby(KEY).tail(1)
    assert end.fit_ns.ge(1_000_000_000).all()
    assert z.query("step==0").groupby(SPLIT).loss.nunique().eq(1).all()
    chosen = z.loc[(z.step > 0) & (z.model == target)]
    assert (
        (chosen.gain > 0.5 * chosen.spread + 1e-10 / chosen.B)
        == chosen.policy.eq("coverage")
    ).all()


def stop(z, rule):
    if rule == "first":
        f = z[(z.step == 1) | (z.fallback == 1)].copy()
    else:
        spend = z.fit_ns + (z.pred_ns if rule == "query1000" else 0)
        f = z.loc[spend <= COSTS[rule]].groupby(KEY).tail(1).copy()
    assert len(f) == z.groupby(KEY).ngroups
    f["timeout"] = (f.step == 0) & (f.fallback == 0)
    return f


def compare(x, y, level=0.95):
    diff = x - y
    assert np.isfinite(diff).all()
    n = len(diff)
    if n == 0:
        raise ValueError("No complete tasks")
    error = t.ppf(0.5 + level / 2, n - 1) * diff.sem() if n > 1 else np.nan
    loo = (diff.sum() - diff) / (n - 1) if n > 1 else diff * np.nan
    return {
        "n": n,
        "level": level,
        "target_mean": x.mean(),
        "other_mean": y.mean(),
        "estimate": diff.mean(),
        "lo": diff.mean() - error,
        "hi": diff.mean() + error,
        "median": diff.median(),
        "wins": int((diff < -1e-12).sum()),
        "ties": int((diff.abs() <= 1.0e-12).sum()),
        "bad": int((diff > 0.01).sum()),
        "best": str(diff.idxmin()),
        "min_delta": diff.min(),
        "worst": str(diff.idxmax()),
        "max_delta": diff.max(),
        "loo_low": loo.min(),
        "loo_high": loo.max(),
    }


def matched(z, ref, target="AutoPair"):
    # The reference threshold depends only on fit time. It never uses test quality.
    x = z[z.model == target].merge(
        ref[SPLIT + ["fit_ns"]].rename(columns={"fit_ns": "cap"}),
        on=SPLIT,
        validate="many_to_one",
    )
    x = x.loc[x.fit_ns <= x.cap].groupby(SPLIT).tail(1).copy()
    x["timeout"] = x.step.eq(0) & x.fallback.eq(0)
    return x


def pair_table(z, frames, target="AutoPair", rivals=RIVALS):
    for rule, full in frames.items():
        for other in rivals:
            ref = full[full.model == other]
            for kind in (
                ["normal", "complete", "strict"]
                if rule == "cpu1000"
                else ["normal", "complete"]
                if rule != "first"
                else ["normal"]
            ):
                left = (
                    matched(z, ref, target)
                    if kind == "strict"
                    else full[full.model == target]
                )
                keys = [*SPLIT, "timeout", "step", "fit_ns", *METRICS]
                p = left[keys].merge(
                    ref[keys], on=SPLIT, suffixes=("_x", "_y"), validate="one_to_one"
                )
                if kind != "normal":
                    p = p[~p.timeout_x & ~p.timeout_y]
                if kind == "strict":
                    assert (p.fit_ns_x <= p.fit_ns_y).all()
                yield rule, kind, other, p


def summarize(z, expected, check, tag):
    second = tag in ("prefix", "further", "third", "precision1", "precision2")
    target = "PrefixPair" if second else "AutoPair"
    rivals = ["Gate", "GateFull", "CatPath", "CatFull"] if second else RIVALS
    primary_panels = ("dev",) if second else ("dev", "external")
    cat = "CatPath" if second else "CatFull"
    audit(z, expected, target, rivals)
    results, task_rows = [], []
    frames = {k: stop(z, k) for k in [*COSTS, "first"]}
    # Include rows with timeouts and deliberate fallbacks in the measured rule.
    costs = []
    for rule, f in frames.items():
        for (panel, n, method), rows in f.groupby(["panel", "B", "model"]):
            s = rows.loc[(rows.fallback == 0) & ~rows.timeout]
            costs.append(
                {
                    "panel": panel,
                    "B": n,
                    "model": method,
                    "rule": rule,
                    "splits": len(rows),
                    "fallbacks": int(rows.fallback.sum()),
                    "missed": int(rows.timeout.sum()),
                    "mean_steps": s.step.mean(),
                    "median_steps": s.step.median(),
                    "median_cpu_ms": s.fit_ns.median() / 1e6,
                    "mean_cpu_ms": s.fit_ns.mean() / 1e6,
                    "median_wall_ms": s.wall_ns.median() / 1e6,
                    "median_query_ms": s.query_ns.median() / 1e6,
                    "rate": s.replays.sum() / s.step.sum()
                    if method == target
                    else np.nan,
                    "loss": rows.loss.mean(),
                    "brier": rows.brier.mean(),
                    "auc": rows.auc.mean(),
                }
            )
    for rule, kind, other, p in pair_table(z, frames, target, rivals):
        for panel, f in p.groupby("panel"):
            for n in (64, 128, 0):
                rows = (
                    f.loc[f.B == n]
                    if n
                    else f[
                        f.task.isin(
                            f.groupby("task").B.nunique().loc[lambda b: b == 2].index
                        )
                    ]
                )
                if rows.empty:
                    continue
                meta = {
                    "panel": panel,
                    "rule": rule,
                    "scope": kind,
                    "other": other,
                    "B": n,
                }
                for metric in (
                    METRICS if rule == "cpu1000" and kind == "normal" else ["loss"]
                ):
                    cols = [metric + "_x", metric + "_y"]
                    raw = rows.groupby(["task", "B"])[cols].mean().dropna()
                    if not n:
                        raw = raw[raw.groupby(level=0).transform("size") == 2]
                    tasks = raw.groupby(level=0).mean()
                    if tasks.empty:
                        continue
                    primary = (
                        panel in primary_panels
                        and rule == "cpu1000"
                        and kind == "normal"
                        and n == 0
                        and metric == "loss"
                        and other in ("Gate", cat)
                    )
                    x, y = tasks[cols[0]], tasks[cols[1]]
                    if metric == "auc":
                        # Same sign convention as loss: negative favors the target.
                        scores = compare(-x, -y)
                        scores.update(target_mean=x.mean(), other_mean=y.mean())
                    else:
                        scores = compare(x, y, 0.975 if primary else 0.95)
                    delta = x - 0.98 * y
                    q = t.ppf(0.5 + scores["level"] / 2, len(delta) - 1)
                    results.append(
                        {
                            **meta,
                            "primary": primary,
                            "metric": metric,
                            "splits": len(rows),
                            **scores,
                            "reduction_pct": 100 * (1 - x.mean() / y.mean())
                            if y.mean() and metric == "loss"
                            else np.nan,
                            "gap02": delta.mean() if metric == "loss" else np.nan,
                            "gap02_hi": delta.mean() + q * delta.sem()
                            if metric == "loss"
                            else np.nan,
                            "cpu_x_ms": rows.fit_ns_x.mean() / 1e6,
                            "cpu_y_ms": rows.fit_ns_y.mean() / 1e6,
                        }
                    )
                    if metric == "loss":
                        task_rows.extend(
                            [
                                {
                                    **meta,
                                    "task": task,
                                    "auto": x[task],
                                    "rival": y[task],
                                    "delta": x[task] - y[task],
                                }
                                for task in tasks.index
                            ]
                        )
    for name, obj in (("costs", costs), ("effects", results), ("tasks", task_rows)):
        save(tag + "_" + name, pd.DataFrame(obj), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--tag", default="cpu")
    args = p.parse_args()
    data = pd.read_csv(D / (args.tag + "_curve.csv.gz"))
    expected = {"cpu": 648, "prefix": 804, "external": 156}.get(
        args.tag, 12 * data.task.nunique()
    )
    summarize(data, expected, args.check, args.tag)
