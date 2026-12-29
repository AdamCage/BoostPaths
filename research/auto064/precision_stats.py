"""Separate variability across tasks from Monte Carlo error conditional on fixed tables."""

import argparse

import numpy as np
import pandas as pd
from analysis64 import SPLIT, D, audit, compare, pair_table, save, stop
from scipy.stats import t

RIVALS = ["Gate", "CatPath", "GateFull", "CatFull"]
BLOCKS = {"further": 0, "third": 0, "precision1": 1, "precision2": 2}
SAMPLES = {
    "initial": (0,),
    "block1": (1,),
    "block2": (2,),
    "new12": (1, 2),
    "all18": (0, 1, 2),
}


def estimate(df, level):
    x = df.groupby("task").loss_x.mean()
    y = df.groupby("task").loss_y.mean()
    obs = df.assign(delta=df.loss_x - df.loss_y).groupby("task").delta
    sizes = obs.size()
    # With one complete pair on a task no within-task variance is estimable.
    # Keep the task in its mean. Do not silently drop it from Monte Carlo error.
    if sizes.min() < 2:
        result = compare(x, y, level)
        result.update(
            mc_lo=np.nan,
            mc_hi=np.nan,
            mc_df=np.nan,
            mc_se=np.nan,
            min_reps=sizes.min(),
            max_reps=sizes.max(),
            split_fraction=np.nan,
            relative_pct=100 * (1 - x.mean() / y.mean()),
        )
        return result
    v = obs.var() / sizes
    dfree = v.sum() ** 2 / ((v * v) / (sizes - 1)).sum()
    se = np.sqrt(v.sum()) / len(v)
    radius = t.ppf(0.5 + level / 2, dfree) * se
    result = compare(x, y, level)
    result.update(
        mc_lo=result["estimate"] - radius,
        mc_hi=result["estimate"] + radius,
        mc_df=dfree,
        mc_se=se,
        min_reps=sizes.min(),
        max_reps=sizes.max(),
        split_fraction=v.mean() / (x - y).var(),
        relative_pct=100 * (1 - x.mean() / y.mean()),
    )
    return result


def data():
    pieces = []
    for group, block in BLOCKS.items():
        d = pd.read_csv(D / (group + "_curve.csv.gz"))
        audit(d, {"further": 144, "third": 168}.get(group, 312), "PrefixPair", RIVALS)
        assert set(d.panel) == {group}
        pieces.append(d.assign(repeat=d.repeat + block * 6))
    z = pd.concat(pieces, ignore_index=True)
    split = z.drop_duplicates(SPLIT)
    assert split.task.nunique() == 26
    assert split.groupby(["task", "B"]).size().eq(18).all()
    for col in ("train_hash", "test_hash", "seed"):
        assert not split.duplicated(["task", "B", col]).any()
    # A rare-class constant has no folds, so all such rows share the empty digest.
    assert not split[split.fallback == 0].duplicated(["task", "B", "fold_hash"]).any()
    return z


def summarize(z):
    raw = []
    frames = {k: stop(z, k) for k in ("cpu1000", "cpu500", "query1000")}
    for rule, scope, other, p in pair_table(z, frames, "PrefixPair", RIVALS):
        if scope == "complete":
            continue
        for b in (0, 64, 128):
            q = p if not b else p.loc[p.B == b]
            q = q[q.groupby(["task", "repeat"]).B.transform("size") == (1 if b else 2)]
            avg = q.groupby(["task", "repeat"], as_index=False)[
                ["loss_x", "loss_y", "fit_ns_x", "fit_ns_y"]
            ].mean()
            for group, blocks in SAMPLES.items():
                sample = avg.loc[(avg.repeat // 6).isin(blocks)]
                level = (
                    0.975
                    if rule == "cpu1000"
                    and scope == "normal"
                    and not b
                    and other in ("Gate", "CatPath")
                    else 0.95
                )
                if scope == "normal":
                    assert len(sample) == 26 * len(blocks) * 6
                raw.append(
                    dict(
                        group=group,
                        rule=rule,
                        scope=scope,
                        other=other,
                        B=b,
                        pairs=len(sample),
                        cpu_x_ms=sample.fit_ns_x.mean() / 1e6,
                        cpu_y_ms=sample.fit_ns_y.mean() / 1e6,
                        **estimate(sample, level),
                    )
                )
    result = pd.DataFrame(raw)
    old = pd.read_csv(D / "pooled.csv")
    match = result[result.group == "initial"].merge(
        old[(old.panel == "transfer") & (old["slice"] == "all")],
        on=["rule", "scope", "B", "other"],
        validate="one_to_one",
    )
    assert len(match) == len(result[result.group == "initial"])
    for col in ["estimate", "lo", "hi", "target_mean", "other_mean"]:
        np.testing.assert_allclose(
            match[col + "_x"], match[col + "_y"], atol=1e-12, rtol=0
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    save("precision_summary", summarize(data()), args.check)
