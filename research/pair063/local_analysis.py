"""Reproduce the history-level comparisons for the Gate diagnostic in 063."""

import argparse

from study063 import HERE, save, synthetic_jobs

# isort: split
import numpy as np
import pandas as pd
from local_census import KEY
from local_trial import ARMS, jobs
from scipy.stats import t

CELL = ["B", "p", "law"]
COLS = [s + "_" + m for m in ("loss", "match") for s in ("all", "pair", "other")]


def read(name, dim, values, design):
    a = pd.read_csv(HERE / (name + ".csv"))
    assert not a.isna().any().any()
    assert np.isfinite(a.select_dtypes(include=np.number)).all().all()
    assert not a.duplicated([*KEY[:-1], dim]).any()
    assert (a.groupby("repeat").seed.nunique() == 1).all()
    assert a.seed.nunique() == a["repeat"].nunique()
    assert set(a[dim]) == set(values)
    assert set(a[KEY[:-1]].itertuples(index=False, name=None)) == set(design())
    assert len(a) == len(list(design())) * len(values)
    return a


def estimate(x, denominator=None, sparse=False):
    x = np.asarray(x, float)
    n = len(x)
    d = np.ones(n) if denominator is None else np.asarray(denominator, float)
    assert n in (16, 32, 64, 128) and d.sum() > 0
    mean = x.sum() / d.sum()
    influence = (x - mean * d) / d.mean()
    se = influence.std(ddof=1) / np.sqrt(n)
    width = t.ppf(0.975, n - 1) * se
    # A degenerate t-interval for a never-seen event is misleading.
    if sparse:
        width = np.nan
    return {"n": n, "mean": mean, "low": mean - width, "high": mean + width}


def row(cell, panel, group, metric, x, denominator=None, sparse=False):
    return dict(
        **dict(zip(CELL, cell, strict=True)),
        panel=panel,
        group=group,
        metric=metric,
        **estimate(x, denominator, sparse),
    )


def check_windows(g):
    assert (g["count"] == np.where(g.window == "all", 96, 24)).all()
    assert ((g.pair >= 0) & (g.pair <= g.recover) & (g.recover <= g["count"])).all()
    for metric in ("loss", "match"):
        np.testing.assert_allclose(
            g["all_" + metric],
            g["pair_" + metric] + g["other_" + metric],
            rtol=0,
            atol=1e-14,
        )
    a = g.set_index([*KEY, "window"])[["count", "pair", "recover"]]
    middle = (
        a.xs("all", level="window")
        - a.xs("first", level="window")
        - a.xs("last", level="window")
    )
    assert (middle.pair >= 0).all() and (middle.pair <= middle.recover).all()
    assert (middle.recover <= 48).all()


def states(g, panel):
    for cell, frame in g.groupby(CELL):
        windows = {}
        for label, h in frame.groupby("window"):
            w = h.set_index("repeat").sort_index()
            windows[label] = w
            rare = (w.pair > 0).sum() < 5
            for name in COLS:
                yield row(
                    cell,
                    panel,
                    label,
                    name,
                    w[name],
                    sparse=rare and name.startswith("pair_"),
                )
            for name in ("recover", "pair"):
                yield row(
                    cell,
                    panel,
                    label,
                    name,
                    w[name],
                    w["count"],
                    sparse=rare and name == "pair",
                )
            yield row(cell, panel, label, "pair_in_recover", w.pair, w.recover, rare)
        diff = windows["last"][COLS] - windows["first"][COLS]
        for name in COLS:
            few = name.startswith("pair_") and (diff[name] != 0).sum() < 5
            yield row(cell, panel, "last-first", name, diff[name], sparse=few)
    for law, frame in g[(g.B == 128) & (g.window == "all")].groupby("law"):
        if panel != "steps063":
            continue
        h = frame.set_index(["p", "repeat"])
        diff = h.loc[128, COLS] - h.loc[4, COLS]
        for name in COLS:
            yield row((128, 128, law), panel, "p128-p4", name, diff[name])


def reference():
    raw = pd.read_csv(HERE.parent / "gate062" / "local.csv.gz")
    assert (
        len(raw) == 49152
        and not raw.duplicated(["shape", "theta", "rep", "path", "tree"]).any()
    )
    raw["law"] = np.where(
        raw["shape"] == "sign",
        np.where(raw.theta == 0, "step", "xor"),
        np.where(raw.theta == 0, "linear", "switch"),
    )
    raw["repeat"] = raw.rep
    raw["B"], raw["p"] = 128, 12
    raw["count"] = 1
    raw["recover"] = (raw.gate_depth > raw.early_depth).astype(int)
    raw["pair"] = raw.recover * raw.gate_pair
    raw["all_loss"] = raw.gate_risk - raw.early_risk
    raw["all_match"] = raw.early_match
    for metric in ("loss", "match"):
        raw["pair_" + metric] = raw["all_" + metric] * raw.pair
        raw["other_" + metric] = raw["all_" + metric] * (raw.recover - raw.pair)
    frames = []
    for label, data in [
        ("all", raw),
        ("first", raw[raw.tree <= 128]),
        ("last", raw[raw.tree > 384]),
    ]:
        h = (
            data.groupby(KEY)
            .agg(
                {
                    **dict.fromkeys(COLS, "mean"),
                    "recover": "sum",
                    "pair": "sum",
                    "count": "sum",
                }
            )
            .reset_index()
        )
        h["window"] = label
        frames.append(h)
    g = pd.concat(frames, ignore_index=True)
    check_windows(g)
    return g


def model_results(frame, trial):
    panel = "trial" if trial else "original"
    pairs = (
        (
            [("Late", ref) for ref in ("Gate", "First", "Stop")]
            + [("Stop", "Gate"), ("First", "Gate")]
        )
        if trial
        else [("PairGate", "Gate")]
    )
    for cell, g in frame.groupby(CELL):
        for metric in ("raw_loss", "loss", "g"):
            z = g.pivot(index="repeat", columns="model", values=metric)
            for name in z:
                yield row(cell, panel, name, metric, z[name])
            if metric != "g":
                for a, b in pairs:
                    yield row(cell, panel, a + "-" + b, metric, z[a] - z[b])
        if trial:
            for prefix in ("", "raw_"):
                name = prefix + "alignment"
                s = g.pivot(index="repeat", columns="model", values=name)
                l = g.pivot(index="repeat", columns="model", values=prefix + "loss")
                cost = l + s - np.log(2.0)
                assert cost.min().min() > -1e-12
                yield row(cell, panel, "Late-Gate", name, s.Late - s.Gate)
                yield row(
                    cell, panel, "Late-Gate", prefix + "cost", cost.Late - cost.Gate
                )


def census(paths):
    c = pd.read_csv(HERE / "local_census.csv")
    p = paths.query("B == 128 and law in ('xor','switch') and model == 'coverage'")
    joint = c.merge(p, on=KEY, validate="1:1")
    assert len(joint) == len(c) == len(p) == 512
    for cell, g in joint.groupby(CELL):
        for name in ("offered", "chosen", "restored", "restored_both"):
            yield row(cell, "census", "Gate", name, g[name], g.trees)
        yield row(
            cell, "census", "Gate", "pair_in_recover", g.restored_both, g.restored
        )
        yield row(cell, "census", "coverage", "chosen", g.true_pair)


def aggregate():
    g = read("gate_steps", "window", ["first", "last", "all"], synthetic_jobs)
    check_windows(g)
    sim = pd.read_csv(HERE / "sim.csv")
    scores = sim[sim.model.isin(["Gate", "PairGate"])]
    base = g[g.window == "all"]
    for label, part in scores.groupby("model"):
        assert len(base.merge(part, on=KEY, validate="1:1")) == len(base) == len(part)
    assert set(scores.model) == {"Gate", "PairGate"}
    trial = read("local_trial", "model", ARMS, jobs)
    assert set(g.seed).isdisjoint(set(trial.seed))
    assert (trial.g >= 0).all()
    paths = pd.read_csv(HERE / "sim_paths.csv")
    rows = [
        *states(reference(), "steps062"),
        *states(g, "steps063"),
        *model_results(scores, False),
        *model_results(trial, True),
        *census(paths),
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    save("local_summary", aggregate(), args.check)
