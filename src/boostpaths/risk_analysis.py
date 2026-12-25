"""056. Reproduce paired estimates with histories clustered within fixed worlds."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import risk_run as run
from . import risk_worlds as w

ROOT = Path("results/056")
RAW = "histories.jsonl.gz"
KEYS = ["world", "repeat", "n", "d", "step", "method"]
GATE = run.CONFIG["primary"]
PAIRS = [("shared", m) for m in run.METHODS if m != "shared"] + [
    (m, c)
    for m in ("delete", "delete_half", "extra", "independent", "uniform")
    for c in ("plain", "cat_random")
]
FIELDS = [
    "loss",
    "excess",
    "excess_brier",
    "train",
    "constant",
    "mean_prediction",
    "drift",
    *run.KEYS,
    "signal",
    "first",
    "proxies",
]


def validate(blocks):
    run.check_config()
    rows = []
    alerts = []
    expected = [(n, d, m, t) for n in w.SIZES for d in w.DIMS for m in run.METHODS for t in w.STEPS]
    for block, (world, rep) in zip(blocks, run.grid(), strict=True):
        if block["world"] != world or block["repeat"] != rep or len(block["rows"]) != len(expected):
            raise ValueError("Incomplete history")
        for r, (n, d, m, t) in zip(block["rows"], expected, strict=True):
            if (r["world"], r["repeat"], r["n"], r["d"], r["method"], r["step"]) != (
                world,
                rep,
                n,
                d,
                m,
                t,
            ):
                raise ValueError("Incorrect pairing")
            if r["seed"] != run.CONFIG["model_seed"] + 100 * w.WORLDS.index(world) + rep:
                raise ValueError("Incorrect seed")
            if ("trees" in r) != (m in run.tree.MODES) or (r["drift"] is not None) != (
                world == "proxy"
            ):
                raise ValueError("Missing or spurious metric")
        rows.extend(block["rows"])
        alerts.extend(dict(world=world, repeat=rep, **r) for r in block["warnings"])
    df = pd.DataFrame(rows)
    core = df[df.method.isin(run.tree.MODES)]
    numeric = df[
        ["loss", "excess", "excess_brier", "train", "mean_prediction", "events"]
    ].to_numpy()
    if (
        not np.isfinite(numeric).all()
        or numeric.min() < -1e-12
        or not df.constant.isin([0, 1]).all()
        or (df.events > df.n).any()
        or (df.mean_prediction > 1).any()
        or (df.excess_brier > 1).any()
        or not np.isfinite(df.loc[df.world == "proxy", "drift"]).all()
        or not np.isfinite(core[[*run.KEYS, "first", "signal"]]).all().all()
    ):
        raise ValueError("Invalid metric")
    if (df.groupby(["world", "repeat", "n"]).events.nunique() != 1).any():
        raise ValueError("Unpaired labels")
    entropy = (df.loss - df.excess).groupby([df.world, df["repeat"]])
    if (entropy.max() - entropy.min() > 1e-12).any():
        raise ValueError("Unpaired test probabilities")
    if (
        (core.trees > core.step).any()
        or not (core.splits + core.trees == core.leaves).all()
        or (core.leaves > 6 * core.trees).any()
        or (core.changed > core.queue_changed).any()
        or (core.queue_changed > core.splits).any()
        or (core.q_selected > core.q_best + 1e-9).any()
        or (core.q_best > core.queue_q_best + 1e-9).any()
        or (core[core.method == "plain"].queue_changed != 0).any()
    ):
        raise ValueError("Inconsistent split statistics")
    limited = core[core.method.isin(["shared", "uniform", "independent", "quadratic"])]
    if (limited.q_selected < 0.9 * limited.queue_q_best - 1e-9).any():
        raise ValueError("Unbounded regret")
    return df, alerts


def csv(df):
    return df.to_csv(index=False, lineterminator="\n", float_format="%.16g").encode()


def estimate(d):
    """Fixed equal-weight mixture. Each row is a world, each column a replicate."""
    if d.shape[1] != w.REPS or not np.isfinite(d).all():
        raise ValueError("Invalid paired cluster")
    world = d.mean(axis=1)
    lo, hi = None, None
    if len(world) > 1:
        leave = (world.sum() - world) / (len(world) - 1)
        lo, hi = leave.min(), leave.max()
    mu = world.mean()
    se = np.sqrt(d.var(axis=1, ddof=1).sum() / w.REPS) / len(world)
    return dict(
        mean=mu,
        se=se,
        lo=mu - 1.96 * se,
        hi=mu + 1.96 * se,
        worlds_won=int((world < 0).sum()),
        leave_min=lo,
        leave_max=hi,
    )


def analyze(blocks):
    df, alerts = validate(blocks)
    tables = {}
    for name, keys in (
        ("means", ["world", "d", "n", "step", "method"]),
        ("overall", ["n", "step", "method"]),
    ):
        stats = df.groupby(keys, sort=False)[FIELDS].mean().reset_index()
        for key, denom, val in (
            ("change_rate", "splits", "changed"),
            ("global_change", "splits", "queue_changed"),
            ("signal_rate", "splits", "signal"),
            ("first_rate", "splits", "first"),
            ("proxy_rate", "splits", "proxies"),
            ("offers", "splits", "admitted"),
            ("reject_rate", "scanned", "rejected"),
        ):
            stats[key] = stats[val] / stats[denom].replace(0, np.nan)
        stats["deficit"] = 1 - stats.q_selected / stats.queue_q_best.replace(0, np.nan)
        if name == "overall":
            stats = stats.drop(columns=["drift", "proxies", "proxy_rate"])
        tables[name + ".csv"] = csv(stats)
    pairs = []
    by_size = {}
    for (n, t), group in df.groupby(["n", "step"]):
        means = (
            group.groupby(["world", "repeat", "method"], sort=True)[["loss", "excess_brier"]]
            .mean()
            .unstack()
        )
        for left, right in PAIRS:
            for field in ("loss", "excess_brier"):
                d = (
                    (means[field, left] - means[field, right])
                    .unstack()
                    .loc[list(w.WORLDS)]
                    .to_numpy()
                )
                by_size[n, t, left, right, field] = d
                meta = dict(n=n, step=t, left=left, right=right, metric=field)
                pairs.append(dict(**meta, world="all", **estimate(d)))
                for world, row in zip(w.WORLDS, d):
                    pairs.append(dict(**meta, world=world, **estimate(row[None, :])))
    frame = pd.DataFrame(pairs)
    tables["pairs.csv"] = csv(frame)
    interactions = []
    for (n, t, l, r, field), d in by_size.items():
        if n == 128:
            inter = d - by_size[512, t, l, r, field]
            interactions.append(dict(step=t, left=l, right=r, metric=field, **estimate(inter)))
    tables["interaction.csv"] = csv(pd.DataFrame(interactions))
    # A separate check on the paired test distribution, outside the decision rule.
    g = (
        df[df.world == "proxy"]
        .groupby(["n", "step", "repeat", "method"])[["loss", "drift"]]
        .mean()
        .unstack()
    )
    drift = []
    for (n, t), h in g.groupby(level=["n", "step"]):
        for l, r in PAIRS:
            diff = h["drift", l] - h["drift", r]
            shift = diff - (h["loss", l] - h["loss", r])
            drift.append(
                dict(
                    n=n,
                    step=t,
                    left=l,
                    right=r,
                    drift_delta=diff.mean(),
                    drift_se=diff.sem(),
                    shift_interaction=shift.mean(),
                    shift_se=shift.sem(),
                )
            )
    tables["drift.csv"] = csv(pd.DataFrame(drift))
    gate = []
    for right in GATE["right"]:
        d = by_size[GATE["size"], GATE["step"], GATE["left"], right, "loss"]
        result = estimate(d)
        rare = float(d[w.WORLDS.index("rare")].mean())
        ok = result["mean"] < 0 and result["leave_max"] < 0 and rare <= GATE["rare_margin"]
        gate.append(dict(right=right, **result, rare=rare, passed=bool(ok)))
    tables["gate.csv"] = csv(pd.DataFrame(gate))
    tables["warnings.json"] = (json.dumps(alerts, indent=2, ensure_ascii=False) + "\n").encode()
    return tables


def checkpoints(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    if meta["inputs"] != {k: run.digest(k) for k in run.INPUTS}:
        raise ValueError("Changed inputs")
    return [json.loads((folder / f"{world}-{rep}.json").read_bytes()) for world, rep in run.grid()]


def execute(mode, out, folder=None):
    if mode == "export":
        blocks = checkpoints(folder)
        files = analyze(blocks)
        out.mkdir(exist_ok=True, parents=True)
        for name, content in files.items():
            (out / name).write_bytes(content)
        with (
            (out / RAW).open("wb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=6) as z,
        ):
            for block in blocks:
                z.write(run.literal(block))
        (out / "run.json").write_bytes((folder / "run.json").read_bytes())
    else:
        with gzip.open(out / RAW, "rb") as stream:
            blocks = [json.loads(line) for line in stream]
        if mode == "compare" and checkpoints(folder) != blocks:
            raise ValueError("Refit mismatch")
        if json.loads((out / "run.json").read_bytes())["inputs"] != {
            k: run.digest(k) for k in run.INPUTS
        }:
            raise ValueError("Input mismatch")
        for name, content in analyze(blocks).items():
            if content != (out / name).read_bytes():
                raise ValueError(name)
    print(
        "056",
        mode,
        len(blocks),
        "histories",
        sum(len(b["rows"]) for b in blocks),
        "rows",
        sum(len(b["warnings"]) for b in blocks),
        "warnings",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "verify", "compare"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--from-runs", type=Path)
    args = parser.parse_args()
    if args.mode != "verify" and args.from_runs is None:
        parser.error("--from-runs required")
    execute(args.mode, args.out, args.from_runs)
