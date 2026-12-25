"""057. Summarize the correction with prespecified, paired Monte Carlo contrasts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import adaptive_run as run
from .risk_analysis import csv, estimate
from . import risk_worlds as w

ROOT = Path("results/057")
GATE = run.CFG["primary"]
MAIN = GATE["left"]
RAW = "histories.jsonl.gz"
FIELDS = [
    "loss",
    "excess",
    "excess_brier",
    "train",
    "constant",
    "mean_prediction",
    "loss_in",
    "loss_out",
    "drift",
    "epsilon",
    "tau",
    *run.base.KEYS,
    "signal",
    "first",
    "proxies",
]


def validate(blocks):
    run.design()
    rows = []
    alerts = []
    expected = [(n, d, m, t) for n in w.SIZES for d in w.DIMS for m in run.METHODS for t in w.STEPS]
    for b, (world, r) in zip(blocks, run.base.grid(), strict=True):
        if b["world"] != world or b["repeat"] != r or len(b["rows"]) != len(expected):
            raise ValueError("Missing or repeated history")
        for a, (n, d, m, t) in zip(b["rows"], expected, strict=True):
            if (a["world"], a["repeat"], a["n"], a["d"], a["method"], a["step"], a["seed"]) != (
                world,
                r,
                n,
                d,
                m,
                t,
                run.CFG["model_seed"] + 100 * w.WORLDS.index(world) + r,
            ):
                raise ValueError("Wrong pairing")
            if m in run.adaptive.MODES:
                p = a["events"] / n
                u = {"fixed_mid": 0.5, "fixed_wide": 1.0}.get(m, 4.0 * p * (1.0 - p))
                if abs(a["epsilon"] - (0.1 + 0.75 * u * u)) > 1e-14 or (
                    m != "adaptive_uniform" and abs(a["tau"] - (0.25 + 0.75 * u)) > 1e-14
                ):
                    raise ValueError("Training label parameters")
            if ("trees" in a) != (m in run.INTERNAL) or any(
                (a[k] is not None) != (world == v)
                for k, v in [("drift", "proxy"), ("loss_in", "rare"), ("loss_out", "rare")]
            ):
                raise ValueError("Metric coverage")
        rows.extend(b["rows"])
        alerts.extend(dict(world=world, repeat=r, **note) for note in b["warnings"])
    df = pd.DataFrame(rows)
    core = df[df.method.isin(run.INTERNAL)]
    metrics = df[
        ["loss", "excess", "excess_brier", "train", "constant", "mean_prediction", "events"]
    ].to_numpy()
    if (
        not np.isfinite(metrics).all()
        or metrics.min() < -1e-12
        or not df.constant.isin([0, 1]).all()
        or (df.events > df.n).any()
        or (df.mean_prediction > 1).any()
        or (df.excess_brier > 1).any()
        or not np.isfinite(df.loc[df.world == "proxy", "drift"]).all()
        or not np.isfinite(df.loc[df.world == "rare", ["loss_in", "loss_out"]]).all().all()
        or not np.isfinite(core[[*run.base.KEYS, "first", "signal"]]).all().all()
    ):
        raise ValueError("Bad metric")
    if (df.groupby(["world", "repeat", "n"]).events.nunique() != 1).any():
        raise ValueError("Unpaired labels")
    entropy = (df.loss - df.excess).groupby([df.world, df["repeat"]])
    if (entropy.max() - entropy.min() > 1e-12).any():
        raise ValueError("Unpaired probabilities")
    floor = (1 - core.epsilon.fillna(1.0)) * core.queue_q_best
    if (
        (core.trees > core.step).any()
        or not (core.splits + core.trees == core.leaves).all()
        or (core.leaves > 6 * core.trees).any()
        or (core.changed > core.queue_changed).any()
        or (core.queue_changed > core.splits).any()
        or (core.q_selected > core.q_best + 1e-9).any()
        or (core.q_best > core.queue_q_best + 1e-9).any()
        or (core[core.method == "plain"].queue_changed != 0).any()
        or (core.q_selected < floor - 1e-9).any()
    ):
        raise ValueError("Inconsistent split statistics")
    return df, alerts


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
            stats = stats.drop(columns=["drift", "loss_in", "loss_out", "proxies", "proxy_rate"])
        tables[name + ".csv"] = csv(stats)
    deltas = {}
    estimates = []
    by_regime = []
    for (n, t), group in df.groupby(["n", "step"]):
        means = (
            group.groupby(["world", "repeat", "method"])[
                ["loss", "excess_brier", "loss_in", "loss_out", "drift"]
            ]
            .mean()
            .unstack()
        )
        for right in run.METHODS:
            if right == MAIN:
                continue
            meta = dict(n=n, step=t, left=MAIN, right=right)
            for field in ("loss", "excess_brier"):
                d = (
                    (means[field, MAIN] - means[field, right])
                    .unstack()
                    .loc[list(w.WORLDS)]
                    .to_numpy()
                )
                deltas[n, t, right, field] = d
                estimates.append(dict(**meta, metric=field, world="all", **estimate(d)))
                for world, row in zip(w.WORLDS, d):
                    estimates.append(
                        dict(**meta, metric=field, world=world, **estimate(row[None, :]))
                    )
            for field, world in (("loss_in", "rare"), ("loss_out", "rare"), ("drift", "proxy")):
                d = (means[field, MAIN] - means[field, right]).loc[world].to_numpy()
                by_regime.append(dict(**meta, world=world, metric=field, **estimate(d[None, :])))
    tables["pairs.csv"] = csv(pd.DataFrame(estimates))
    tables["stress.csv"] = csv(pd.DataFrame(by_regime).drop(columns=["leave_min", "leave_max"]))
    interactions = [
        dict(step=t, left=MAIN, right=m, metric=f, **estimate(a - deltas[512, t, m, f]))
        for (n, t, m, f), a in deltas.items()
        if n == 128
    ]
    tables["interaction.csv"] = csv(pd.DataFrame(interactions))
    gate = []
    for m in (*GATE["right"], *run.CFG["mechanism"]):
        d = deltas[GATE["size"], GATE["step"], m, "loss"]
        result = estimate(d)
        rare = float(d[w.WORLDS.index("rare")].mean())
        primary = m in GATE["right"]
        ok = result["mean"] < 0 and (
            not primary or (result["leave_max"] < 0 and rare <= GATE["rare_margin"])
        )
        gate.append(
            dict(
                family="primary" if primary else "mechanism",
                right=m,
                **result,
                rare=rare,
                passed=bool(ok),
            )
        )
    tables["gate.csv"] = csv(pd.DataFrame(gate))
    tables["warnings.json"] = (json.dumps(alerts, indent=2, ensure_ascii=False) + "\n").encode()
    return tables


def stamp():
    return {f: run.base.digest(f) for f in run.SOURCES}


def checkpoints(folder):
    if json.loads((folder / "run.json").read_bytes())["inputs"] != stamp():
        raise ValueError("Inputs differ")
    return [
        json.loads((folder / f"{world}-{rep}.json").read_bytes()) for world, rep in run.base.grid()
    ]


def execute(mode, out, folder=None):
    if mode == "export":
        blocks = checkpoints(folder)
        files = analyze(blocks)
        out.mkdir(exist_ok=True, parents=True)
        for k, v in files.items():
            (out / k).write_bytes(v)
        with (
            (out / RAW).open("wb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=6) as z,
        ):
            for b in blocks:
                z.write(run.base.literal(b))
        (out / "run.json").write_bytes((folder / "run.json").read_bytes())
    else:
        with gzip.open(out / RAW, "rb") as stream:
            blocks = [json.loads(line) for line in stream]
        if mode == "compare" and checkpoints(folder) != blocks:
            raise ValueError("Refits differ")
        if json.loads((out / "run.json").read_bytes())["inputs"] != stamp():
            raise ValueError("Changed inputs")
        files = analyze(blocks)
        for k, v in files.items():
            if (out / k).read_bytes() != v:
                raise ValueError(k)
        if mode in ("seal", "verify"):
            inputs = stamp()
            for f in (
                "src/boostpaths/risk_analysis.py",
                "src/boostpaths/adaptive_analysis.py",
                "research/figure_057.py",
                "research/replay_057.py",
            ):
                inputs[f] = run.base.digest(f)
            outputs = {
                k: run.base.sha256((out / k).read_bytes()).hexdigest()
                for k in (*files, RAW, "run.json", "comparison.png")
            }
            path = out / "manifest.json"
            info = dict(stage=57, inputs=inputs, artifacts=outputs)
            if mode == "seal":
                path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
            if json.loads(path.read_bytes()) != info:
                raise ValueError("Manifest mismatch")
    print(
        "057",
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
    parser.add_argument("mode", choices=("export", "verify", "compare", "seal"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--from-runs", type=Path)
    args = parser.parse_args()
    if args.mode in ("export", "compare") and args.from_runs is None:
        parser.error("--from-runs required")
    execute(args.mode, args.out, args.from_runs)
