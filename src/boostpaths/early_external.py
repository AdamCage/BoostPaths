"""046. Descriptive SBA 504 transfer after negative decisions in 044 and 045."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import early_archive as arc, early_core as ec, early_evaluation as ev
from . import early_portfolio as portfolio, temporal_core as c


SERIES = ("A", "B")
KEYS = (("sba504", 0), ("sba504", 1))
SEEDS = (146000000, 146000100)
HORIZONS = ("near", "far")
ROLES = (*ec.PAST, "test", *HORIZONS)
SPLIT_SHA256 = "80fc261cc360b13f55bd6eecf99df07f4c8e7f28775446f0c8abd6275f01e289"


def _decisions():
    """This branch has no selection transfer or prospective trajectory forecast."""
    paths = []
    for stage, decision in ((44, "useful"), (45, "transfer")):
        root = Path(f"results/{stage:03}")
        report, manifest = root / "summary.json", root / "manifest.json"
        if not report.is_file() or not manifest.is_file():
            raise ValueError(f"{stage:03} has no completed decision")
        record = json.loads(manifest.read_bytes())
        if (record.get("stage") != stage or
                record.get("files", {}).get(report.name) != c.digest(report, True)):
            raise ValueError(f"{stage:03} summary does not match the manifest")
        if json.loads(report.read_bytes()).get(decision) is not False:
            raise ValueError(f"046 baselines alone require {stage:03} {decision}=false")
        paths.extend((report.as_posix(), manifest.as_posix()))
    return paths


def inputs():
    return arc.inputs(46, ("early_external", "early_evaluation", "early_portfolio", "temporal_sba"),
                      ("research/early-portfolio.md", *_decisions()))


def job(key):
    _decisions()
    if key not in KEYS:
        raise ValueError("Unexpected SBA 504 history")
    world, rep = key
    X, y, _, _ = portfolio.load()
    split = portfolio.indices()
    arrays = [split[s][r].astype("<i8", copy=False) for s in SERIES for r in ROLES]
    if portfolio.sba._digest(arrays) != SPLIT_SHA256:
        raise ValueError("SBA 504 calendar or borrower partitions changed")
    ids = split[SERIES[rep]]

    def cohort(role):
        i = ids[role]
        return c.Cohort(X[i], y[i])

    # Keep even the within-period holdout and independent validation out of fit().
    train = {r: cohort(r) for r in ("train", "tune", "cal")}
    fits = ec.fit(train, SEEDS[rep])
    blocks = {r: train[r] if r in train else cohort(r) for r in ROLES}
    return ev.identify(ev.evaluate(blocks, fits), world=world, rep=rep)


def _average(rows):
    return {f: np.mean([r[f] for r in rows]) for f in rows[0]}


def _relative(panel, key, horizon, scale):
    free, careful = (panel[key, profile + "_" + scale, horizon] for profile in ec.PROFILES)
    test = free["test"] - careful["test"]
    holdout = free["holdout"] - careful["holdout"]
    return dict(test=test, holdout=holdout, R=holdout - test,
                free_change=free["future"], conservative_change=careful["future"])


def _comparisons(panel, keys, horizon):
    pairs = [("conservative_slope", "free_slope")]
    pairs.extend((p + "_" + s, p + "_raw") for p in ec.PROFILES for s in ("offset", "slope"))
    result = {}
    for first, other in pairs:
        rows = []
        for key in keys:
            a, b = panel[key, first, horizon], panel[key, other, horizon]
            row = {field: a[field] - b[field] for field in a}
            row["auc_deterioration"] = -row.pop("auc_holdout")
            rows.append(row)
        result[first + "_minus_" + other] = _average(rows)
    return result


def _drift(folder):
    records, below = {}, []
    for r in c.table(folder / "drift.csv"):
        key, role = (r["world"], int(r["rep"])), r["period"]
        if key not in KEYS or role not in ROLES or (key, role) in records:
            raise ValueError("Invalid drift calendar")
        row = {f: float(v) for f, v in r.items() if f not in ("world", "rep", "period")}
        row.update(n=int(r["n"]), events=int(r["events"]))
        if not 0 < row["events"] < row["n"]:
            raise ValueError("Expected both classes in each period")
        minimum = 50 if role == "train" else 20
        if row["events"] < minimum:
            below.append(dict(series=SERIES[key[1]], period=role,
                              events=row["events"], minimum=minimum))
        records[key, role] = row
    if len(records) != len(KEYS) * len(ROLES):
        raise ValueError("Incomplete drift calendar")
    return records, below


def analyze(folder):
    panel, periods = ev.read_panel(folder, KEYS, HORIZONS)
    drift, below = _drift(folder)
    summary = dict(primary="far", exploratory=bool(below), below_minimum=below,
                   panel_sha256=portfolio.PANEL_SHA256, split_sha256=SPLIT_SHA256,
                   series={s: dict(rep=i, seed=SEEDS[i]) for i, s in enumerate(SERIES)},
                   R={}, comparisons={}, drift={}, highest_loss_period={})
    means = []
    for series, keys in (("A", KEYS[:1]), ("B", KEYS[1:]), ("mean", KEYS)):
        values = ev.means(panel, periods, keys, HORIZONS)
        means.extend(dict(series=series, **r) for r in values)
        summary["drift"][series] = {r: _average([drift[k, r] for k in keys]) for r in ROLES}
        summary["R"][series] = {
            h: {s: _average([_relative(panel, k, h, s) for k in keys]) for s in ec.SCALES}
            for h in HORIZONS}
        summary["comparisons"][series] = {h: _comparisons(panel, keys, h) for h in HORIZONS}
        # The period with the highest mean loss may differ from either series' worst.
        summary["highest_loss_period"][series] = {}
        for h in HORIZONS:
            worst = {}
            for row in values:
                if row["horizon"] == h:
                    loss = {p: row[p] for p in c.PERIODS}
                    loss[h] = row["holdout"]
                    worst[row["method"]] = max(loss, key=loss.get)
            summary["highest_loss_period"][series][h] = worst
    return {"means.csv": c.csv_bytes(means), "summary.json": c.encode(summary)}


def run(folder, mode, jobs):
    if mode not in ("run", "refit", "verify"):
        raise ValueError("Invalid mode")
    snapshot = inputs()
    if mode != "verify":
        arc.tables(folder, arc.parallel(job, KEYS, jobs), ev.FILES, mode == "run")
    outputs = analyze(folder)
    for name, data in outputs.items():
        arc.write_or_check(folder / name, data, mode == "run")
    if snapshot != inputs():
        raise ValueError("Inputs changed during fitting")
    arc.manifest(46, folder, snapshot, (*ev.FILES, *outputs), mode == "run")
    print("046", mode, "verified", len(KEYS) * 16, "fits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/046"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
