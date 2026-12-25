"""042. Audit constant LightGBM predictions and initial offsets in 024 and 041."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from . import early_audit_models as m, temporal_core as c, temporal_sba

TABLES = ("fits.csv", "prefixes.csv.gz", "validation.csv", "metrics.csv", "selected.csv")
FILES = (*TABLES, "means.csv", "summary.json")
SCORES = ("loss", "auc", "brier", "rate", "predicted", "calibration", "slope")


def inputs():
    modules = ("__init__", "early_audit", "early_audit_models", "cohorts", "expected_priority",
               "features", "instability", "lgb_history", "metrics", "paths", "permutation_average",
               "priority", "public", "random_priority", "temporal_consumer", "temporal_core",
               "temporal_metrics", "temporal_real", "temporal_sba", "temporal_treatments",
               "trajectory", "worlds")
    files = ("research/protocols/042.md", "research/protocols/024.md", "research/protocols/041.md",
             "research/temporal-sba.md", "pyproject.toml", "env/regularization/pyproject.toml",
             "env/regularization/uv.lock", "tests/test_early_audit.py",
             *(f"src/boostpaths/{name}.py" for name in modules))
    data = ("data/public/transfer/bank.csv", "results/024/scores.npz",
            "results/041/validation.csv", "results/041/metrics.csv")
    return {**{f: c.digest(f) for f in files}, **{f: c.digest(f, True) for f in data}}


def key(row):
    return tuple(row[k] for k in ("source", "history", "profile", "start", "method", "strength"))


def choice(row):
    return row["history"], row["start"], row["method"], row["strength"]


def select(grid, contenders):
    picks = {}
    for row in grid:
        if row["source"] == "sba":
            group = choice(row)
            if group not in picks or row["loss"] < picks[group]["loss"]:
                picks[group] = row
    for row in picks.values():
        row["selected"] = 1
    return [row for row in contenders if picks[choice(row)]["profile"] == row["profile"]]


def archive_errors(grid, selected):
    with np.load("results/024/scores.npz", allow_pickle=False) as data:
        bank = data["bank-3-val"]
    sba = {(int(r["window"]), r["method"], int(r["profile"]), int(r["trees"])): r
           for r in c.table("results/041/validation.csv") if r["source"] == "sba"}
    periods = {(int(r["window"]), r["method"], r["period"]): r
               for r in c.table("results/041/metrics.csv") if r["source"] == "sba"}
    a, b, d = [], [], []
    for row in grid:
        s, i, p, start, method, lam = key(row)
        if start != "original":
            continue
        length = row["requested"]
        if s == "bank" and not lam and method != "zero":
            x = bank[m.h.History.methods.index(method), p, m.h.PREFIXES.index(length)]
            a.append(abs(row["loss"] - x))
        if s == "sba" and (method == "standard" or lam):
            old = sba[i, "lgb_" + method, p, length]
            b.append(abs(row["loss"] - float(old["loss"])))
            if row["selected"] != int(old["selected"]):
                raise ValueError("041 validation winner changed")
    for row in selected:
        if row["start"] == "original" and (row["method"] == "standard" or row["strength"]):
            old = periods[row["history"], "lgb_" + row["method"], row["period"]]
            d.append(abs(row["loss"] - float(old["loss"])))
            if int(old["trees"]) != row["trees"]:
                raise ValueError("041 selected length changed")
    if (len(a), len(b), len(d)) != (16, 180, 30) or max(a + b + d) > m.ATOL:
        raise ValueError("Failed to reproduce archived losses")
    return {"024_validation": max(a), "041_validation": max(b), "041_periods": max(d)}


def averages(models, metrics, selected):
    groups = defaultdict(list)
    for sample, rows in (("full", metrics), ("selected", selected)):
        for r in rows:
            s, _, _, start, method, lam = key(r)
            groups[sample, s, start, method, lam, r["period"]].append(r)
    result = []
    for (sample, s, start, method, lam, period), rows in groups.items():
        def success(r):
            model = models[key(r)]
            return (model["first_split"] and not r.get("constant", model["constant"])
                    and model["first_split"] <= r.get("requested", m.BUDGET))

        good = [r for r in rows if success(r)]
        for subset, chosen in (("all", rows), ("successful", good)):
            base = dict(sample=sample, source=s, start=start, method=method, strength=lam,
                        period=period, subset=subset, total=len(rows), successes=len(good),
                        failure_rate=(len(rows) - len(good)) / len(rows), count=len(chosen))
            for name in SCORES:
                v = [r[name] for r in chosen if r[name] is not None]
                base[name] = np.mean(v) if v else None
            result.append(base)
    return result


def summarize(fits, paths, grid, metrics, selected):
    models = {key(r): r for r in fits}
    expected = {(*job, start, *arm) for job in m.design() for start in m.STARTS for arm in m.ARMS}
    if set(models) != expected or len(models) != len(fits):
        raise ValueError("Incomplete panel or missing training class")
    expected_metrics = {(*k, period) for k in models
                        for period in (m.real.ORDER if k[0] == "sba" else (*c.PERIODS, "far"))}
    if ({(*key(r), r["period"]) for r in metrics} != expected_metrics
            or len(metrics) != len(expected_metrics) or len(selected) != 100):
        raise ValueError("Incomplete period metrics")
    prefix = defaultdict(list)
    for r in paths:
        prefix[r["source"], r["history"], r["profile"], r["start"]].append(r)
    summary = dict(archive_max_loss_error=archive_errors(grid, selected), fits=len(fits),
                   attempts=len(fits) * m.BUDGET, periods=len(metrics), results={})
    for source in ("bank", "sba", "null", "signal"):
        for start in m.STARTS:
            units = [(*job, start) for job in m.design() if job[0] == source]
            mismatch, explained, aligned, max_gap, custom_gap = 0, 0, [], [], []
            for unit in units:
                records = prefix[unit]
                if [r["attempt"] for r in records] != list(range(1, m.BUDGET + 1)):
                    raise ValueError("Missing or repeated attempt")
                native, history, zero = [models[*unit, *arm] for arm in m.ARMS[:3]]
                gap = max(max(r["native_history"], r["native_zero"]) for r in records)
                max_gap.append(gap)
                custom_gap.append(max(r["history_zero"] for r in records))
                if records[0]["aligned"] is not None:
                    aligned.append(max(r["aligned"] for r in records))
                if (gap > m.ATOL or len({v["first_split"] for v in (native, history, zero)}) > 1
                        or any(r["standard_trees"] != r["history_trees"]
                               or r["standard_trees"] != r["zero_trees"]
                               for r in records)):
                    mismatch += 1
                    prior = models[*unit[:3], "prior", "standard", 0.]
                    if (start == "original" and native["first_leaves"] == 1
                            and abs(native["leaf_min"] - prior["offset"]) <= m.ATOL
                            and all(r["first_leaves"] == 1 and r["leaf_min"] == 0.
                                    and r["trees"] == 1 for r in (history, zero))
                            and all(r["aligned"] is not None and r["aligned"] <= m.ATOL
                                    for r in prefix[*unit[:3], "prior"])):
                        explained += 1
            summary["results"][source + "_" + start] = dict(
                profiles=len(units), mismatches=mismatch, explained=explained,
                native_max=max(max_gap), custom_max=max(custom_gap),
                aligned=len(aligned), aligned_max=max(aligned, default=None))
    return {"means.csv": c.csv_bytes(averages(models, metrics, selected)),
            "summary.json": c.encode(summary)}


def parse(value):
    if value == "":
        return None
    try:
        return int(value) if value.isdigit() else float(value)
    except ValueError:
        return value


def verify(folder):
    info = json.loads((folder / "manifest.json").read_bytes())
    if (info["stage"] != 42 or info["inputs"] != inputs()
            or info["panels"] != {"sba": temporal_sba.PANEL_SHA256}
            or info["files"] != {f: c.digest(folder / f, True) for f in FILES}):
        raise ValueError("Manifest mismatch")
    tables = [[{k: parse(v) for k, v in r.items()} for r in c.table(folder / f)] for f in TABLES]
    for name, data in summarize(*tables).items():
        if (folder / name).read_bytes() != data:
            raise ValueError(f"Incorrect derived table: {name}")
    print("Verified 042 archive and reproduced summary tables.")


def run(folder, jobs, refit=False):
    if refit:
        verify(folder)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty output directory")
    snapshot = inputs()
    tables = [[] for _ in TABLES]
    with ProcessPoolExecutor(jobs) as pool:
        for job, result in zip(m.design(), pool.map(m.measure, m.design()), strict=True):
            for dest, rows in zip(tables, result, strict=True):
                dest.extend(rows)
            print(job, "constant fits", sum(r["constant"] for r in result[0]), flush=True)
    if inputs() != snapshot:
        raise ValueError("Inputs changed during fitting")
    tables[-1] = select(tables[2], tables[-1])
    outputs = {f: (c.packed if f.endswith(".gz") else c.csv_bytes)(rows)
               for f, rows in zip(TABLES, tables, strict=True)}
    outputs.update(summarize(*tables))
    for name, data in outputs.items():
        if refit:
            if (folder / name).read_bytes() != data:
                raise ValueError(f"{name} differs after refit")
        else:
            (folder / name).write_bytes(data)
    if refit:
        print("All seven 042 aggregates byte-identical after refit.")
    else:
        manifest = dict(inputs=snapshot, stage=42, jobs=jobs, fits=len(tables[0]),
                        panels={"sba": temporal_sba.PANEL_SHA256}, python=platform.python_version(),
                        packages={p: version(p) for p in ("lightgbm", "numpy", "numba", "scipy")},
                        files={f: c.digest(folder / f, True) for f in FILES})
        (folder / "manifest.json").write_bytes(c.encode(manifest))
        verify(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "refit"))
    parser.add_argument("--out", type=Path, default=Path("results/042"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.out)
    else:
        run(args.out, args.jobs, refit=args.action == "refit")


if __name__ == "__main__":
    main()
