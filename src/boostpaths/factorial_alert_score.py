"""050. Assess changes in one model's loss and its loss relative to a comparator."""
import argparse
from pathlib import Path

import numpy as np

from . import early_archive as arc, early_core as ec, temporal_core as c
from . import factorial_alert as alert, factorial_core as fc, factorial_forecast as ff
from . import factorial_reveal as reveal, factorial_stats as stats, factorial_warning as warning

CONTROLS = ("compact", "shuffle", "dispersion", "plugin", "zero", "half", "ensemble")


def job(key):
    return reveal.assess(50, key, alert.HORIZONS)


def outcomes(rows, target, source, method):
    col = source if target == "R" else source + "_free"
    names = warning.SHUFFLES if method == "shuffle" else (method,)
    y = np.array([float(r[col]) for r in rows])[:, None]
    f = np.array([[float(r[target + "_" + m]) for m in names] for r in rows])
    return y, f


def performance(rows, target, source, method):
    y, f = outcomes(rows, target, source, method)
    err = f - y
    mse = np.mean(err**2, axis=1)
    record = dict(mean_target=y.mean(), mean_prediction=f.mean(), rmse=np.sqrt(mse.mean()),
                  mae=np.abs(err).mean(), bias=err.mean(), sign=np.mean(np.sign(f) == np.sign(y)),
                  positive_target=np.mean(y > 0), positive_prediction=np.mean(f > 0),
                  mean_abs_target=np.abs(y).mean(), mean_abs_prediction=np.abs(f).mean(),
                  mean_harm=np.maximum(y, 0).mean(), predicted_harm=np.maximum(f, 0).mean(),
                  true_positive=np.mean((y > 0) & (f > 0)),
                  false_positive=np.mean((y <= 0) & (f > 0)))
    return record, mse


def bounds(values, count):
    l, lo, hi, u = np.quantile(values[1:], [.05 / count, .025, .975, 1 - .05 / count])
    return dict(delta=values[0], lower=l, low=lo, high=hi, upper=u,
                passed=int(u < 0), excluded=int(l >= 0))


def decisions(mse):
    path = mse["path"]
    tests = [dict(control=name, criterion="specific", **bounds(path - mse[name], 3))
             for name in CONTROLS[:3]]
    for name in CONTROLS:
        other = mse[name]
        for criterion, values in (("relative", path - .95**2 * other),
                                  ("absolute", np.sqrt(path) - np.sqrt(other) + .0001)):
            tests.append(dict(control=name, criterion=criterion, **bounds(values, 14)))
    return tests


def compare(panel, w):
    scores, contrasts, tests = [], [], []
    for h in alert.HORIZONS:
        rows = [r for r in panel if r["horizon"] == h]
        if [ff.key_of(r)[:2] for r in rows] != fc.keys(50):
            raise ValueError("Unexpected history order")
        for source in ("expected", "observed"):
            for target in ("R", "M"):
                meta = dict(horizon=h, source=source, target=target)
                methods = ("path", *CONTROLS, *(("ridge", "strong") if target == "R" else ()))
                squared = []
                for world in ("all", *ec.WORLDS):
                    subset = rows if world == "all" else [r for r in rows if r["world"] == world]
                    for name in methods:
                        rec, mse = performance(subset, target, source, name)
                        scores.append(dict(**meta, world=world, method=name,
                                           histories=len(subset), **rec))
                        if world == "all":
                            squared.append(mse)
                means = dict(zip(methods, (w @ np.column_stack(squared)).T, strict=True))
                for ref in ("zero", "compact", "path"):
                    for name in methods:
                        if name != ref:
                            diff = np.sqrt(means[name]) - np.sqrt(means[ref])
                            contrasts.append(dict(**meta, method=name, reference=ref,
                                                  **stats.contrast("rmse_difference", diff, 1)))
                if h == "far" and source == "expected" and target == "R":
                    tests = decisions(means)
    return scores, contrasts, tests


def analyze(folder):
    panel, metrics = reveal.join(folder, alert.read(folder), alert.HORIZONS, 1)
    scores, contrasts, tests = compare(panel, stats.weights(50))
    if len(tests) != 17:
        raise ValueError("Missing tests")
    specific = all(t["passed"] for t in tests[:3])
    useful = specific and all(t["passed"] for t in tests[3:])
    far = [r for r in panel if r["horizon"] == "far"]
    coefficients = np.array([float(r["g_coef"]) for r in far])
    twin = {}
    for pair in alert.TWINS:
        group = [[r for r in panel if r["horizon"] == h] for h in pair]
        twin["_".join(pair)] = {}
        for name in ("expected", "expected_free"):
            a, b = [np.array([float(r[name]) for r in block]) for block in group]
            twin["_".join(pair)][name] = dict(sign_changes=int(np.sum(np.sign(a) != np.sign(b))),
                                                first=a.mean(), second=b.mean())
    summary = dict(histories=len(far), forecasts=len(panel), fits=len(far) * 16, twins=twin,
                   specific=specific, practical=useful, criteria=tests,
                   contribution_passed=sum(t["passed"] for t in tests[:3]),
                   practical_passed=sum(t["passed"] for t in tests[3:]),
                   diagnostic_events=np.mean([int(r["diag_events"]) for r in far]),
                   median_g=float(np.median(coefficients)), positive_g=int(sum(coefficients > 0)))
    tables = {"errors.csv": scores, "contrasts.csv": contrasts, "criteria.csv": tests,
              "means.csv": stats.means(metrics, 50, alert.HORIZONS)}
    return {**{k: c.csv_bytes(rows) for k, rows in tables.items()},
            "summary.json": c.encode(summary)}


def run(folder, mode, jobs):
    snapshot = alert.inputs()
    alert.read(folder)
    write = mode == "score"
    if mode != "verify":
        if write and any((folder / f).exists() for f in reveal.FILES):
            raise FileExistsError("Use refit for an existing archive")
        arc.tables(folder, arc.parallel(job, fc.keys(50), jobs), reveal.FILES, write)
    outputs = analyze(folder)
    for name, data in outputs.items():
        arc.write_or_check(folder / name, data, write)
    if alert.inputs() != snapshot:
        raise ValueError("Changed inputs")
    snapshot.update(arc.inputs(50, ("factorial_stats", "factorial_reveal", "factorial_alert_score")))
    arc.manifest(50, folder, snapshot, (*ff.FROZEN, *reveal.FILES, *outputs), write)
    print("050", mode, "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("score", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/050"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
