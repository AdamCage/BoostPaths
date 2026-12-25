"""048. Predict relative loss changes from historical data and future X only."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import early_archive as arc, early_core as ec, early_diagnostics as diag
from . import factorial_core as fc, temporal_core as c

FACTORS = ("train_n", "tune_n", "cal_n", "diag_n")
HORIZONS = ("h0", "far", "joint")
FROZEN = ("forecasts.csv.gz", "freeze.json")
MODULES = ("early_paths", "early_diagnostics", "early_small", "factorial_core")


def inputs():
    return arc.inputs(48, (*MODULES, "factorial_forecast"),
                      ("research/early-paths.md", "research/protocols/045.md",
                       "research/protocols/049.md"))


def digest(x):
    return sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def identity(key, sizes, fits):
    return dict(world=key[0], rep=key[1], **dict(zip(FACTORS[:3], sizes, strict=True)),
                **{k: v.fingerprint() for k, v in ec.chosen(fits).items()})


def key_of(row, diagnostic=True):
    names = FACTORS if diagnostic else FACTORS[:3]
    return (row["world"], int(row["rep"]), *(int(row[k]) for k in names))


def check_blind(rows, keys, horizons, cells, twins):
    groups = {}
    if len(rows) != len(keys) * len(cells) * len(horizons):
        raise ValueError("Incomplete panel")
    for row in rows:
        unit = key_of(row)
        cols = groups.setdefault(unit, {})
        if row["horizon"] in cols:
            raise ValueError("Repeated prediction")
        cols[row["horizon"]] = row
    for key in keys:
        hashes, models = {}, {}
        for cell in cells:
            records = groups[(*key, *cell)]
            for h in horizons:
                r = records[h]
                pair = r["test_x"], r["target_x"]
                fingerprints = r["free"], r["conservative"]
                if hashes.setdefault(h, pair) != pair:
                    raise ValueError("Cohort changed across cells")
                if models.setdefault(cell[:3], fingerprints) != fingerprints:
                    raise ValueError("Diagnostics changed scoring")
            for a, b in twins:
                if {**records[a], "horizon": b} != records[b]:
                    raise ValueError("Identical X must give identical predictions")


def matrices(fits, X, seeds):
    return diag._matrices([fits[p] for p in ec.PROFILES], diag.as_features(X), seeds)


def recalibrate(view, fits, X):
    """Reuse the path and raw dispersion data only across calibration choices."""
    _, b, o, shuffled = view
    z = np.column_stack([item.z(X) for item in ec.chosen(fits).values()])
    b = b.copy()
    b[:, X.shape[1]:X.shape[1] + 2] = z
    return z, b, o, shuffled


def views(key, history, new):
    # Both calibrations of each fitted pair have identical raw leaf sequences.
    seed = fc.seed(48, key)
    data = {"source": history["validation"].X, **new}
    first = {}
    for t, u, a, fits in fc.variants(48, key, history):
        if a == fc.LEVELS[0]:
            first = {k: matrices(fits, x, (seed + 40, seed + 41)) for k, x in data.items()}
            view = first
        else:
            view = {k: recalibrate(first[k], fits, x) for k, x in data.items()}
        yield identity(key, (t, u, a), fits), view


def regressions(view, n):
    """Expose the exact same fixed designs to the 049 assessment."""
    z, b, o, sh = view["source"]
    for name, j, penalty in (("base", None, .05), ("order", -1, .05),
                             ("base_strong", None, .5), ("order_strong", -1, .5),
                             *((f"shuffle{i}", i, .05) for i in range(8))):
        def features(block):
            _, bb, oo, ss = block
            return bb if j is None else np.column_stack((bb, oo if j == -1 else ss[:, :, j]))
        test = features(view["test"]).mean(axis=0)
        shifts = np.stack([features(view[h]).mean(axis=0) - test for h in HORIZONS[:2]])
        yield name, features((z[:n], b[:n], o[:n], sh[:n])), shifts, penalty


def ridge(x, d, shifts, penalty):
    if penalty == .05:
        return diag.ridge_delta(x, d, shifts)
    n = len(d)
    mu, sd = diag._scaled(x, np.full(n, 1. / n))
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + penalty * n * np.eye(z.shape[1]), z.T @ (d - d.mean()))
    return np.array([np.sum((row / sd) * beta) for row in shifts])


def predict(view, validation, new):
    """Inputs contain mature labels and feature matrices only."""
    n = len(validation.y)
    z = view["source"][0][:n]
    d = diag.conditional(z, validation.y)
    results = {name: ridge(x, d, shifts, penalty)
               for name, x, shifts, penalty in regressions(view, n)}
    x = np.column_stack((diag.quadratic(validation.X), z))
    predicted = []
    for period in ("test", *HORIZONS[:2]):
        u = view[period][0]
        target = np.column_stack((diag.quadratic(new[period]), u))
        p = expit(diag.logistic(x, validation.y, target))
        predicted.append(diag.conditional(u, p).mean())
    results.update(zero=np.zeros(2), plugin=np.subtract(predicted[1:], predicted[0]))
    return [{k: v[j] for k, v in results.items()} for j in (0, 1)]


def job(key):
    past = fc.past(48, key)
    future = ec.new_x(fc.seed(48, key), blind=True)
    new = {h: future[h] for h in ("test", *HORIZONS[:2])}
    hashes = {k: digest(v) for k, v in future.items()}
    if hashes["far"] != hashes["joint"]:
        raise ValueError("Paired future X mismatch")
    rows = []
    for ident, view in views(key, past, new):
        for n in fc.LEVELS:
            predictions = predict(view, fc.prefix(past["validation"], n), new)
            for h, j in zip(HORIZONS, (0, 1, 1), strict=True):
                rows.append(dict(**ident, diag_n=n, horizon=h, test_x=hashes["test"],
                                 target_x=hashes[h], **predictions[j]))
    return rows


def lock(folder, stage, sources, records, write):
    data = c.packed(records)
    metadata = dict(inputs=sources, histories=len(fc.keys(stage)), predictions=len(records),
                    files={FROZEN[0]: sha256(data).hexdigest()})
    arc.write_or_check(folder / FROZEN[0], data, write)
    arc.write_or_check(folder / FROZEN[1], c.encode(metadata), write)


def read(folder):
    rows = c.table(folder / FROZEN[0])
    lock(folder, 48, inputs(), rows, False)
    check_blind(rows, fc.keys(48), HORIZONS, fc.CELLS, (("far", "joint"),))
    return rows


def run(folder, mode, jobs):
    snapshot = inputs()
    if mode != "verify":
        write = mode == "seal"
        if write and any((folder / f).exists() for f in FROZEN):
            raise FileExistsError("Use a fresh folder")
        rows = [r for batch in arc.parallel(job, fc.keys(48), jobs) for r in batch]
        check_blind(rows, fc.keys(48), HORIZONS, fc.CELLS, (("far", "joint"),))
        if snapshot != inputs():
            raise ValueError("Forecast inputs changed")
        lock(folder, 48, snapshot, rows, write)
    print("048", mode, "verified", len(read(folder)), "forecasts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/048"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
