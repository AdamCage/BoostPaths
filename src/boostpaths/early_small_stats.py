"""047. Paired, stratified small-sample comparisons on the sealed panel."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import early_archive as arc, early_core as ec, early_scoring as scoring
from . import early_small as sm, early_small_forecast as frozen, early_small_reveal as reveal
from . import temporal_core as c


def resample():
    # Keep the same world and replicate indices across all eight designs.
    idx = np.random.default_rng(47001).integers(32, size=(20000, 3, 32))
    return (idx + 32 * np.arange(3)[None, :, None]).reshape(20000, 96)


def estimates(x, ids, *, root=False):
    x = np.asarray(x, float)
    if x.shape != (96,) or not np.isfinite(x).all():
        raise ValueError("Invalid history vector")
    draws = np.r_[x.mean(), x[ids].mean(axis=1)]
    return np.sqrt(draws) if root else draws


def interval(x):
    low, high = np.quantile(x[1:], [.025, .975])
    return dict(low=low, high=high)


def primary(by_size):
    comparisons = []
    for field in ("spread_fixed_free", "restriction_gain", "order_gain"):
        small, large = (by_size[n][field] for n in (1000, 10000))
        diff = small - large
        bound = np.quantile(diff[1:], .05 / 3)
        comparisons.append(dict(contrast=field, small=small[0], large=large[0], delta=diff[0],
                                lower=bound, **interval(diff), passed=int(bound > 0)))
    return comparisons


def model_row(k, p, h, metrics, gaps):
    blocks = {period: metrics[*k, p, period] for period in reveal.PERIODS}
    g = gaps[*k, p, h]
    out = {name: float(value) for name, value in g.items()
           if name not in ("world", "rep", "mode", "n", "profile", "horizon")}
    for label, period in zip(("train", "validation", "test", "holdout"), (*c.PERIODS, h),
                             strict=True):
        if float(blocks[period]["loss"]) != out[label]:
            raise ValueError("Gap table inconsistent with loss")
    for period in ("train", "within", "audit", "validation", "test", h):
        prefix = "H" if period == h else period
        for field in ("loss", "auc", "calibration", "brier", "events", "rows", "C", "Cpi",
                      "C_relative", "A", "C_local", "rate", "predicted"):
            out[prefix + "_" + field] = float(blocks[period][field])
    out.update(spread_fixed=np.std([out[q] for q in ("train", "audit_loss", "test", "holdout")]),
               fixed_optimism=out["audit_loss"] - out["train"],
               fixed_auc_gap=out["train_auc"] - out["audit_auc"])
    return out


def describe(rows):
    record = {}
    for name in rows[0]:
        x = np.array([r[name] for r in rows])
        valid = np.isfinite(x)
        if not valid.all() and "auc" not in name:
            raise ValueError(f"Unexpected missing {name}")
        record[name] = x[valid].mean() if valid.any() else np.nan
        if "auc" in name:
            record[name + "_available"] = int(valid.sum())
    return record


def compare(group, info, source, ids, errors):
    rmse = {}
    for world in ("all", *ec.WORLDS):
        part = group if world == "all" else [r for r in group if r["world"] == world]
        for method in scoring.METHODS:
            stats, mse = scoring.errors(part, source, method)
            errors.append(dict(**info, world=world, source=source, method=method,
                               histories=len(part), **stats))
            if world == "all" and method in ("order", "base"):
                rmse[method] = estimates(mse, ids, root=True)
    return rmse["base"] - rmse["order"]


def sensitivity(group, source):
    """Exploratory only. Decompose MSE gains and omit one complete history at a time."""
    truth, base, order = (np.array([float(r[k]) for r in group])
                          for k in (source, "base", "order"))
    mse = np.square(np.column_stack((base, order)) - truth[:, None])
    diff = mse[:, 0] - mse[:, 1]
    loo = np.sqrt((mse.sum(axis=0) - mse) / (len(group) - 1))
    gains = loo[:, 0] - loo[:, 1]
    variance = base.var() - order.var()
    covariance = 2 * np.mean((order - base) * (truth - truth.mean()))
    bias = (base - truth).mean()**2 - (order - truth).mean()**2
    if not np.isclose(variance + covariance + bias, diff.mean(), atol=1e-14, rtol=0.):
        raise ArithmeticError("MSE decomposition failed")
    return dict(order_wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                min_leave_one_out=gains.min(), max_leave_one_out=gains.max(),
                sd_target=truth.std(), sd_base=base.std(), sd_order=order.std(),
                correlation_base=np.corrcoef(base, truth)[0, 1],
                correlation_order=np.corrcoef(order, truth)[0, 1],
                mse_gain=diff.mean(), variance_term=variance, covariance_term=covariance,
                squared_bias_term=bias)


def analyze(folder):
    panel, metrics, gaps = reveal.read(folder)
    ids = resample()
    means, gains, errors, tests, effects = [], [], [], [], []
    by_size, exploratory = {}, []
    for mode, n, h in product(sm.MODES, sm.SIZES, sm.HORIZONS):
        info = dict(mode=mode, n=n, horizon=h)
        group = [r for r in panel if r["mode"] == mode and int(r["n"]) == n and r["horizon"] == h]
        keys = [frozen.key(r) for r in group]
        if keys != [(w, i, mode, n) for w in ec.WORLDS for i in range(32)]:
            raise ValueError("Mismatched bootstrap order")
        main = mode == "budget" and h == "far"
        data = {}
        for profile in ec.PROFILES:
            data[profile] = [model_row(k, profile, h, metrics, gaps) for k in keys]
            means.append(dict(**info, profile=profile, **describe(data[profile])))
        fixed = {}
        for field in ("spread_fixed", "spread", "absolute", "auc_gap", "fixed_optimism",
                      "test", "holdout", "H_auc", "abs_bias"):
            free, conservative = [np.array([r[field] for r in data[p]]) for p in ec.PROFILES]
            difference = estimates(free - conservative, ids)
            effects.append(dict(**info, field=field, free_minus_conservative=difference[0],
                                **interval(difference)))
            if main and field == "spread_fixed":
                fixed["spread_fixed_free"] = estimates(free, ids)
                fixed["restriction_gain"] = difference
        for source in scoring.SOURCES:
            gain = compare(group, info, source, ids, errors)
            gains.append(dict(**info, source=source, gain=gain[0], **interval(gain)))
            exploratory.append(dict(**info, source=source, **sensitivity(group, source)))
            if main and source == "expected":
                fixed["order_gain"] = gain
                if n == 1000:
                    tests.extend(scoring.decisions(group, source, ids))
        if main:
            by_size[n] = fixed
    if len(tests) != 10:
        raise ValueError("Expected five controls and two criteria each")
    summary = dict(histories=96, fits=16 * len(sm.keys()), forecasts=len(panel),
                   primary=primary(by_size), practical_1000=all(t["passed"] for t in tests),
                   count_passed=sum(t["passed"] for t in tests),
                   excluded=any(t["excluded"] for t in tests), criteria=tests)
    tables = {"means.csv": means, "errors.csv": errors, "gains.csv": gains,
              "profile_differences.csv": effects, "criteria.csv": tests,
              "exploratory.csv": exploratory}
    return {**{k: c.csv_bytes(rows) for k, rows in tables.items()},
            "summary.json": c.encode(summary)}


def run(folder, mode):
    modules = ("early_small_reveal", "early_small_stats", "early_scoring")
    inputs = {**frozen.inputs(), **{f"src/boostpaths/{m}.py": c.digest(
        f"src/boostpaths/{m}.py") for m in modules}}
    outputs = analyze(folder)
    for name, data in outputs.items():
        arc.write_or_check(folder / name, data, mode == "analyze")
    arc.manifest(47, folder, inputs, (*frozen.FROZEN, *reveal.FILES, *outputs), mode == "analyze")
    print("047", mode, "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("analyze", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/047"))
    args = cli.parse_args()
    run(args.out, args.mode)
