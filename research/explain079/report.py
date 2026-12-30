"""079. Recompute the task summaries from logit changes and attributions."""

import numpy as np
import pandas as pd

from research.hybrid071.analyze import interval
from . import attribution as a


METHODS = ("pulse", "trees", "catboost", "lightgbm", "xgboost")
SEEDS = (71031, 71034)
METRICS = ("fraction90", "top3", "signed_top3", "mask_win", "half_top3")


def _array(row, key, shape):
    values = np.asarray(row[key], dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid {key} in {row['task']}/{row['model']}")
    return values


def summarize(row):
    n, g = a.N_TEST, row["groups"]
    own = row["model"] in ("pulse", "trees")
    halves = _array(row, "halves", (n, 2, g))
    phi = halves.mean(axis=1)
    f = _array(row, "f", (n,))
    base = _array(row, "base", (4,))
    changes = _array(row, "changes", (n, 4, 18 if own else 17))
    if (changes < 0).any():
        raise ValueError("Invalid deletion changes")
    error = float(np.abs(halves.sum(axis=2) + base.mean() - f[:, None]).max())
    if error > 1e-8:
        raise ValueError("Common decomposition mismatch")
    fraction, active = a.compactness(phi)
    overlap, _, eligible = a.stability(halves[:, 0], halves[:, 1])
    mask, effect, random = a.mask_scores(changes)
    parts = ("fit", "common", "mask", "native") if own else ("fit", "common", "mask")
    times = {f"{part}_{key}": row[f"{part}_{key}"] for part in parts for key in ("cpu", "wall")}
    if not all(np.isfinite(t) and t >= 0 for t in times.values()):
        raise ValueError("Invalid CPU time")
    out = dict(fraction90=fraction, active90=active, half_top3=overlap, half_rows=eligible,
               mask_win=mask, mask_change=effect, random_change=random, max_error=error, **times)
    if own:
        native = _array(row, "native", (n, g))
        origin = _array(row, "native_base", (4,))
        err = float(np.abs(native.sum(axis=1) + origin.mean() - f).max())
        gap = float(np.abs(origin - base).max())
        if max(err, gap) > 1e-8:
            raise ValueError("Native decomposition mismatch")
        hit, signed, count = a.stability(native, phi)
        ratio = np.abs(native - phi).sum() / np.abs(phi).sum()
        out.update(native_error=err, base_error=gap, native_agree=hit, native_signed=signed,
                   native_rows=count, native_l1=float(ratio), native_mask_win=a.mask_scores(changes, 17)[0],
                   native_fraction90=a.compactness(native)[0])
    return out, phi


def tables(rows, tasks, version):
    expected = {(task, seed, name) for task in tasks for seed in SEEDS for name in METHODS}
    seen, designs, inner = {}, {}, {}
    for row in rows:
        task, seed, name = key = row["task"], row["seed"], row["model"]
        if key not in expected or key in seen or row["version"] != version:
            raise ValueError(f"Unexpected record {key}")
        shape = (row["n_train"], row["width"], row["groups"], row["data_hash"])
        if designs.setdefault(task, shape) != shape:
            raise ValueError(f"Unpaired references or permutations on {task}")
        if inner.setdefault((task, seed), row["inner_hash"]) != row["inner_hash"]:
            raise ValueError(f"Unpaired inner split on {task}/{seed}")
        w = _array(row, "weights", (2,))
        if (w < 0).any() or abs(w.sum() - 1) > 1e-10 or (_array(row, "rounds", (2,)) < 1).any():
            raise ValueError(f"Invalid path settings on {key}")
        seen[key] = row
    if set(seen) != expected:
        raise ValueError(f"Missing {len(expected - set(seen))} runs")
    per_task = []
    for task in tasks:
        size, width, g, _ = designs[task]
        for name in METHODS:
            first, second = [seen[task, seed, name] for seed in SEEDS]
            metrics, phi = summarize(first)
            more, other = summarize(second)
            overlap, signed, count = a.stability(phi, other)
            result = dict(task=task, model=name, n_train=size, width=width, groups=g,
                          top3=overlap, signed_top3=signed, top3_rows=count)
            for key, value in metrics.items():
                result[key] = max(value, more[key]) if key.endswith("error") else (value + more[key]) / 2
            if "native" in first:
                n1, n2 = np.array(first["native"]), np.array(second["native"])
                result["native_top3"], _, result["native_top3_rows"] = a.stability(n1, n2)
            per_task.append(result)
    frame = pd.DataFrame(per_task)
    numeric = frame.drop(columns=["task", "n_train", "width", "groups"])
    agg = {k: "max" if k.endswith("error") else "mean" for k in numeric.columns if k != "model"}
    summary = numeric.groupby("model", as_index=False, sort=False).agg(agg)
    paired = []
    if len(tasks) >= 2:
        for metric in METRICS:
            pivot = frame.pivot(index="task", columns="model", values=metric)
            for name in METHODS[1:]:
                diff = pivot["pulse"] - pivot[name]
                lo, hi = interval(diff, 0.95)
                paired.append(dict(metric=metric, competitor=name, tasks=len(tasks), delta=diff.mean(),
                                   low=lo, high=hi, lower=int((diff < -a.EPS).sum()),
                                   higher=int((diff > a.EPS).sum())))
    return frame, summary, pd.DataFrame(paired)


def report(rows, tasks, version, root, *, build=False, pilot=False):
    frame, summary, paired = tables(rows, tasks, version)
    print(summary.round(6).to_string(index=False))
    if pilot:
        return
    for name, result in (("tasks", frame), ("summary", summary), ("effects", paired)):
        payload = result.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = root / (name + ".csv")
        if build:
            target.write_bytes(payload)
        elif target.read_bytes() != payload:
            raise ValueError(f"Recalculation mismatch for {name}")
