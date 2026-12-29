"""One-process synthetic fit time check. See catwide65_plan.md."""

import csv
import time
from itertools import product
from pathlib import Path

import catwide65
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

# catwide65 adds the path of the original 064 control.
import catpath  # isort: skip

KEY = 650225
OUTPUT = Path(__file__).with_name("catwide65_cost.csv")


def measure(name, b, p, kind, repeat):
    rng = np.random.default_rng([KEY, b, p, int(kind == "binary"), repeat])
    mat = rng.normal(size=(b + 128, p))
    if kind == "binary":
        mat = (mat > 0).astype(float)
    x, query = mat[:b], mat[b:]
    y = rng.permutation(np.arange(b) % 2)
    seed = int(rng.integers(1 << 30))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
    method = {"CatPath": catpath, "CatWide": catwide65}[name]
    w0 = time.perf_counter_ns()
    c0 = time.process_time_ns()
    m = method.fit(x, y, folds, seed)
    cpu = time.process_time_ns() - c0
    wall = time.perf_counter_ns() - w0
    w0 = time.perf_counter_ns()
    c0 = time.process_time_ns()
    z = m.decision_function(query)
    pred = time.process_time_ns() - c0
    elapsed = time.perf_counter_ns() - w0
    assert np.isfinite(z).all() and z.shape == (128,)
    assert m.fitted.tree_count_ == method.STEPS[-1]
    if name == "CatWide":
        assert m.fit_count_ == 4
    return {
        "model": name,
        "B": b,
        "p": p,
        "kind": kind,
        "repeat": repeat,
        "seed": seed,
        "fit_ns": cpu,
        "wall_ns": wall,
        "pred_ns": pred,
        "query_ns": elapsed,
    }


def main():
    jobs = [
        (name, b, p, kind, r)
        for b, p, kind, r in product(
            (64, 128), (90, 128, 256, 384, 590), ("normal", "binary"), range(3)
        )
        for name in (("CatWide", "CatPath") if r == 0 else ("CatWide",))
    ]
    np.random.default_rng(KEY).shuffle(jobs)
    with (
        threadpool_limits(limits=1),
        OUTPUT.open("w", newline="", encoding="utf-8") as f,
    ):
        for name in ("CatWide", "CatPath"):
            measure(name, 64, 12, "normal", 4)
        for i, j in enumerate(jobs, 1):
            row = measure(*j)
            if i == 1:
                out = csv.DictWriter(f, fieldnames=row)
                out.writeheader()
            out.writerow(row)
            f.flush()
            if i % 10 == 0:
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
