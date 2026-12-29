"""063. Descriptive paired uncertainty on public tasks, with all four splits retained."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def results():
    runs = pd.read_csv(HERE / "reuse_runs.csv")
    runs = (
        runs[runs.panel == "real"].set_index(["n", "task", "rep", "mode"]).sort_index()
    )
    out = []
    for n in (128, 2048):
        records = runs.xs(n)
        ref = records.xs("exact", level="mode")
        for method in ("fixed_delta", "fresh_delta"):
            models = records.xs(method, level="mode")
            pd.testing.assert_index_equal(models.index, ref.index)
            delta = models.loss - ref.loss
            by_task = delta.groupby("task").mean()
            exceed = (models.loss - 1.001 * ref.loss).groupby("task").mean()
            assert len(by_task) == (8 if n == 128 else 5)
            half = t.ppf(0.975, len(by_task) - 1) * by_task.sem()
            upper = exceed.mean() + t.ppf(0.975, len(exceed) - 1) * exceed.sem()
            worst = delta.idxmax()
            out.append(
                {
                    "n": n,
                    "mode": method,
                    "mean": by_task.mean(),
                    "lo": by_task.mean() - half,
                    "hi": by_task.mean() + half,
                    "upper_excess": upper,
                    "wins": (by_task < 0.0).sum(),
                    "sources": len(by_task),
                    "tasks_within": (exceed <= 0.0).sum(),
                    "within": (models.loss <= 1.001 * ref.loss).sum(),
                    "splits": len(delta),
                    "worst_task": worst[0],
                    "worst_rep": worst[1],
                    "worst_delta": delta.max(),
                    "median_first_difference": models.first_difference.replace(
                        0, np.nan
                    ).median(),
                    "peak_cache": models.cache_bytes.max(),
                }
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    table = results()
    path = HERE / "reuse_effects.csv"
    if args.build:
        table.to_csv(path, index=False, float_format="%.17g")
    pd.testing.assert_frame_equal(
        table,
        pd.read_csv(path),
        check_dtype=False,
        check_exact=False,
        atol=1.0e-12,
        rtol=1.0e-10,
    )
    print(table.to_string(index=False))
