"""Post hoc empirical limits for a selector of already fitted whole ensembles."""

import argparse

import numpy as np
import pandas as pd
from analysis69 import HERE, SPLIT, load, output, stop


def benchmark():
    z, _, cap = load("transfer")
    by_cpu = (
        stop(z, "cpu", cap)
        .pivot(index=SPLIT, columns="model", values="loss")
        .sort_index()
    )
    aligned = pd.read_csv(HERE / "transfer_replay.csv").set_index(SPLIT).sort_index()
    assert len(by_cpu) == len(aligned) == 588
    assert by_cpu.index.is_unique and aligned.index.equals(by_cpu.index)
    assert not by_cpu.isna().any().any()
    assert by_cpu.groupby(level="task").size().eq(6).all()
    np.testing.assert_allclose(by_cpu.Probe, aligned.Probe, rtol=0, atol=1e-12)

    methods = ["Off", "Probe", "Smooth", "Force"]
    for pool, frame, choices in [
        ("cpu2", by_cpu, methods[:2]),
        ("cpu4", by_cpu, methods),
        ("cpu7", by_cpu, methods + ["Fresh", "Always", "Blend"]),
        ("matched5", aligned, methods + ["Binary"]),
    ]:
        for b in [0, 64, 128]:
            mask = by_cpu.index.get_level_values("B").isin([b] if b else [64, 128])
            x = frame.loc[mask, choices]
            controls = by_cpu.loc[mask, ["Gate", "CatWide"]].mean()
            assert np.isfinite(x).all().all()
            previous = np.inf
            for unit, names in [
                ("constant", None),
                ("task", ["task"]),
                ("task_size", ["task", "B"]),
                ("split", SPLIT),
            ]:
                if names is None:
                    best = x.mean().min()
                else:
                    grouped = x.groupby(level=names)
                    assert grouped.size().nunique() == 1
                    best = grouped.mean().min(axis=1).mean()
                assert best <= previous + 1e-12
                previous = best
                if unit == "split":
                    assert abs(best - x.min(axis=1).mean()) < 1e-12
                yield {
                    "pool": pool,
                    "B": b,
                    "unit": unit,
                    "splits": len(x),
                    "minimum": best,
                    "gain_over_probe": x.Probe.mean() - best,
                    "gain_over_off": x.Off.mean() - best,
                    "pct_gate": 100 * (1 - best / controls.Gate),
                    "pct_cat": 100 * (1 - best / controls.CatWide),
                    "goal_2pct": 0.98 * controls.min(),
                    "shortfall": best - 0.98 * controls.min(),
                }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output(pd.DataFrame(benchmark()), "transfer_limits", args.check)
