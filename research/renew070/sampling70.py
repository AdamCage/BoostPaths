"""Descriptive decomposition conditional on the panel of 98 real tasks."""

import argparse

import numpy as np
import pandas as pd
from analysis70 import HERE, SPLIT, compare, load, output, stop

TARGETS = (
    ("Pursuit", "Gate"),
    ("Pursuit", "CatWide"),
    ("Pursuit", "Off"),
    ("Pursuit", "Probe"),
    ("Off", "Gate"),
    ("Off", "CatWide"),
)


def observations():
    z, _, cap = load("transfer")
    g = stop(z, "cpu", cap).pivot(index=SPLIT, columns="model", values="loss")
    assert len(g) == 784 and np.isfinite(g).all().all()
    table = g.groupby(level=["task", "repeat"]).mean()
    assert len(table) == 392 and table.groupby(level=0).size().eq(4).all()
    curves = []
    main = pd.read_csv(HERE / "transfer_tasks.csv").query(
        "panel=='all' and rule=='cpu' and scope=='normal' and metric=='loss' and B==0"
    )
    for a, b in TARGETS:
        frame = (table[a] - table[b]).unstack()
        assert list(frame.columns) == list(range(4))
        if a == "Pursuit":
            check = main[main.other.eq(b)].set_index("task").reindex(frame.index)
            np.testing.assert_allclose(
                frame.mean(axis=1), check.delta, rtol=0, atol=1.0e-12
            )
        curves.append(frame.to_numpy())
    return np.stack(curves, axis=2), frame.index


def decomposition(values, index):
    n, r, _ = values.shape
    for j, (a, b) in enumerate(TARGETS):
        d = values[:, :, j]
        x = d.mean(axis=1)
        within = d.var(axis=1, ddof=1).mean()
        total = x.var(ddof=1)
        conditional = within / (r * n)
        random_tasks = total / n
        deleted = (d.sum() - d.sum(axis=0)) / (n * (r - 1))
        yield {
            "left": a,
            "right": b,
            "mean": x.mean(),
            "within_var": within,
            "task_mean_var": total,
            "se_conditional": np.sqrt(conditional),
            "se_tables": np.sqrt(random_tasks),
            "fraction": conditional / random_tasks,
            "loo_low": deleted.min(),
            "loo_high": deleted.max(),
            "always_won": (d < -1.0e-12).all(axis=1).sum(),
            "always_lost": (d > 1.0e-12).all(axis=1).sum(),
            "wins_on_average": (x < -1.0e-12).sum(),
            "most_variable": index[d.var(axis=1).argmax()],
        }


def separate(values, index):
    zero = pd.Series(0.0, index=index)
    for j, (a, b) in enumerate(TARGETS):
        for i in range(4):
            q = pd.Series(values[:, i, j], index=index)
            stats = compare(q, zero)
            yield {
                "left": a,
                "right": b,
                "repeat": i,
                **{
                    k: stats[k] for k in ["estimate", "lo", "hi", "wins", "ties", "bad"]
                },
            }


def resample(values):
    rng = np.random.default_rng(700601)
    n, r, _ = values.shape
    means = values.mean(axis=1)
    for design in ("one", "four", "tables"):
        blocks = []
        for _ in range(100):
            if design == "tables":
                draws = rng.integers(n, size=(200, n))
                draws = means[draws].mean(axis=1)
            else:
                size = 1 if design == "one" else r
                ix = rng.integers(r, size=(200, n, size))
                draws = values[np.arange(n)[None, :, None], ix, :].mean(axis=(1, 2))
            blocks.append(draws)
        sim = np.vstack(blocks)
        assert sim.shape == (20000, len(TARGETS))
        for j, (a, b) in enumerate(TARGETS):
            q = sim[:, j]
            subset = sim[:, [0, 1] if a == "Pursuit" else [4, 5]]
            expected = values[:, :, j].mean()
            assert abs(q.mean() - expected) < 6 * q.std() / np.sqrt(len(q))
            low, mid, high = np.quantile(q, [0.025, 0.5, 0.975])
            yield {
                "design": design,
                "left": a,
                "right": b,
                "lo": low,
                "median": mid,
                "hi": high,
                "sd": q.std(ddof=1),
                "negative": (q < 0).mean(),
                "both": (subset < 0).all(axis=1).mean(),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    x, index = observations()
    output(pd.DataFrame(decomposition(x, index)), "sampling_variance", args.check)
    output(pd.DataFrame(separate(x, index)), "sampling_each", args.check)
    output(pd.DataFrame(resample(x)), "sampling_resample", args.check)
