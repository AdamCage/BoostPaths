"""Predeclared exclusions, family weights and repeat-wise descriptive results."""

import argparse

import pandas as pd
from analysis68 import HERE, compare, load, output, stop
from decompose68 import load as task_means
from panel68 import CITIES, CIVIC2, HUMAN, TEMPORAL


def checks():
    panel = pd.read_csv(HERE / "panel_stats.csv").set_index("task")
    excluded = {
        "no_civic2": CIVIC2,
        "no_temporal": TEMPORAL,
        "no_sex": HUMAN,
        "no_registers": [*panel[panel.panel == "civic"].index, *CITIES],
    }
    groups = panel.family
    portals = groups.copy()
    civic = pd.read_csv(HERE / "civic_stats.csv").set_index("task")
    world = pd.read_csv(HERE / "world_sources.csv").set_index("task")
    for k in panel.index:
        if k in civic.index:
            portals.loc[k] = civic.loc[k, "portal"]
        if k in CITIES:
            portals.loc[k] = world.loc[k, "provider"]
    for b in (0, 64, 128):
        scores = task_means("external", b)
        frames = {"all": scores, "groups": scores.groupby(groups).mean()}
        frames["portals"] = scores.groupby(portals).mean()
        for name, drop in excluded.items():
            f = scores.loc[~scores.index.isin(drop)]
            frames[name] = f
            frames[name + "_groups"] = f.groupby(groups).mean()
        for scope, frame in frames.items():
            for other in scores.columns.drop("Blend"):
                level = 0.975 if other in ("Gate", "CatWide") else 0.95
                yield {
                    "scope": scope,
                    "B": b,
                    "other": other,
                    **compare(frame.Blend, frame[other], level),
                }


def by_family():
    f = pd.read_csv(HERE / "families.csv").set_index("task")
    for b in (0, 64, 128):
        scores = task_means("external", b)
        for group, frame in scores.groupby(f.family):
            for other in scores.columns.drop("Blend"):
                yield {
                    "family": group,
                    "tasks": len(frame),
                    "B": b,
                    "other": other,
                    "left": frame.Blend.mean(),
                    "right": frame[other].mean(),
                    "delta": (frame.Blend - frame[other]).mean(),
                }


def by_repeat():
    z, methods, cap = load("external")
    points = stop(z, "cpu", cap)
    for k, g in points.groupby("repeat"):
        for b in (0, 64, 128):
            f = g if not b else g[g.B == b]
            scores = f.groupby(["task", "model"]).loss.mean().unstack()
            for other in methods[1:]:
                yield {
                    "repeat": k,
                    "B": b,
                    "other": other,
                    **compare(scores.Blend, scores[other]),
                }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for name, rows in [
        ("sensitivity", checks),
        ("blocks", by_family),
        ("repeats", by_repeat),
    ]:
        output(pd.DataFrame(rows()), "external_" + name, args.check)
