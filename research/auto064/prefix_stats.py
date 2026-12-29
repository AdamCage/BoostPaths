"""Prespecified family and compression sensitivities, with CPU-matched comparisons."""

import argparse

import pandas as pd
from analysis64 import D, compare, pair_table, save, stop

SKIP = {
    "dev": ["mushroom", "tictactoe", "votes", "chess"],
    "new": ["optdigits", "student", "balance", "concrete"],
    "external": ["smokeban", "caravan", "datacar"],
    "further": ["autobi", "charity"],
}
FAMILY = {
    "ames": "real_estate",
    "windsor": "real_estate",
    "jtrain2": "employment",
    "jobs": "employment",
}


def evaluate(tag):
    z = pd.read_csv(D / (tag + "_curve.csv.gz"))
    f = stop(z, "cpu1000")
    complete = f.groupby(["panel", "task"]).timeout.sum() == 0
    ready = set(complete[complete].index)
    for rule, mode, other, p in pair_table(
        z, {"cpu1000": f}, "PrefixPair", ["Gate", "GateFull", "CatFull", "CatPath"]
    ):
        if mode == "complete":
            continue
        for panel, block in p.groupby("panel"):
            for cut in [
                "all",
                "complete12",
                "filtered",
                "first3",
                "last3",
                "family",
                "family_filtered",
            ]:
                if cut.startswith("family") and panel != "further":
                    continue
                q = block
                if cut == "complete12":
                    q = q.loc[
                        q.task.isin([task for group, task in ready if group == panel])
                    ]
                elif cut.endswith("filtered"):
                    q = q[~q.task.isin(SKIP[panel])]
                elif cut == "first3":
                    q = q[q.repeat < 3]
                elif cut == "last3":
                    q = q[q.repeat >= 3]
                for n in (0, 64, 128):
                    obs = q if n == 0 else q[q.B == n]
                    if n == 0:
                        obs = obs[obs.groupby("task").B.transform("nunique") == 2]
                    tasks = (
                        obs.groupby(["task", "B"])[["loss_x", "loss_y"]]
                        .mean()
                        .groupby(level="task")
                        .mean()
                    )
                    if cut.startswith("family"):
                        tasks = tasks.rename(index=FAMILY).groupby(level=0).mean()
                    if len(tasks) < 2:
                        continue
                    a, b = tasks.loss_x, tasks.loss_y
                    comp = compare(
                        a,
                        b,
                        0.975
                        if n == 0 and panel == "dev" and other in ("Gate", "CatPath")
                        else 0.95,
                    )
                    worst_loo = max(
                        compare(a.drop(key), b.drop(key), comp["level"])["hi"]
                        for key in a.index
                    )
                    yield {
                        "panel": panel,
                        "scope": mode,
                        "slice": cut,
                        "other": other,
                        "B": n,
                        "splits": len(obs),
                        **comp,
                        "relative_win_pct": 100 * (1 - a.mean() / b.mean()),
                        "max_loo_hi": worst_loo,
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--group", choices=["prefix", "further"], default="prefix")
    args = p.parse_args()
    save(args.group + "_sensitivity", pd.DataFrame(evaluate(args.group)), args.check)
