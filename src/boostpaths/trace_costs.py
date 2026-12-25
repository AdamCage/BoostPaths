"""Post-protocol decomposition of local score changes on 055 states."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path
import numpy as np

from .stump_study import csv_bytes

KEY = ("world", "repeat", "source", "tree")


def key(row, prefix=""):
    return (
        *(row[k] for k in KEY),
        row[prefix + "node"],
        row[prefix + "feature"],
        row[prefix + "bin_id"],
    )


def table(out):
    with gzip.open(out / "decisions.csv.gz", "rt", encoding="ascii", newline="") as src:
        eligible = [
            r
            for r in csv.DictReader(src)
            if r["active"] == "1" and r["policy"] != "standard" and r["base_stop"] == "0"
        ]
    wanted = {key(r, "base_") for r in eligible}
    costs = {}
    with gzip.open(out / "edges.csv.gz", "rt", encoding="ascii", newline="") as src:
        for edge in csv.DictReader(src):
            k = key(edge)
            if k in wanted:
                if k in costs:
                    raise ValueError(f"Duplicate edge {k}")
                costs[k] = {p: float(edge["cost_" + p]) for p in ("history", "zero", "shuffle")}
    results = []
    for policy in ("history", "zero", "shuffle"):
        groups = defaultdict(list)
        for r in eligible:
            if r["policy"] == policy:
                groups["all"].append(r)
                if r["state"] != "0":
                    groups["child"].append(r)
                elif r["base_repeat_root"] == "1":
                    groups["root_repeat"].append(r)
                else:
                    groups["root_new"].append(r)
        for kind, group in groups.items():
            raw = np.array([float(r["base_raw"]) for r in group])
            cost = np.array([costs[key(r, "base_")][policy] for r in group])
            changes = np.array([r["change"] != "same" for r in group])
            stops = np.array([r["change"] == "stop" for r in group])
            different = [r for r in group if r["change"] not in ("same", "stop")]
            new_cost = np.array([float(r["cost"]) for r in different])
            old_cost = cost[changes & ~stops]
            losses = np.array([float(r["raw_gap"]) for r in different])
            if (
                np.any(raw <= 0)
                or np.any(cost < 0)
                or np.any(new_cost < 0)
                or np.any(old_cost - new_cost < losses - 1e-10)
                or np.any(cost[stops] < raw[stops] - 1e-10)
            ):
                raise ValueError("Invalid nonnegative split cost decomposition")
            results.append(
                dict(
                    policy=policy,
                    group=kind,
                    states=len(group),
                    changes=int(changes.sum()),
                    zero_base=int((cost == 0).sum()),
                    zero_base_changed=int(((cost == 0) & changes).sum()),
                    mean_cost=cost.mean(),
                    median_cost_ratio=np.median(cost / raw),
                    stops=int(stops.sum()),
                    replaced=len(different),
                    new_zero=int((new_cost == 0).sum()),
                    mean_saved_cost=(old_cost - new_cost).mean() if len(different) else None,
                    mean_raw_gap=losses.mean() if len(different) else None,
                )
            )
    return csv_bytes(results)


if __name__ == "__main__":
    root = Path("results/055")
    (root / "costs.csv").write_bytes(table(root))
