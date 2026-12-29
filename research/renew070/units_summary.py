"""Descriptive weights and coverage statistics. Python standard library only."""

import itertools
from collections import Counter

import units_groups as config


def load(name):
    return config.read(f"renew070/{name}.csv")


def summaries():
    tasks = load("units_sources")
    transfer = tasks[:98]
    pilot = tasks[98:]
    counts = {
        name: Counter(r[name] for r in transfer)
        for name in ("task", "family69", "theme", "group")
    }
    shared = Counter(r["group"] for r in pilot)
    weights = []
    summary = []
    for r in transfer:
        weights.append(
            dict(
                task=r["task"],
                group=r["group"],
                pilot_related=shared[r["group"]],
                **{
                    name + "_weight": 1 / (len(bins) * bins[r[name]])
                    for name, bins in counts.items()
                },
            )
        )
    for name, bins in counts.items():
        w = [r[name + "_weight"] for r in weights]
        summary.append(
            {
                "unit": name,
                "groups": len(bins),
                "largest": max(bins.values()),
                "singletons": sum(v == 1 for v in bins.values()),
                "minimum": min(w),
                "maximum": max(w),
                "inverse_weight_concentration": 1 / sum(x * x for x in w),
                "civic_frame_weight": sum(
                    r[name + "_weight"] for r in weights if r["group"] == "civic_frame"
                ),
                "related_weight": sum(
                    r[name + "_weight"] for r in weights if r["pilot_related"] > 0
                ),
            }
        )
    matrices = load("units_matrices")
    pairs = load("units_pairs")

    def scope(a, b):
        if a["panel"] == b["panel"] == "pilot":
            return "pilot"
        return "cross" if "pilot" in (a["panel"], b["panel"]) else "transfer"

    combinations = Counter(scope(a, b) for a, b in itertools.combinations(matrices, 2))
    match = []
    for label in ("transfer", "cross", "pilot"):
        rows = [r for r in pairs if r["scope"] == label]
        match.append(
            {
                "scope": label,
                "all_pairs": combinations[label],
                "equal_width": len(rows),
                "any_overlap": sum(int(r["shared_x"]) > 0 for r in rows),
                "same_set": sum(int(r["same_set"]) for r in rows),
                "same_rows": sum(int(r["same_rows"]) for r in rows),
                "same_ranks": sum(int(r["same_ranks"]) for r in rows),
            }
        )
    # Illustrative design effects for the equal-table estimand. No fitted rho.
    scenarios = []
    for level, bins in counts.items():
        n = sum(bins.values())
        squares = sum(v * v for v in bins.values())
        for rho in (0.0, 0.10, 0.25, 0.50, 1.0):
            ratio = 1 + rho * (squares / n - 1)
            scenarios.append(
                {
                    "unit": level,
                    "n": n,
                    "sum_size_squared": squares,
                    "rho": rho,
                    "variance_ratio": ratio,
                    "se_ratio": ratio**0.5,
                    "variance_equivalent": n / ratio,
                }
            )
    return {
        "units_rho.csv": scenarios,
        "units_weights.csv": weights,
        "units_levels.csv": summary,
        "units_overlap.csv": match,
    }


if __name__ == "__main__":
    for filename, rows in summaries().items():
        config.write(filename, rows)
