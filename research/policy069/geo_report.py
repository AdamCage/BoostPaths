"""069. Derive all aggregate tables from split-level scalar losses using stdlib."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "policy069" / "geo"
LABELS = {"task", "group", "scheme", "indices_sha256"}
SCORES = ["off", "cat", "auto", "flat", "fixed", "shrunk"]
NUMERIC = [*SCORES, "active", "eta", "narrow", "bound", "skill", "fallback"]
CONTRASTS = [
    ("auto", "off"),
    ("auto", "cat"),
    ("off", "cat"),
    ("auto", "flat"),
    ("fixed", "off"),
    ("shrunk", "off"),
    ("fixed", "shrunk"),
    ("auto", "fixed"),
]


def rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        return [
            {k: v if k in LABELS else float(v) for k, v in row.items()}
            for row in csv.DictReader(src)
        ]


def table(rows, *cols):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[col] for col in cols)].append(row)
    return dict(sorted(groups.items()))


def means(items):
    result = {k: fmean(d[k] for d in items) for k in NUMERIC}
    for l, r in CONTRASTS:
        result[f"{l}_{r}"] = fmean(d[l] - d[r] for d in items)
    return result


def signal(g, n, sample):
    """Average matched on vs off effects, balanced over tasks within each size."""
    pairs = []
    for (task, size), block in table(sample, "task", "n").items():
        sub = table(block, "active")
        if len(sub) == 2:
            pairs.append(
                {
                    "task": task,
                    "n": size,
                    "on": means(sub[(1,)]),
                    "off": means(sub[(0,)]),
                }
            )
    paired = table(pairs, "task")
    data = {
        "group": g,
        "n": n,
        "on_count": int(sum(r["active"] for r in sample)),
        "rows": len(sample),
        "task_sizes": len(pairs),
        "tasks": len(paired),
    }
    for contrast in ["fixed_off", "fixed_shrunk"]:
        for status in ("on", "off"):
            data[contrast + "_" + status] = (
                fmean(
                    fmean(item[status][contrast] for item in sub)
                    for sub in paired.values()
                )
                if paired
                else None
            )
        diffs = [
            fmean(item["on"][contrast] - item["off"][contrast] for item in sub)
            for sub in paired.values()
        ]
        data[contrast + "_diff"] = fmean(diffs) if paired else None
        data[contrast + "_wins"] = sum(x < 0 for x in diffs)
    return data


def aggregate(rows):
    by_task = table(rows, "task", "scheme")
    geo = {task for task, scheme in by_task if scheme == "spatial"}
    tasks = [
        dict(group=sub[0]["group"], task=task, scheme=scheme, **means(sub))
        for (task, scheme), sub in by_task.items()
    ]
    transfer = []
    for task in sorted(geo):
        a, b = [means(by_task[(task, scheme)]) for scheme in ("random", "spatial")]
        transfer.append(dict(task=task, **{k: b[k] - a[k] for k in a}))
    registry = [r for r in rows if r["scheme"] == "random" and r["group"] == "registry"]
    groups = {
        "registry": registry,
        "coord_random": [r for r in registry if r["task"] in geo],
        "coord_spatial": [r for r in rows if r["scheme"] == "spatial"],
        "other_registry": [r for r in registry if r["task"] not in geo],
        "pilot": [r for r in rows if r["group"] == "pilot"],
    }
    summary, signs = [], []
    for name, pool in groups.items():
        for n in ("both", 64, 128):
            sample = [r for r in pool if n == "both" or r["n"] == n]
            units = [means(sub) for sub in table(sample, "task").values()]
            stats = dict(
                group=name, n=n, tasks=len(units), rows=len(sample), **means(units)
            )
            for col in ["auto_off", "auto_cat", "auto_flat", "off_cat"]:
                delta = [r[col] for r in units]
                stats[col + "_wins"] = sum(d < 0 for d in delta)
                stats[col + "_ties"] = sum(d == 0 for d in delta)
                stats[col + "_median"] = median(delta)
                loo = [fmean(delta[:i] + delta[i + 1 :]) for i in range(len(delta))]
                stats[col + "_min_loo"] = min(loo)
                stats[col + "_max_loo"] = max(loo)
            for k in ("base", "extra", "cat"):
                stats[k + "_mean_ms"] = fmean(r[k + "_ns"] for r in sample) / 1e6
            summary.append(stats)
            signs.append(signal(name, n, sample))
    return {
        "geo_tasks": tasks,
        "geo_summary": summary,
        "geo_signal": signs,
        "geo_transfer": transfer,
    }


def main():
    for name, records in aggregate(rows(OUT / "geo_rows.csv")).items():
        with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as dest:
            w = csv.DictWriter(dest, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
