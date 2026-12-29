"""Independent, read-only replay of 065 checkpoint decisions and paired statistics.

Run python -B research/decision065/independent65.py --tag cost|known|openwide
after the curve, summary and task CSVs are ready. No training or study imports.
"""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SEC = 10**9
TICK = 15_625_000
FIXED = ("PrefixPair", "Fresh", "Always", "NoPair", "GateBlend")
DIRECT = (
    "Decision",
    "DirectFresh",
    "DirectAlways",
    "DirectOff",
    "Gate",
    "GateFull",
    "CatPath",
    "CatWide",
)
# Methods, primary controls, repetitions, CPU budget, main population.
PROTOCOL = {
    "cost": (FIXED, ("Fresh", "Always"), 4, SEC, "all"),
    "known": ((*DIRECT, "PrefixPair"), ("Gate", "CatPath"), 4, SEC, "all"),
    "openwide": (DIRECT, ("Gate", "CatWide"), 6, 3 * SEC, "empirical"),
}


def require(ok, *info):
    if not ok:
        raise AssertionError(info)


def mean(values):
    seq = list(values)
    return math.fsum(seq) / len(seq) if seq else math.nan


class Split(NamedTuple):
    panel: str
    task: str
    repeat: int
    b: int
    p: int
    fallback: int


class Point(NamedTuple):
    step: int
    fit: int
    wall: int
    pred: int
    query: int
    loss: float
    brier: float
    auc: float
    digest: str
    calls: int
    repeats: int


@cache
def member(seed, step):
    if step <= 1:
        return seed
    return int(np.random.default_rng([seed, 641901, step - 1]).integers(1 << 30))


def read(tag):
    methods, _, reps, cap, _ = PROTOCOL[tag]
    run = json.loads((HERE / f"{tag}_run.json").read_text(encoding="utf-8"))
    require(run["tag"] == tag and tuple(run["methods"]) == methods, tag, run)
    curves = defaultdict(lambda: defaultdict(list))
    reference = {}
    decisions = {}
    paired = {}
    training = set()
    widths = {}
    with gzip.open(
        HERE / f"{tag}_curve.csv.gz", "rt", encoding="utf-8", newline=""
    ) as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            s = Split(
                row["panel"],
                row["task"],
                int(row["repeat"]),
                int(row["B"]),
                int(row["p"]),
                int(row["fallback"]),
            )
            model = row["model"]
            seed = int(row["seed"])
            pos = int(row["positives"])
            require(s.b in (64, 128) and 0 <= s.repeat < reps and 0 <= pos <= s.b, s)
            require(s.fallback == int(min(pos, s.b - pos) < 3), s, pos)
            meta = (
                s.panel,
                s.p,
                s.fallback,
                seed,
                pos,
                row["fold_hash"],
                row["train_hash"],
            )
            uid = (s.task, s.repeat, s.b)
            if uid not in reference:
                key = (s.task, s.b, row["train_hash"])
                require(key not in training, key)
                training.add(key)
            require(reference.setdefault(uid, meta) == meta, uid, meta)
            common = (row["test_hash"], row["test_count"], seed)
            require(paired.setdefault(uid[:2], common) == common, uid, common)
            require(widths.setdefault(s.task, (s.panel, s.p)) == (s.panel, s.p), s)
            hist = curves[s][model]
            q = Point(
                int(row["step"]),
                int(row["fit_ns"]),
                int(row["wall_ns"]),
                int(row["pred_ns"]),
                int(row["query_ns"]),
                float(row["loss"]),
                float(row["brier"]),
                float(row["auc"] or "nan"),
                row["digest"],
                int(row["replays"]),
                int(row["repeat_count"]),
            )
            require(
                q.step == len(hist) and member(seed, q.step) == int(row["member_seed"]),
                s,
                model,
                q,
            )
            require(
                math.isfinite(q.loss)
                and q.loss >= 0
                and 0 <= q.brier <= 1
                and (math.isnan(q.auc) or 0 <= q.auc <= 1),
                s,
                model,
                q,
            )
            if hist:
                prev = hist[-1]
                require(
                    not s.fallback
                    and prev.fit < cap
                    and all(u <= v for u, v in zip(prev[1:5], q[1:5], strict=True)),
                    s,
                    model,
                    q,
                )
                require(q.calls - prev.calls in (0, 1), s, model, q)
                if model in DIRECT[:4]:
                    permits = int(row["permits"])
                    require(
                        0 <= q.repeats <= permits <= 254
                        and q.calls - prev.calls == int(q.repeats > 0),
                        s,
                        model,
                        q,
                    )
                    if model == "DirectAlways":
                        require(permits == 254, s, model, q)
                    elif model in ("DirectFresh", "DirectOff"):
                        require(permits == 0, s, model, q)
                if tag == "cost" and model == "PrefixPair" and q.step == 1:
                    decisions[s] = {"fresh": "Fresh", "coverage": "Always"}[
                        row["policy"]
                    ]
            else:
                require(q[1:5] == (0, 0, 0, 0) and q.calls == 0, s, model, q)
            hist.append(q)
    require(
        run["jobs"] == len(curves) == 2 * reps * len(widths) and index == run["points"],
        tag,
        index,
    )
    panels = Counter(panel for panel, _ in widths.values())
    if tag == "openwide":
        require(set(panels) == {"open"}, panels)
    else:
        require(
            panels == {"dev": 42, "new": 12, "external": 13, "transfer": 26}, panels
        )
    for s, paths in curves.items():
        require(set(paths) == set(methods), s, list(paths))
        require(len({v[0].digest for v in paths.values()}) == 1, s, "prior digest")
        for model, v in paths.items():
            require((len(v) == 1 if s.fallback else v[-1].fit >= cap), s, model)
        if tag == "cost" and not s.fallback:
            require(
                paths["PrefixPair"][1].digest == paths[decisions[s]][1].digest,
                s,
                "forced policy",
            )
    print(
        tag,
        panels,
        "splits",
        len(curves),
        "fallback",
        sum(s.fallback for s in curves),
        "points",
        index,
    )
    return curves


def take(path, limit, inference=False):
    # Backward scan retains the latest model on a tied timer tick.
    return next(
        q for q in reversed(path) if q.fit + (q.pred if inference else 0) <= limit
    )


def populations(splits):
    by = defaultdict(list)
    multi = len({s.panel for s in splits}) > 1
    wide = {s.p > 64 for s in splits}
    for s in splits:
        by["all"].append(s)
        if multi:
            by[s.panel].append(s)
        width = "wide" if s.p > 64 else "narrow"
        if len(wide) == 2:
            by[width].append(s)
        if s.panel == "open" and s.task not in {"madelon", "climate"}:
            by["empirical"].append(s)
            by["empirical_" + width].append(s)
    return by


def resources(series):
    done = [v for v in series.values() if v.step > 0]
    return {
        "splits": len(series),
        "fallbacks": sum(s.fallback for s in series),
        "missed": sum(not s.fallback and not v.step for s, v in series.items()),
        "seeds": mean(q.step for q in done),
        "cpu_ms": mean(q.fit / 1e6 for q in done),
        "wall_ms": mean(q.wall / 1e6 for q in done),
        "query_ms": mean(q.pred / 1e6 for q in done),
        "loss": mean(q.loss for q in series.values()),
        "calls": sum(q.calls for q in done),
        "total_steps": sum(q.step for q in done),
    }


@cache
def critical(n, level):
    return float(t.isf((1 - level) / 2, n - 1))


def interval(seq, level):
    n = len(seq)
    if n < 2:
        return math.nan, math.nan
    center = mean(seq)
    radius = critical(n, level) * math.sqrt(
        math.fsum((d - center) ** 2 for d in seq) / (n * (n - 1))
    )
    return center - radius, center + radius


def statistics(pairs, level, metric):
    # Average within each task and sample size before combining sizes.
    cells = defaultdict(list)
    for s, (x, y) in pairs.items():
        u, v = getattr(x, metric), getattr(y, metric)
        if math.isfinite(u) and math.isfinite(v):
            cells[s.task, s.b].append((u, v))
    sizes = {s.b for s in pairs}
    units = {}
    for task in sorted({s.task for s in pairs}):
        rows = [cells[task, b] for b in sorted(sizes)]
        if all(rows):
            x, y = [
                mean(mean(pair[j] for pair in cell) for cell in rows) for j in (0, 1)
            ]
            units[task] = (x, y, y - x if metric == "auc" else x - y)
    if not units:
        return {}, {}
    x, y, d = zip(*units.values(), strict=True)
    lo, hi = interval(d, level)
    n = len(d)
    m = mean(d)
    result = {
        "n": n,
        "level": level,
        "target_mean": mean(x),
        "other_mean": mean(y),
        "estimate": m,
        "lo": lo,
        "hi": hi,
        "median": median(d),
        "wins": sum(val < 0 for val in d),
        "ties": d.count(0.0),
        "bad": sum(val > 0.01 for val in d),
        "min_delta": min(d),
        "max_delta": max(d),
        "best": {k for k, (_, _, v) in units.items() if abs(v - min(d)) < 1e-13},
        "worst": {k for k, (_, _, v) in units.items() if abs(v - max(d)) < 1e-13},
        "loo_low": (n * m - max(d)) / (n - 1) if n > 1 else math.nan,
        "loo_high": (n * m - min(d)) / (n - 1) if n > 1 else math.nan,
    }
    return result, units


def compare_file(tag, name, keys, expected):
    path = HERE / f"{tag}_{name}.csv"
    if name in ("audit", "trigger") and not path.is_file():
        print(path.name, "not yet available")
        return
    count = len(expected)
    worst = 0.0
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys.split())
            require(key in expected, path.name, key)
            values = expected.pop(key)
            for column, ref in values.items():
                actual = row[column]
                if isinstance(ref, set):
                    same = actual in ref
                elif isinstance(ref, bool):
                    same = actual == str(ref)
                else:
                    v = float(actual or "nan")
                    same = (math.isnan(v) and math.isnan(ref)) or abs(v - ref) < 2.0e-10
                    worst = max(worst, abs(v - ref))
                require(same, path.name, key, column, actual, ref)
    require(not expected, path.name, "missing", list(expected)[:3])
    print(f"{path.name} OK {count} rows, max numeric deviation {worst:.3g}")


def effect_rows(tag, pairs, rule, scope, other, effects, tasks):
    methods, primary, _, _, main = PROTOCOL[tag]
    for group, ss in populations(pairs).items():
        both = {s.task for s in ss if s.b == 64} & {s.task for s in ss if s.b == 128}
        for b in (0, 64, 128):
            obs = {s: pairs[s] for s in ss if (s.b == b if b else s.task in both)}
            if not obs:
                continue
            primary_cell = rule == "cpu" and scope == "normal" and not b
            metrics = (
                ("loss", "brier", "auc")
                if primary_cell and group in ("all", main)
                else ("loss",)
            )
            for metric in metrics:
                confirm = (
                    primary_cell
                    and other in primary
                    and group == main
                    and metric == "loss"
                )
                level = 0.975 if confirm else 0.95
                out, units = statistics(obs, level, metric)
                if not units:
                    continue
                key = (methods[0], other, group, str(b), rule, scope, metric)
                out.update(
                    primary=confirm,
                    splits=len(obs),
                    cpu_x=mean(x.fit / 1e6 for x, y in obs.values()),
                    cpu_y=mean(y.fit / 1e6 for x, y in obs.values()),
                )
                if metric == "loss":
                    gap = [x - 0.98 * y for x, y, _ in units.values()]
                    out["pct"] = 100 * (1 - out["target_mean"] / out["other_mean"])
                    out["gap_hi"] = interval(gap, level)[1]
                    if not b and group == main and (rule == "cpu" or other in primary):
                        print(
                            f"{other:13} {rule:7} {scope:9} n={out['n']:2} pairs={len(obs):3} delta={out['estimate']:+.8f} {100 * level:g}% [{out['lo']:+.8f},{out['hi']:+.8f}] cpu_ms={out['cpu_x']:.2f}/{out['cpu_y']:.2f}"
                        )
                effects[key] = out
                if group == "all":
                    for task, (x, y, d) in units.items():
                        tasks[(*key, task)] = {"left": x, "right": y, "delta": d}


def checks(tag, curve, current):
    methods, primary, _, cap, main = PROTOCOL[tag]
    target = methods[0]
    ss = populations(curve)[main]

    def ready(controls):
        return {
            s.task
            for s in ss
            if not s.fallback and any(not current[s][m].step for m in controls)
        }

    misses = {"all_ready": ready(methods), "main_ready": ready((target, *primary))}
    audit = {}
    for other in methods[1:]:
        for name in ("full", "all_ready", "main_ready", "equal_seeds", "tick"):
            pairs = {}
            for s in ss:
                if s.task in misses.get(name, set()):
                    continue
                x, y = current[s][target], current[s][other]
                if name == "tick":
                    x = take(curve[s][target], cap - TICK)
                elif name == "equal_seeds":
                    k = min(x.step, y.step)
                    x, y = curve[s][target][k], curve[s][other][k]
                pairs[s] = (x, y)
            if len({s.task for s in pairs}) < 2:
                continue
            summary, _ = statistics(pairs, 0.975 if other in primary else 0.95, "loss")
            audit[name, other] = summary
            if other in primary and name != "full":
                print(
                    f"{other:13} {name:12} n={summary['n']} delta={summary['estimate']:+.8f}"
                )
    compare_file(tag, "audit", "scope other", audit)

    trigger = {}
    for b in (0, 64, 128):
        for name, flag in (("all", None), ("used", 1), ("unused", 0)):
            matched = {
                s: tuple(hist[m][1] for m in methods[:3])
                for s, hist in curve.items()
                if not s.fallback
                and (not b or b == s.b)
                and (flag is None or hist[target][1].calls == flag)
            }
            if not matched:
                continue
            vals = matched.values()
            trigger[str(b), name] = {
                "observations": len(vals),
                "tasks": len({s.task for s in matched}),
                "active": sum(x.calls for x, _, _ in vals),
                "same_fresh": sum(x.digest == y.digest for x, y, _ in vals),
                "same_always": sum(x.digest == z.digest for x, _, z in vals),
                "delta_fresh": mean(x.loss - y.loss for x, y, _ in vals),
                "delta_always": mean(x.loss - z.loss for x, _, z in vals),
                "mean_extra": math.nan
                if tag == "cost"
                else mean(x.repeats for x, _, _ in vals),
            }
    compare_file(tag, "trigger", "B group", trigger)


def run(tag):
    methods, primary, _, cap, main = PROTOCOL[tag]
    data = read(tag)
    target = methods[0]
    effects, tasks, costs = {}, {}, {}
    rules = {"cpu": cap, "half": cap // 2, "query": cap, "first": None}
    if cap > SEC:
        rules["second"] = SEC
    for rule, limit in rules.items():
        current = {
            s: {
                m: (
                    hist[min(1, len(hist) - 1)]
                    if limit is None
                    else take(hist, limit, rule == "query")
                )
                for m, hist in by_method.items()
            }
            for s, by_method in data.items()
        }
        for pop, splits in populations(data).items():
            for b in (64, 128):
                for m in methods:
                    samples = {s: current[s][m] for s in splits if s.b == b}
                    cost = resources(samples)
                    costs[pop, str(b), m, rule] = cost
                    if rule == "cpu" and pop == main and m in (target, *primary):
                        end = mean(
                            data[s][m][-1].fit / 1e6 for s in samples if not s.fallback
                        )
                        print(
                            f"{m:13} B={b:3} missed={cost['missed']} fallback={cost['fallbacks']} retained_ms={cost['cpu_ms']:.2f} stop_ms={end:.2f} steps={cost['seeds']:.2f}"
                        )
        if rule == "cpu":
            checks(tag, data, current)
        for other in methods[1:]:
            for scope in (
                ("normal", "complete", "strict") if rule == "cpu" else ("normal",)
            ):
                pairs = {}
                for s, by_method in current.items():
                    y = by_method[other]
                    x = (
                        take(data[s][target], y.fit)
                        if scope == "strict"
                        else by_method[target]
                    )
                    if scope != "normal" and not s.fallback and not (x.step and y.step):
                        continue
                    if scope == "strict":
                        require(x.fit <= y.fit, s, x, y)
                    pairs[s] = (x, y)
                effect_rows(tag, pairs, rule, scope, other, effects, tasks)
    compare_file(tag, "costs", "panel B model rule", costs)
    key = "target other panel B rule scope metric"
    compare_file(tag, "effects", key, effects)
    compare_file(tag, "tasks", key + " task", tasks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tag", required=True, choices=tuple(PROTOCOL))
    run(cli.parse_args().tag)
