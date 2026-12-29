"""Rebuild paired 067 Log Loss checks from CSV only, independent of analysis code.

Run after generating *_curve.csv.gz, *_tasks.csv, *_effects.csv and *_audit.csv.
This verifies the checkpoint-to-report stage. It neither fits nor predicts.
"""

import argparse
import csv
import gzip
import math
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

from scipy.stats import t

HERE = Path(__file__).resolve().parent
RIVALS = (
    "Gate",
    "CatWide",
    "GateFull",
    "CatPath",
    "Signal",
    "Always",
    "Fresh",
    "Off",
)
PRIMARY = {"Gate", "CatWide"}
MODES = (
    ("cpu", "normal"),
    ("cpu", "complete"),
    ("cpu", "strict"),
    ("half", "normal"),
    ("second", "normal"),
)
REPEATS = {"transfer": 4}


class Point(NamedTuple):
    time: int
    loss: float
    step: int


def _read(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def _index(rows, fields):
    data = {}
    for row in rows:
        k = tuple(row[f] for f in fields.split())
        assert k not in data, ("duplicate", k)
        data[k] = row
    return data


def _check(actual, expected, context):
    for k, value in expected.items():
        if isinstance(value, str):
            ok = actual[k] == value
        else:
            ok = math.isclose(float(actual[k]), value, abs_tol=1e-12, rel_tol=1e-12)
        assert ok, (context, k, actual[k], value)


def _curves(tag):
    by_split = defaultdict(lambda: defaultdict(list))
    meta = {}
    hashes = {}
    split_hash = {}
    test = {}
    levels = {}
    widths = {}
    cap = {}
    skipped = set()
    members = {}
    for r in _read(HERE / (tag + "_curve.csv.gz")):
        name, rep, b, method = r["task"], int(r["repeat"]), int(r["B"]), r["model"]
        key = (name, rep, b)
        width = int(r["p"])
        point = Point(int(r["fit_ns"]), float(r["loss"]), int(r["step"]))
        assert math.isfinite(point.loss) and point.loss >= 0
        assert hashes.setdefault(name, r["data_hash"]) == r["data_hash"]
        assert widths.setdefault(name, width) == width
        assert levels.setdefault(name, r["panel"]) == r["panel"]
        signature = tuple(
            r[k]
            for k in (
                "seed",
                "fold_hash",
                "train_hash",
                "test_hash",
                "test_count",
                "fallback",
                "positives",
            )
        )
        assert meta.setdefault(key, signature) == signature
        assert test.setdefault((name, rep), r["test_hash"]) == r["test_hash"]
        assert (
            members.setdefault((key, point.step), r["member_seed"]) == r["member_seed"]
        )
        cap[name] = (3 if width > 64 else 1) * 10**9
        positives = int(r["positives"])
        assert (min(positives, b - positives) < 3) == bool(int(r["fallback"]))
        if int(r["fallback"]):
            skipped.add(key)
        if point.step == 0:
            assert point.time == 0
            assert split_hash.setdefault(key, (r["digest"], point.loss)) == (
                r["digest"],
                point.loss,
            )
        seq = by_split[key][method]
        assert point.step == len(seq) and (not seq or seq[-1].time <= point.time)
        seq.append(point)
    if tag == "external":
        frozen = {
            r["task"]: r["sha256"]
            for r in _read(HERE / "panel_stats.csv")
            if r["status"] == "include"
        }
        assert hashes == frozen
        assert min(int(v[4]) for v in meta.values()) >= 128
    else:
        assert list(levels.values()).count("late64") == 26
        assert list(levels.values()).count("late65") == 13
        assert list(levels.values()).count("late66") == 13 and len(levels) == 52
        for row in _read(HERE.parent / "signal066" / "panel_stats.csv"):
            if row["status"] == "include":
                assert hashes[row["task"]] == row["sha256"]
    assert len(set(hashes.values())) == len(hashes)
    assert set(by_split) == {
        (name, k, b) for name in hashes for k in range(REPEATS[tag]) for b in (64, 128)
    }
    for key, seqs in by_split.items():
        assert set(seqs) == {"Blend", *RIVALS}
        for path in seqs.values():
            if key in skipped:
                assert len(path) == 1
            else:
                assert len(path) >= 2 and path[-2].time < cap[key[0]] <= path[-1].time
    return by_split, cap, skipped


@cache
def _critical(n, level):
    return float(t.isf((1 - level) / 2, n - 1)) / math.sqrt(n)


def _summary(data, level, extra=False):
    assert len(data) > 1
    x = statistics.fmean(a for a, b in data.values())
    y = statistics.fmean(b for a, b in data.values())
    diff = {k: a - b for k, (a, b) in data.items()}
    d = list(diff.values())
    n = len(d)
    mu = statistics.fmean(d)
    factor = _critical(n, level)
    half = statistics.stdev(d) * factor
    out = {
        "n": n,
        "level": level,
        "target_mean": x,
        "other_mean": y,
        "estimate": mu,
        "lo": mu - half,
        "hi": mu + half,
        "median": statistics.median(d),
        "wins": sum(a < 0 for a in d),
        "ties": d.count(0.0),
        "bad": sum(a > 0.01 for a in d),
        "min_delta": min(d),
        "max_delta": max(d),
        "loo_low": (mu * n - max(d)) / (n - 1),
        "loo_high": (mu * n - min(d)) / (n - 1),
    }
    if extra:
        gap = [a - 0.98 * b for a, b in data.values()]
        out["pct"] = 100 * (1 - x / y)
        out["gap_hi"] = statistics.fmean(gap) + statistics.stdev(gap) * factor
    return out


def _aggregate(values, b=0):
    # Aggregate by size before pairing across sizes, even with missing repeats.
    tasks = {}
    sizes = (b,) if b else (64, 128)
    for name in sorted({k[0] for k in values}):
        means = []
        for size in sizes:
            group = [
                pair
                for (task, _, n), pair in values.items()
                if task == name and size == n
            ]
            if group:
                means.append(
                    tuple(
                        statistics.fmean(p.loss for p in side) for side in zip(*group)
                    )
                )
        if len(means) == len(sizes):
            tasks[name] = tuple(statistics.fmean(v) for v in zip(*means))
    return tasks


def _last(path, limit):
    return next(point for point in reversed(path) if point.time <= limit)


def _pair(curves, cap, skipped, rival, rule, scope):
    cells = {}
    for key, methods in curves.items():
        budget = cap[key[0]]
        if rule == "half":
            budget //= 2
        elif rule == "second":
            budget = 10**9
        right = _last(methods[rival], budget)
        left = _last(methods["Blend"], right.time if scope == "strict" else budget)
        if (
            scope != "normal"
            and key not in skipped
            and (left.step == 0 or right.step == 0)
        ):
            continue
        cells[key] = (left, right)
    return cells


def _auxiliary(tag, pairs, curves, cap, other):
    equal, early = {}, {}
    for k, (candidate, competitor) in pairs.items():
        common = min(candidate.step, competitor.step)
        equal[k] = (curves[k]["Blend"][common], curves[k][other][common])
        # A single 15.625 ms clock increment of headroom for Blend.
        early[k] = (_last(curves[k]["Blend"], cap[k[0]] - 15_625_000), competitor)
    yield "equal_seeds", _aggregate(equal)
    yield "tick", _aggregate(early)
    if tag != "external":
        return
    full = _aggregate(pairs)
    distinct = {
        row["task"]
        for row in _read(HERE / "panel_stats.csv")
        if row["status"] == "include"
        and 5 * int(row["unique"]) >= 4 * int(row["complete"])
    }
    yield "unique80", {k: v for k, v in full.items() if k in distinct}
    yield "compressed", {k: v for k, v in full.items() if k not in distinct}
    # Named, retained members of the blocks specified in panel_plan.md.
    blocks = [
        ("penguins", "portal"),
        ("squirrels", "nytrees", "austree"),
        ("cps", "laarts"),
        ("brcrash", "winnipeg", "waev"),
        ("weather",),
        ("camperm",),
        ("ctess",),
    ]
    assert sorted(k for group in blocks for k in group) == sorted(full)
    yield "family_first", {group[0]: full[group[0]] for group in blocks}
    yield (
        "family_mean",
        {
            group[0]: tuple(
                statistics.fmean(full[name][pos] for name in group) for pos in (0, 1)
            )
            for group in blocks
        },
    )


def verify(tag):
    curves, cap, skipped = _curves(tag)

    def rows(suffix):
        yield from _read(HERE / (tag + "_" + suffix + ".csv"))

    def selected(suffix):
        for row in rows(suffix):
            if (
                row["metric"] == "loss"
                and row["panel"] == "all"
                and (row["rule"], row["scope"]) in MODES
            ):
                assert row["target"] == "Blend"
                yield row

    effects = _index(selected("effects"), "other rule scope B")
    tasks = _index(selected("tasks"), "other rule scope B task")
    audits = _index(rows("audit"), "other scope")
    counts = (len(tasks), len(effects), len(audits))
    print(
        tag,
        "splits",
        len(curves),
        "fallback",
        len(skipped),
        "tasks/effects/audit",
        counts,
    )
    missing = defaultdict(set)
    for key, methods in curves.items():
        if key in skipped:
            continue
        name = key[0]
        for method, path in methods.items():
            if path[1].time > cap[name]:
                missing[method].add(name)
    ready = set(cap).difference(*missing.values())
    main = set(cap) - (missing["Blend"] | missing["Gate"] | missing["CatWide"])
    print("full tasks", len(cap), "all ready", len(ready), "primary ready", len(main))
    for other in RIVALS:
        for rule, scope in MODES:
            pairs = _pair(curves, cap, skipped, other, rule, scope)
            for b in (0, 64, 128):
                key = (other, rule, scope, str(b))
                means = _aggregate(pairs, b)
                for task, (x, y) in means.items():
                    pid = (*key, task)
                    _check(tasks.pop(pid), {"left": x, "right": y, "delta": x - y}, pid)
                pairs_b = [
                    v
                    for k, v in pairs.items()
                    if (not b or k[2] == b) and k[0] in means
                ]
                primary = (
                    other in PRIMARY and rule == "cpu" and scope == "normal" and not b
                )
                stats = _summary(means, 0.975 if primary else 0.95, True)
                stats.update(
                    primary=str(primary),
                    splits=len(pairs_b),
                    cpu_x=statistics.fmean(a.time for a, _ in pairs_b) / 1e6,
                    cpu_y=statistics.fmean(c.time for _, c in pairs_b) / 1e6,
                )
                _check(effects.pop(key), stats, key)
                if primary:
                    print(
                        f"{other} {stats['estimate']:+.9f} [{stats['lo']:+.9f}, {stats['hi']:+.9f}] wins {stats['wins']} ties {stats['ties']}"
                    )
            if (rule, scope) != ("cpu", "normal"):
                continue
            full = _aggregate(pairs)
            for label, subset in _auxiliary(tag, pairs, curves, cap, other):
                key = (other, label)
                _check(
                    audits.pop(key),
                    _summary(subset, 0.975 if other in PRIMARY else 0.95),
                    key,
                )
            for label, group in (
                ("all", set(cap)),
                ("all_ready", ready),
                ("main_ready", main),
                ("fitted_only", None),
            ):
                if label == "fitted_only":
                    subset = _aggregate(
                        {k: v for k, v in pairs.items() if all(m.step > 0 for m in v)}
                    )
                else:
                    subset = {k: v for k, v in full.items() if k in group}
                key = (other, label)
                _check(
                    audits.pop(key),
                    _summary(subset, 0.975 if other in PRIMARY else 0.95),
                    key,
                )
    assert not (effects or tasks or audits)
    print("verified", tag)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("panels", nargs="*", help="transfer and/or external")
    for name in args.parse_args().panels or REPEATS:
        verify(name)
