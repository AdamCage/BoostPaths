"""Independent fixed-corpus intervals for 064b, only from the four timing archives.

Output is CSV to stdout. No fitting, file writes or network.

Run with --compare precision_summary.csv from this directory to cross-check
every stored field after the independent calculation. This input is optional.
Monte Carlo intervals describe resampling on this finite corpus. They assume
independence of the random draws and do not describe transfer to new tasks.
"""

import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean, stdev, variance
from typing import NamedTuple

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "further": (641103, 12),
    "third": (641104, 14),
    "precision1": (641105, 26),
    "precision2": (641106, 26),
}
RIVALS = ("Gate", "CatPath", "GateFull", "CatFull")
METHODS = ("PrefixPair", *RIVALS)
CAP = 1_000_000_000


class Point(NamedTuple):
    step: int
    cost: int
    query: int
    loss: float
    fallback: bool


def digest(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def read_archive(folder, tag):
    """Check all public split identifiers without reading the data matrices."""
    stream, n_tasks = SOURCES[tag]
    curves = defaultdict(lambda: defaultdict(list))
    metadata = {}
    with gzip.open(
        folder / f"{tag}_curve.csv.gz", "rt", encoding="utf-8", newline=""
    ) as file:
        for item in csv.DictReader(file):
            assert item["panel"] == tag
            name = item["task"]
            repeat = int(item["repeat"])
            n = int(item["B"])
            key = (name, repeat, n)
            assert n in (64, 128) and 0 <= repeat < 6
            val = tuple(
                item[k]
                for k in (
                    "seed",
                    "train_hash",
                    "test_hash",
                    "test_count",
                    "fold_hash",
                    "p",
                    "positives",
                    "fallback",
                )
            )
            previous = metadata.setdefault(key, val)
            assert previous == val
            method = item["model"]
            trajectory = curves[key][method]
            point = Point(
                int(item["step"]),
                int(item["fit_ns"]),
                int(item["pred_ns"]),
                float(item["loss"]),
                bool(int(item["fallback"])),
            )
            assert point.step == len(trajectory) and np.isfinite(point.loss)
            if point.step:
                assert trajectory[-1].cost < CAP and trajectory[-1].cost <= point.cost
                index = point.step - 1
                seed = int(val[0])
                member = (
                    seed
                    if index == 0
                    else int(
                        np.random.default_rng([seed, 641901, index]).integers(1 << 30)
                    )
                )
                assert int(item["member_seed"]) == member
            else:
                assert point.cost == 0
            trajectory.append(point)
    tasks = {k[0] for k in curves}
    assert len(tasks) == n_tasks and len(curves) == 12 * n_tasks
    signatures = defaultdict(set)
    observed_folds = set()
    for name in sorted(tasks):
        for r in range(6):
            seed, _, test, test_n, _, p, _, _ = metadata[name, r, 128]
            rng = np.random.default_rng(
                [stream, int.from_bytes(name.encode(), "little"), r]
            )
            order = rng.permutation(int(test_n) + 128)
            assert int(seed) == rng.integers(1 << 30)
            assert digest(order[128:]) == test
            for n in (64, 128):
                key = name, r, n
                s, train, u, count, fold, cols, k, fb = metadata[key]
                assert (s, u, count, cols) == (seed, test, test_n, p)
                assert digest(order[:n]) == train
                assert int(fb) == int(min(int(k), n - int(k)) < 3)
                assert (fold == sha256(b"").hexdigest()) == bool(int(fb))
                if not int(fb):
                    assert (name, n, fold) not in observed_folds
                    observed_folds.add((name, n, fold))
                # Compare the same task and training size, also ignoring row order.
                for field, value in (
                    ("seed", s),
                    ("ordered_train", train),
                    ("ordered_test", test),
                    ("train_set", digest(np.sort(order[:n]))),
                    ("test_set", digest(np.sort(order[128:]))),
                ):
                    signatures[name, n, field].add(value)
                group = curves[key]
                assert set(group) == set(METHODS)
                assert len({path[0].loss for path in group.values()}) == 1
                assert all(
                    len(path) == 1 if int(fb) else path[-1].cost >= CAP
                    for path in group.values()
                )
    assert all(len(values) == 6 for values in signatures.values())
    for name, n, fold in observed_folds:
        signatures[name, n, "fold"].add(fold)
    return dict(curves), signatures


def archives(folder):
    blocks = []
    combined = defaultdict(set)
    for tag in SOURCES:
        records, keys = read_archive(folder, tag)
        for key, bucket in keys.items():
            assert not combined[key].intersection(bucket), (tag, key)
            combined[key].update(bucket)
        if tag == "third":
            assert not blocks[0].keys() & records.keys()
            blocks[0].update(records)
        else:
            blocks.append(records)
    assert (
        len(blocks[0]) == 312
        and blocks[0].keys() == blocks[1].keys() == blocks[2].keys()
    )
    valid = [s for (_, _, kind), s in combined.items() if kind != "fold"]
    assert len(valid) == 26 * 2 * 5 and all(len(s) == 18 for s in valid)
    return blocks


def stop(path, cap, rule):
    return next(
        z
        for z in reversed(path)
        if z.cost + (z.query if rule == "query1000" else 0) <= cap
    )


def select(group, rival, rule):
    cap = CAP // 2 if rule == "cpu500" else CAP
    y = stop(group[rival], cap, rule)
    x = stop(group["PrefixPair"], y.cost if rule == "strict" else cap, rule)
    if rule == "strict":
        assert x.cost <= y.cost
    assert x.fallback == y.fallback
    timeout = not x.fallback and min(x.step, y.step) == 0
    return x, y, timeout


def interval(mean, se, df, level):
    half = se * t.isf((1 - level) / 2, df)
    return mean - half, mean + half


def estimate(samples, level):
    """Equal task weights, sample variances calculated within each task."""
    means = [fmean(g) for g in samples]
    k = len(means)
    assert k == 26
    delta = fmean(means)
    se = stdev(means) / np.sqrt(k)
    lo, hi = interval(delta, se, k - 1, level)
    # A contribution already includes 1/k^2, so the df use these same units.
    if min(map(len, samples)) < 2:
        # A single observation contributes its mean, but has no sample variance.
        mc_se = mc_df = mc_lo = mc_hi = fraction = np.nan
    else:
        v = [variance(g) / (len(g) * k * k) for g in samples]
        mc_se = np.sqrt(sum(v))
        mc_df = sum(v) ** 2 / sum(
            a * a / (len(group) - 1) for a, group in zip(v, samples, strict=True)
        )
        mc_lo, mc_hi = interval(delta, mc_se, mc_df, level)
        fraction = sum(v) / se**2
    return {
        "estimate": delta,
        "task_se": se,
        "lo": lo,
        "hi": hi,
        "mc_se": mc_se,
        "mc_df": mc_df,
        "mc_lo": mc_lo,
        "mc_hi": mc_hi,
        "split_fraction": fraction,
    }


def summary(blocks, group_name, rival, rule, budget, level):
    names = sorted({key[0] for key in blocks[0]})
    sizes = (64, 128) if budget == 0 else (budget,)
    samples = []
    left = []
    right = []
    cpu_x = []
    cpu_y = []
    count = Counter()
    for task in names:
        observations = []
        fitted, reference = [], []
        for block in blocks:
            for repeat in range(6):
                pair = [select(block[task, repeat, n], rival, rule) for n in sizes]
                count["timeouts"] += sum(m for _, _, m in pair)
                if rule == "strict" and any(m for _, _, m in pair):
                    # Preserve the pairing of the two training sizes.
                    continue
                count["fallback"] += sum(x.fallback for x, _, _ in pair)
                observations.append(fmean(x.loss - y.loss for x, y, _ in pair))
                cpu_x.extend(x.cost for x, _, _ in pair)
                cpu_y.extend(y.cost for _, y, _ in pair)
                fitted.extend(x.loss for x, _, _ in pair)
                reference.extend(y.loss for _, y, _ in pair)
        assert observations, (group_name, task, rival, rule, budget)
        left.append(fmean(fitted))
        right.append(fmean(reference))
        samples.append(observations)
    result = estimate(samples, level)
    means = [fmean(g) for g in samples]
    # Matrix check: aggregate the two sizes before taking variances over repeated splits.
    k = len(samples)
    r = np.array(list(map(len, samples)))
    task_avgs = np.array(means)
    loo = (task_avgs.sum() - task_avgs) / (k - 1)
    kept = np.where(~np.eye(k, dtype=bool))
    se_drop = task_avgs[kept[1]].reshape(k, k - 1).std(axis=1, ddof=1) / np.sqrt(k - 1)
    hi_drop_task = interval(loo, se_drop, k - 2, level)[1]
    hi_drop = np.full(k, np.nan)
    if r.min() >= 2:
        v = np.array([np.var(obs, ddof=1) for obs in samples]) / r
        den = v**2 / (r - 1)
        np.testing.assert_allclose(
            result["mc_se"], np.sqrt(v.sum()) / k, atol=1.0e-14, rtol=0
        )
        np.testing.assert_allclose(
            result["mc_df"], v.sum() ** 2 / den.sum(), atol=1.0e-10, rtol=0
        )
        vi = v.sum() - v
        nu = vi**2 / (den.sum() - den)
        hi_drop = interval(loo, np.sqrt(vi) / (k - 1), nu, level)[1]
    balanced = r.min() == 6 * len(blocks)
    by_repeat = np.asarray(samples).mean(axis=0) if balanced else np.array([np.nan])
    return {
        "group": group_name,
        "rule": "cpu1000" if rule == "strict" else rule,
        "scope": "strict" if rule == "strict" else "normal",
        "other": rival,
        "B": budget,
        "level": level,
        "n": k,
        "min_reps": r.min(),
        "max_reps": r.max(),
        "pairs": r.sum(),
        "timeouts": count["timeouts"],
        "fallback": count["fallback"],
        "target_mean": fmean(left),
        "other_mean": fmean(right),
        **result,
        "cpu_x_ms": fmean(cpu_x) / 1.0e6,
        "cpu_y_ms": fmean(cpu_y) / 1.0e6,
        "relative_pct": 100 * (1 - fmean(left) / fmean(right)),
        "wins": sum(z < -1.0e-12 for z in means),
        "ties": sum(abs(z) <= 1.0e-12 for z in means),
        "bad": sum(z > 0.01 for z in means),
        "best": names[np.argmin(means)],
        "worst": names[np.argmax(means)],
        "median": np.median(means),
        "min_delta": min(means),
        "max_delta": max(means),
        "loo_low": loo.min(),
        "loo_high": loo.max(),
        "negative_rounds": int(sum(by_repeat < 0)) if balanced else np.nan,
        "round_mean_min": by_repeat.min(),
        "round_mean_max": by_repeat.max(),
        "max_mc_hi_loo": max(hi_drop),
        "max_hi_loo": max(hi_drop_task),
        "remove_mc_weakest": names[np.argmax(hi_drop)] if r.min() >= 2 else "",
        "paired_round_se": stdev(by_repeat) / np.sqrt(len(by_repeat))
        if balanced
        else np.nan,
    }


def rows(blocks):
    samples = {
        "initial": blocks[:1],
        "block1": blocks[1:2],
        "block2": blocks[2:],
        "new12": blocks[1:],
        "all18": blocks,
    }
    for group_name, group in samples.items():
        for rival in RIVALS:
            for rule in ("cpu1000", "strict", "cpu500", "query1000"):
                for budget in (0, 64, 128):
                    primary = (
                        rule == "cpu1000"
                        and budget == 0
                        and rival in ("Gate", "CatPath")
                    )
                    yield summary(
                        group,
                        group_name,
                        rival,
                        rule,
                        budget,
                        0.975 if primary else 0.95,
                    )


def compare_file(result, path):
    """Compare only after computing the full table from the four raw archives."""
    identifiers = ("group", "rule", "scope", "other", "B")

    def key(row):
        return tuple(str(row[col]) for col in identifiers)

    expected = {key(r): r for r in result}
    assert len(result) == len(expected) == 240
    with path.open(encoding="utf-8", newline="") as stream:
        for stored in csv.DictReader(stream):
            index = key(stored)
            actual = expected.pop(index)
            for col, s in stored.items():
                v = actual[col]
                if col in identifiers or col in {"best", "worst"}:
                    assert str(v) == s, (index, col)
                elif not s:
                    assert np.isnan(v), (index, col)
                else:
                    assert abs(float(s) - v) <= 2.0e-11, (index, col, v, s)
    assert not expected, "Missing comparison rows"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument(
        "--compare", type=Path, help="Verify all rows of an optional reference CSV"
    )
    parser.add_argument(
        "--all", action="store_true", help="Include every block, rule and budget"
    )
    args = parser.parse_args()
    blocks = archives(args.folder)
    result = list(rows(blocks))
    if args.compare:
        compare_file(result, args.compare)
    output = None
    for row in result:
        if not args.all and (
            row["group"] != "new12" or row["rule"] != "cpu1000" or row["B"]
        ):
            continue
        if output is None:
            output = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            output.writeheader()
        output.writerow(row)


if __name__ == "__main__":
    main()
