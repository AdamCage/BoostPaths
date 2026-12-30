"""Reproduce the post-hoc 131 sensitivity tables from the completed log only."""

import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
SOURCE, DEST = RESULTS / "131", RESULTS / "138"
MANIFEST = "bc16960ad645c69346a9592869085ad96d193c3c27190a47720557a3230bb30d"
SEEDS = (131011, 131012, 131013)
LIBRARIES = ("catboost", "lightgbm", "xgboost")
MIXED = "catboost_native_if_categorical"
REFERENCES = (*LIBRARIES, "paired", MIXED)
EPS = 1e-12


def read_log():
    data = (SOURCE / "checksums.json").read_bytes()
    if sha256(data).hexdigest() != MANIFEST:
        raise ValueError("Unexpected 131 manifest")
    checks = json.loads(data)
    for name, digest in checks.items():
        if sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed 131 archive file {name}")
    config = json.loads((SOURCE / "protocol.json").read_bytes())
    tasks = tuple(sorted(config["tasks"]))
    cats = set(config["categorical_tasks"])
    if (len(set(tasks)) != len(tasks) or len(tasks) != 20 or tuple(config["seeds"]) != SEEDS
            or cats != set(tasks)-{"crancheck"}):
        raise ValueError("Unexpected 131 design")
    expected = {(task, seed, name) for task in tasks for seed in SEEDS
                for name in ("adaptive", "paired", *LIBRARIES)}
    expected.update((task, seed, "catboost_native") for task in cats for seed in SEEDS)
    losses = {}
    with gzip.open(SOURCE / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        for record in map(json.loads, file):
            task, seed, name = key = record["task"], record["seed"], record["model"]
            loss = record["logloss"]
            if key not in expected or not np.isfinite(loss) or loss < 0:
                raise ValueError(f"Invalid or duplicate 131 fit {key}")
            expected.remove(key)
            meta = config["splits"][task][str(seed)]
            if (record["protocol"] != checks["protocol.json"]
                    or any(record[k] != meta[k] for k in ("data_hash", "split_hash", "rows_hash"))):
                raise ValueError(f"Unpaired measurements {key}")
            losses[key] = loss
    if expected:
        raise ValueError("Missing 131 fits")

    def matrix(method):
        def key(task):
            if method == MIXED:
                return "catboost_native" if task in cats else "catboost"
            return method

        return np.array([[losses[task, seed, key(task)] for seed in SEEDS] for task in tasks])

    def rows(name):
        with (SOURCE / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    left = matrix("adaptive")
    right = {r: matrix(r) for r in REFERENCES}
    effects = rows("effects.csv") + [r for r in rows("native.csv") if r["group"] == "all"]
    if {r["reference"] for r in effects} != set(right):
        raise ValueError("Missing 131 reference")
    for row in effects:
        delta = (left-right[row["reference"]]).mean()
        if abs(delta-float(row["delta"])) > 1e-12:
            raise ValueError("131 delta mismatch")
    return tasks, left, right


def integer_weights(a, b):
    """Exact common scale of the sums of binary64 differences within tasks."""
    if a.ndim != 2 or b.shape != a.shape or not a.size:
        raise ValueError("Expected paired nonempty task-by-seed arrays")
    totals = [sum(Fraction(float(x))-Fraction(float(y)) for x, y in zip(l, r))
              for l, r in zip(a, b)]
    # The binary denominators are powers of two, so their maximum is an LCM.
    scale = max(f.denominator for f in totals)
    return [f.numerator * (scale // f.denominator) for f in totals]


def signed_ranks(weights):
    """Twice the signed midrank, with zero weights excluded from ranking."""
    nonzero = [abs(w) for w in weights if w]
    # Order the integers first, including those outside the int64 range.
    order = {v: i for i, v in enumerate(sorted(set(nonzero)))}
    ranks = iter(rankdata([order[v] for v in nonzero], method="average"))
    return [int(2*next(ranks)) * (1 if w > 0 else -1) if w else 0 for w in weights]


def exact_count(weights):
    """Number of equally or more extreme two-sided signed sums, ties included."""
    if not 1 <= len(weights) <= 20 or not all(isinstance(w, (int, np.integer)) for w in weights):
        raise ValueError("Expected 1 to 20 integer weights")
    values = list(map(int, weights))
    dtype = np.int64 if sum(map(abs, values)) <= np.iinfo(np.int64).max else object
    sums = np.zeros(1, dtype=dtype)
    for value in values:
        sums = np.concatenate((sums+value, sums-value))
    return int(np.count_nonzero(np.abs(sums) >= abs(sum(values))))


def sign_tests(a, b, library):
    weights = integer_weights(a, b)
    ranks = signed_ranks(weights)
    size = 1 << len(weights)
    result = dict(assignments=size, zeros=weights.count(0),
                  w_plus=sum(max(0, w) for w in ranks)/2,
                  w_minus=sum(max(0, -w) for w in ranks)/2)
    for key, scores in (("mean", weights), ("signed_rank", ranks)):
        count = exact_count(scores)
        p = count/size
        result[key+"_count"] = count
        result[key+"_p"] = p
        result[key+"_bonf3"] = min(1., 3*p) if library else None
    return result


def estimate(values, level):
    """One descriptive interval and signs per row of task differences."""
    n = values.shape[1]
    centers = values.mean(axis=1)
    widths = t.ppf((1+level)/2, n-1)*values.std(axis=1, ddof=1)/np.sqrt(n)
    wins = (values < -EPS).sum(axis=1)
    losses = (values > EPS).sum(axis=1)
    return [dict(delta=d, level=level, low=d-h, high=d+h, wins=w, losses=l, ties=n-w-l)
            for d, h, w, l in zip(centers, widths, wins, losses)]


def drop_pairs(tasks, values, level):
    pairs = list(combinations(range(len(tasks)), 2))
    remaining = np.stack([np.delete(values, pair) for pair in pairs])
    return [dict(omit_1=tasks[i], omit_2=tasks[j], **stats)
            for (i, j), stats in zip(pairs, estimate(remaining, level))]


def stress(tasks, differences):
    """Separable extrema over every assignment of one paired seed per task."""
    details = []
    for task, row in zip(tasks, differences):
        details.append(dict(task=task, delta=row.mean(),
                            **{f"d_{s}": d for s, d in zip(SEEDS, row)},
                            low_seed=SEEDS[row.argmin()], low_delta=row.min(),
                            high_seed=SEEDS[row.argmax()], high_delta=row.max()))
    best, worst = differences.min(axis=1), differences.max(axis=1)
    stats = dict(choices=len(SEEDS)**len(tasks), stress_low=best.mean(), stress_high=worst.mean(),
                 always_win=np.sum(worst < -EPS), always_lose=np.sum(best > EPS),
                 both_signs=np.sum((best < -EPS) & (worst > EPS)))
    return details, stats


def tables():
    tasks, left, right = read_log()
    out = dict(summary=[], tasks=[], drop_two=[], seeds=[])
    for reference, other in right.items():
        library = reference in LIBRARIES
        level = 1-.05/(3 if library else 1)
        diff = left-other
        deltas = diff.mean(axis=1)
        signs = sign_tests(left, other, library)
        pairs = drop_pairs(tasks, deltas, level)
        details, summary = stress(tasks, diff)
        out["tasks"].extend(dict(reference=reference, **r) for r in details)
        out["drop_two"].extend(dict(reference=reference, **r) for r in pairs)
        for seed, row in zip(SEEDS, estimate(diff.T, level)):
            out["seeds"].append(dict(reference=reference, seed=seed, **row))
        worst = max(pairs, key=lambda x: x["delta"])
        out["summary"].append(dict(
            reference=reference, tasks=len(tasks), delta=deltas.mean(), **signs,
            pairs=len(pairs), pair_low=min(r["delta"] for r in pairs), pair_high=worst["delta"],
            omit_1=worst["omit_1"], omit_2=worst["omit_2"],
            pair_cross_zero=sum(int(r["low"] <= 0 <= r["high"]) for r in pairs), **summary))
    return out


def encode(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def render():
    blobs = {name+".csv": encode(rows) for name, rows in tables().items()}
    checks = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    checks["131/checksums.json"] = MANIFEST
    for name in ("plan.md", "run.py"):
        text = (HERE / name).read_text(encoding="utf-8")
        checks[name] = sha256(text.encode()).hexdigest()
    blobs["checksums.json"] = (json.dumps(checks, sort_keys=True)+"\n").encode()
    return blobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blobs = render()
    if args.build:
        DEST.mkdir(exist_ok=True, parents=True)
    for name, content in blobs.items():
        path = DEST / name
        if args.build:
            path.write_bytes(content)
        elif not path.exists() or path.read_bytes() != content:
            raise ValueError(f"138 file mismatch: {path}")
    print(blobs["summary.csv"].decode(), end="")
    print("138 OK: 5 contrasts, 20 tasks, 3 seeds, 190 pairs, 2^20 sign assignments")


if __name__ == "__main__":
    main()
