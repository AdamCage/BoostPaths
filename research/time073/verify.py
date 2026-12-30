"""Independent, standard-library audit of the model comparisons and file hashes."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean


MANIFEST = Path("results/075/manifest.json")
SOURCES = ("hybrid071", "sparse072", "time073", "external074", "step075")
SERIES = ("071", "072", "073", "074")


def hashes():
    paths = [Path(f"src/boostpaths/{name}.py") for name in
             ("contrast", "contrast_kernel", "pathcontrast", "direction_kernel",
              "holdout_data", "random_sources")]
    paths += [p for d in SOURCES for p in (Path("research") / d).glob("*.py")]
    paths += [p for s in (*SERIES, "075") for p in (Path("results") / s).glob("*")
              if p.is_file() and p != MANIFEST and p.suffix in (".gz", ".csv", ".html")]
    paths += [Path("env/regularization/uv.lock"), Path("results/074/protocol.json")]
    paths += [Path(f"research/{d}/plan.md") for d in SOURCES]
    paths += [Path(f"research/{d}/laws_plan.md") for d in SOURCES[:2]]
    return {p.as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def close(actual, written):
    if not math.isclose(actual, float(written), rel_tol=1e-10, abs_tol=1e-11):
        raise ValueError(f"{actual} != {written}")


def check(series, challenge=False):
    root = Path("results") / series
    prefix = "challenge_" if challenge else ""
    target = root / ("challenge.jsonl.gz" if challenge else "runs.jsonl.gz")
    with gzip.open(target, "rt", encoding="utf-8") as src:
        rows = [json.loads(line) for line in src]
    expected = {"071": 492, "072": 132 if challenge else 1872, "073": 1008, "074": 450}[series]
    ids = {(r["task"], r["seed"], r["model"]) for r in rows}
    if len(rows) != expected or len(ids) != expected:
        raise ValueError(f"{series} missing or duplicate fits")
    primary = "split" if series == "071" else "sparse"
    losses = defaultdict(list)
    splits = defaultdict(set)
    for r in rows:
        key = r["task"], r["seed"]
        splits[key].add(r["data_hash"])
        if series in ("073", "074"):
            if sum(r["costs"]) != r["cpu"] or r["cpu"] > r["limit"]:
                raise ValueError(f"Budget violation {key}")
            for stage in ("first", "ensemble"):
                losses[stage, r["model"], r["task"]].append(r[stage]["logloss"])
        else:
            losses[r["stage"], r["model"], r["task"]].append(r["logloss"])
    if any(len(s) != 1 for s in splits.values()) or len(splits) * 6 != expected:
        raise ValueError(f"{series} splits do not match")
    by_task = read_csv(root / f"{prefix}tasks.csv")
    if len(by_task) != len(losses):
        raise ValueError("Missing task summaries")
    means = defaultdict(dict)
    for r in by_task:
        stage, name, task = (r[k] for k in ("stage", "model", "task"))
        values = losses[stage, name, task]
        if len(values) != int(r["splits"]):
            raise ValueError(f"Unexpected split count for {task}")
        means[stage, name][task] = mean(values)
        close(mean(values), r["logloss"])
    effects = read_csv(root / f"{prefix}effects.csv")
    if len(effects) != len(means):
        raise ValueError("Missing method summaries")
    for row in effects:
        stage, name = row["stage"], row["model"]
        ref, cur = means[stage, primary], means[stage, name]
        close(mean(cur.values()), row["logloss"])
        if name == primary:
            continue
        d = [ref[k] - cur[k] for k in ref]
        close(mean(d), row["delta"])
        close(1 - mean(ref.values()) / mean(cur.values()), row["reduction"])
        close(sum(v < -1e-12 for v in d), row["wins"])
        close(max((sum(d) - v) / (len(d) - 1) for v in d), row["loo_high"])
    print(f"{target}: {len(rows)} models/ensembles, {len(splits)} paired splits")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for series in SERIES:
        check(series)
    check("072", challenge=True)
    records = hashes()
    if args.build:
        MANIFEST.write_bytes((json.dumps(records, indent=2, sort_keys=True) + "\n").encode())
    saved = json.loads(MANIFEST.read_text())
    if records != saved:
        bad = sorted(k for k in set(records) | set(saved) if records.get(k) != saved.get(k))
        raise ValueError(f"Files changed: {bad}")
    print(f"{len(records)} hashes checked")


if __name__ == "__main__":
    main()
