"""Post-hoc rerun of 072 on all twelve 071 challenge sources."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

from . import run
from research.hybrid071 import analyze


def challenge(task, seed, name):
    # Reuse the pilot's training code and its exact data loader. Isolate caches.
    original = run.ROOT
    try:
        run.ROOT = original / "challenge"
        return run.evaluate("pilot", task, seed, name, run.version("pilot"))
    finally:
        run.ROOT = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    stage = "challenge"
    out = Path("results/072")
    folder = run.ROOT / stage / "pilot"
    archive = out / "challenge.jsonl.gz"
    items = [(task, seed, name) for task, seed in run.run.jobs("external") for name in run.METHODS]
    if args.build:
        folder.mkdir(parents=True, exist_ok=True)
        run.run.warm()
        # Launch the most expensive jobs early.
        with ProcessPoolExecutor(args.workers, initializer=run.run.warm) as pool:
            futures = [pool.submit(challenge, *item) for item in reversed(items)]
            for j, f in enumerate(as_completed(futures)):
                print(j + 1, f.result(), flush=True)
        rows = [dict(stage=stage, **json.loads((folder / f"{t}-{s}-{m}.json").read_text()))
                for t, s, m in sorted(items)]
    else:
        with gzip.open(archive, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
    analyze.check(rows, {(stage, *key) for key in items}, {stage: run.version("pilot")})
    with gzip.open("results/071/runs.jsonl.gz", "rt", encoding="utf-8") as f:
        previous = {(r["task"], r["seed"]): r["data_hash"] for r in map(json.loads, f)}
    if any(previous[r["task"], r["seed"]] != r["data_hash"] for r in rows):
        raise ValueError("Splits differ from 071")
    tasks, effects = analyze.estimates(analyze.pd.DataFrame(rows), "sparse", run.run.BASELINES)
    print(effects.round(6).to_string(index=False))
    if args.build:
        records = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
        archive.write_bytes(gzip.compress(records.encode(), mtime=0))
    for label, frame in (("tasks", tasks), ("effects", effects)):
        content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = out / f"challenge_{label}.csv"
        if args.build:
            target.write_bytes(content)
        elif target.read_bytes() != content:
            raise ValueError(f"Mismatch in {target}")


if __name__ == "__main__":
    main()
