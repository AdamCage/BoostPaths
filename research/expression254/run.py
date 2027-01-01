"""Run from the repository root with the locked regularization environment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import os

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"

from .experiment import CACHE, OUT, check, freeze, seal, search, warm, write, sha
from .evaluation import external


def stage(fn, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=warm) as pool:
        futures = [pool.submit(fn, job) for job in jobs]
        for j, task in enumerate(as_completed(futures)):
            print(fn.__name__, j + 1, len(jobs), task.result(), flush=True)


def evaluate(workers):
    protocol, cases = check()
    blob = (OUT / "decisions.jsonl.gz").read_bytes()
    decision = sha(blob)
    if decision != (OUT / "decisions.sha256").read_text().split()[0]:
        raise ValueError("Wrong decisions hash")
    states = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if [s["key"] for s in states] != sorted(cases):
        raise ValueError("Incomplete decision set")
    stage(
        external,
        [(s["key"], cases[s["key"]], protocol, s, decision) for s in states],
        workers,
    )
    paths = [CACHE / protocol / decision / (key + ".json") for key in sorted(cases)]
    rows = b"".join(p.read_bytes() for p in paths)
    write(OUT / "external.jsonl.gz", gzip.compress(rows, compresslevel=6, mtime=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "search", "external", "all"])
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    protocol, cases = freeze() if args.stage in ("freeze", "all") else check()
    print("protocol", protocol, len(cases), flush=True)
    if args.stage in ("all", "search") and not (OUT / "decisions.jsonl.gz").exists():
        # Expensive jobs first, never reorder candidates within a method.
        keys = sorted(cases, key=lambda k: (not cases[k]["real"], cases[k]["small"], k))
        stage(search, [(key, cases[key], protocol) for key in keys], args.workers)
        seal(protocol, cases)
    if args.stage in ("all", "external"):
        evaluate(args.workers)


if __name__ == "__main__":
    main()
