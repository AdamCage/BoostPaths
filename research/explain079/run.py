"""079. Fit and explain paired models. Without --build, only verify the archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

# Single-threaded BLAS/OpenMP settings in the 071 runner precede model imports.
from research.hybrid071 import run as source
from research.sparse072 import run as benchmark
from research.sparse072.controls import fit_control
from boostpaths import pulse, pulse_kernel
import numpy as np

from . import attribution as a
from .report import METHODS, SEEDS, report


ROOT = Path("results/079")


def version():
    files = [Path(m.__file__) for m in (pulse, pulse_kernel, a)]
    files += [Path(__file__), Path(__file__).with_name("plan.md")]
    h = sha256(benchmark.version("pilot").encode())
    for path in files:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def fit(name, x, y, tr, val, seed):
    if name == "pulse":
        model = pulse.PulseBoost(random_state=seed).fit(x, y, validation_indices=val)
        return model, {"rounds": model.rounds_.tolist(), "weights": model.weights_.tolist()}
    if name == "trees":
        return benchmark.ours(name, x, y, tr, val, seed)
    if name not in source.BASELINES:
        raise ValueError(f"Unknown control: {name}")
    return fit_control(name, x, y, tr, val, seed)


def measure(name, seed, x, y, tr, val, sample, design):
    start, w0 = time.process_time(), time.perf_counter()
    model, meta = fit(name, x, y, tr, val, seed)
    trained, w1 = time.process_time(), time.perf_counter()
    f, base, halves = a.contributions(model.decision_function, sample, x, design)
    explained, w2 = time.process_time(), time.perf_counter()
    native = None
    builtin = {}
    if name in ("pulse", "trees"):
        ref, native = a.builtin(model, sample, x, design)
        builtin = dict(native_base=ref.tolist(), native=native.tolist())
    internal, w3 = time.process_time(), time.perf_counter()
    changes = a.deletion(model.decision_function, f, sample, x, design, halves.mean(axis=1), native)
    masked, w4 = time.process_time(), time.perf_counter()
    row = dict(model=name, seed=seed, rounds=meta["rounds"], weights=meta["weights"],
               f=f.tolist(), base=base.tolist(), halves=halves.tolist(), changes=changes.tolist(),
               fit_cpu=trained-start, common_cpu=explained-trained, mask_cpu=masked-internal,
               fit_wall=w1-w0, common_wall=w2-w1, mask_wall=w4-w3,
               **builtin)
    if builtin:
        row["native_cpu"] = internal - explained
        row["native_wall"] = w3 - w2
    return row


def evaluate(task, seed, signature):
    x, y, test, _ = source.data.load_split(task, SEEDS[0])
    sample = test[:a.N_TEST]
    tr, val = source.inner_split(x, seed)
    design = a.make_design(task, x, sample)
    identity = source.digest(x, y, sample, design.groups, design.background, design.reserve,
                             design.orders, design.random)
    result = []
    for method in METHODS:
        row = measure(method, seed, x, y, tr, val, sample, design)
        result.append(dict(task=task, version=signature, data_hash=identity,
                           inner_hash=source.digest(tr, val), n_train=len(y), width=x.shape[1],
                           groups=design.orders.shape[-1], **row))
    return result


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5))
    model = pulse.PulseBoost(n_estimators=3).fit(x, (x[:, 0] > 0).astype(int))
    model.explain(x[:3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Fit the 20 paired tasks")
    mode.add_argument("--pilot", action="store_true", help="Run only rice without saving files")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    tasks = [t for t, seed in source.jobs("development") if seed == SEEDS[0]]
    archive = ROOT / "runs.jsonl.gz"
    signature = version()
    if args.pilot:
        warm()
        rows = [r for seed in SEEDS for r in evaluate("rice", seed, signature)]
        report(rows, ["rice"], signature, ROOT, pilot=True)
        return
    if args.build:
        warm()
        # Schedule the longest expected fits first. Ordering never enters a seed.
        heavy = ["adult", "taiwan", "magic", "phishing", "shoppers", "pulsar"]
        order = heavy + [t for t in tasks if t not in heavy]
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=warm) as workers:
            jobs = [workers.submit(evaluate, task, seed, signature) for task in order for seed in SEEDS]
            for i, done in enumerate(as_completed(jobs), start=1):
                group = done.result()
                rows.extend(group)
                print(i, "/", len(jobs), group[0]["task"], group[0]["seed"], flush=True)
        rows.sort(key=lambda r: (r["task"], r["model"], r["seed"]))
        payload = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
                          for r in rows).encode()
        ROOT.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(gzip.compress(payload, compresslevel=5, mtime=0))
    else:
        with gzip.open(archive, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    report(rows, tasks, signature, ROOT, build=args.build)


if __name__ == "__main__":
    main()
