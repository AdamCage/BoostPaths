"""087. Fit only CompactBoost. The default is an offline, no-training replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import time

# 071 sets BLAS and OpenMP thread counts before model imports.
from research.hybrid071 import run as source
from research.explain079 import run as old, attribution as a
from research.explain079.report import SEEDS, METHODS, tables as original_tables
from boostpaths import compact, compact_kernel, shapley
from . import report
import numpy as np


ROOT = Path("results/087")
ARCHIVE = ROOT / "runs.jsonl.gz"
CHECKSUM = "a8e5184190d37525de048006c9c1251eee1600acd072ba8ff54d3fecdff8f78c"
TASKS = [t for t, s in source.jobs("development") if s == SEEDS[0]]


def version():
    h = sha256((CHECKSUM + old.version()).encode())
    paths = [Path(m.__file__) for m in (compact, compact_kernel, shapley, report, report.prior)]
    for path in [*paths, Path(__file__), Path(__file__).with_name("plan.md")]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def controls():
    raw = gzip.decompress((old.ROOT / "runs.jsonl.gz").read_bytes())
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("This comparison requires the archived 079 controls")
    rows = list(map(json.loads, raw.splitlines()))
    frame, _, _ = original_tables(rows, TASKS, old.version())
    with gzip.open("results/071/runs.jsonl.gz", "rt") as file:
        complete = {r["task"]: r["data_hash"] for r in map(json.loads, file)
                    if r["stage"] == "development" and r["model"] == "split" and r["seed"] == SEEDS[0]}
    expected = {}
    for r in rows:
        key = r["task"], r["seed"]
        proof = {field: r[field] for field in report.PROFILES}
        proof["full_hash"] = complete[r["task"]]
        if expected.setdefault(key, proof) != proof:
            raise ValueError(f"Different control designs: {key}")
    return frame, rows, expected


def inputs(task):
    x, y, test, yt = source.data.load_split(task, SEEDS[0])
    sample = test[:a.N_TEST]
    d = a.make_design(task, x, sample)
    tr, val = source.inner_split(x, SEEDS[0])
    parts = dict(train=x, labels=y, sample=sample, groups=d.groups, background=d.background,
                 reserve=d.reserve, orders=d.orders, random=d.random)
    meta = dict(task=task, n_train=len(y), n_test=len(yt), width=x.shape[1], groups=d.orders.shape[-1],
                data_hash=source.digest(*parts.values()), full_hash=source.digest(x, y, test, yt, tr, val),
                hashes={k: source.digest(v) for k, v in parts.items()}, sample_y=yt[:a.N_TEST].tolist())
    return (x, y, test, yt, d), meta


def verify_inputs(expected, saved=None):
    for task in TASKS:
        (x, _, _, yt, _), common = inputs(task)
        for seed in SEEDS:
            key = task, seed
            meta = dict(common, seed=seed, inner_hash=source.digest(*source.inner_split(x, seed)))
            report.match(meta, expected[key])
            if saved is not None:
                row = saved[key]
                if any(row[k] != v for k, v in meta.items()):
                    raise ValueError(f"Different inputs: {key}")
                np.testing.assert_allclose(row["test_scores"], report.scores(yt, row["test_logits"]),
                                           rtol=0, atol=1e-12)
    print(f"Matched {len(TASKS)} tasks, {len(expected)} inner splits, "
          f"{len(expected) * len(METHODS)} control runs and 071 full test hashes.")


def oracle(model, point, ref, groups):
    """Direct full-model Shapley check. Only exact input matches are dummy players."""
    ids = np.arange(len(point)) if groups is None else groups
    active = np.unique(ids[point != ref])
    d = len(active)
    if d > 10:
        return dict(changed=d)
    rows = np.tile(ref, (1 << d, 1))
    for j, field in enumerate(active):
        on = (np.arange(1 << d) & (1 << j)) != 0
        rows[np.ix_(on, ids == field)] = point[ids == field]
    logits = model.decision_function(rows)
    exact = np.zeros(ids.max()+1)
    for j, field in enumerate(active):
        for subset in range(1 << d):
            if not subset & (1 << j):
                w = 1 / (d * comb(d-1, subset.bit_count()))
                exact[field] += w * (logits[subset | (1 << j)] - logits[subset])
    base, actual = model.explain(point[None], reference=ref, groups=groups)
    np.testing.assert_allclose(base, logits[0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(actual[0], exact, atol=1e-8, rtol=0)
    return dict(changed=d, exact=exact.tolist(), estimate=actual[0].tolist())


def explain(model, x, test, d):
    sample = test[:a.N_TEST]
    refs = x[d.background]
    cpu, wall = time.process_time(), time.perf_counter()
    f, base, halves = a.contributions(model.decision_function, sample, x, d)
    c1, w1 = time.process_time(), time.perf_counter()
    origin, native = a.builtin(model, sample, x, d)
    c2, w2 = time.process_time(), time.perf_counter()
    changes = a.deletion(model.decision_function, f, sample, x, d, halves.mean(axis=1), native)
    c3, w3 = time.process_time(), time.perf_counter()
    start, group = zip(*(model.explain(sample, reference=r, groups=d.groups) for r in refs))
    grouped = np.asarray(group)
    np.testing.assert_allclose(grouped.sum(axis=2) + np.asarray(start)[:, None],
                               np.broadcast_to(f, grouped.shape[:2]), rtol=0, atol=1e-8)
    checks = {name: oracle(model, sample[0], refs[0], groups)
              for name, groups in (("columns", None), ("groups", d.groups))}
    return dict(f=f.tolist(), base=base.tolist(), halves=halves.tolist(), changes=changes.tolist(),
                native_base=origin.tolist(), native=native.tolist(), grouped_base=list(start),
                grouped=grouped.mean(axis=0).tolist(), oracle=checks,
                common_cpu=c1-cpu, common_wall=w1-wall, native_cpu=c2-c1, native_wall=w2-w1,
                mask_cpu=c3-c2, mask_wall=w3-w2)


def measure(task, seed, expected, signature):
    (x, y, test, yt, d), common = inputs(task)
    tr, val = source.inner_split(x, seed)
    meta = dict(common, seed=seed, inner_hash=source.digest(tr, val))
    report.match(meta, expected)
    cpu, wall = time.process_time(), time.perf_counter()
    model = compact.CompactBoost(random_state=seed).fit(x, y, validation_indices=val)
    fit_cpu, fit_wall = time.process_time()-cpu, time.perf_counter()-wall
    terms = [s.challenger for p in model.estimators_ for s in p.steps_ if s.challenger is not None]
    if any(c.kind == "state" or c.state != 0 or len(c.columns) > 4 for c in terms):
        raise ValueError("Unexpected recurrent or wide correction")
    attrs = explain(model, x, test, d)
    logits = model.decision_function(test)
    return dict(**meta, model="compact", version=signature, fit_cpu=fit_cpu, fit_wall=fit_wall,
                rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                counts=Counter(c.kind for c in terms), max_columns=max((len(c.columns) for c in terms), default=0),
                test_logits=logits.tolist(), test_scores=report.scores(yt, logits), **attrs)


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5))
    model = compact.CompactBoost(n_estimators=5, penalty=0).fit(x, (x[:, 0] > 0).astype(int))
    model.explain(x[:3], reference=x[5])


def build(expected, signature, workers):
    warm()
    heavy = ["adult", "taiwan", "magic", "phishing", "shoppers", "pulsar"]
    order = heavy + [t for t in TASKS if t not in heavy]
    rows = []
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        jobs = [pool.submit(measure, t, s, expected[t, s], signature) for t in order for s in SEEDS]
        for i, done in enumerate(as_completed(jobs), start=1):
            row = done.result()
            print(i, "/", len(jobs), row["task"], row["seed"], flush=True)
            rows.append(row)
    if signature != version():
        raise ValueError("Model or protocol changed while running")
    return sorted(rows, key=lambda r: (r["task"], r["seed"]))


def repeat_check(rows, saved):
    def values(row):
        return {k: v for k, v in row.items() if not k.endswith(("_cpu", "_wall"))}
    if len(rows) != len(saved) or {(r["task"], r["seed"]) for r in rows} != saved.keys():
        raise ValueError("Incomplete refit panel")
    for row in rows:
        key = row["task"], row["seed"]
        if values(row) != values(saved[key]):
            raise ValueError(f"Different refit results: {key}")
    print("All refits reproduced the archived values, excluding timings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Train and save CompactBoost")
    mode.add_argument("--repeat", action="store_true", help="Repeat all 40 fits without writing")
    mode.add_argument("--inputs", action="store_true", help="Verify inputs from the original loaders")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    baseline, old_rows, expected = controls()
    signature = version()
    if args.build:
        rows = build(expected, signature, args.workers)
    else:
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    results = report.tables(rows, baseline, old_rows, expected, signature)
    if args.inputs or args.repeat:
        index = report.index_records(rows, expected, signature)
        verify_inputs(expected, index)
        if args.repeat:
            repeat_check(build(expected, signature, args.workers), index)
    if args.build:
        ROOT.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
                       for r in rows)
        ARCHIVE.write_bytes(gzip.compress(text.encode(), compresslevel=5, mtime=0))
    report.save_or_check(results, ROOT, args.build)


if __name__ == "__main__":
    main()
