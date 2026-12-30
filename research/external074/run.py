"""Additional tasks. Freeze the panel and code before collecting the first run."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path

from research.time073 import budget
from research.hybrid071 import analyze
from . import panel
import numpy as np
import pandas as pd


ROOT = Path("results/074")
CACHE = Path("outputs/external074/runs")
SEEDS = (74011, 74012, 74013)


def jobs():
    return [(task, seed) for task in panel.tasks() for seed in SEEDS]


def signature():
    files = [Path(f"src/boostpaths/{name}.py") for name in
             ("direction_kernel", "contrast_kernel", "contrast", "pathcontrast")]
    files += [Path(f"research/{name}") for name in
              ("hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py",
               "sparse072/run.py", "sparse072/controls.py", "time073/budget.py",
               "external074/panel.py", "external074/plan.md", "external074/run.py",
               "hybrid071/analyze.py")]
    return dict(tasks=panel.tasks(), seeds=list(SEEDS),
                files={p.as_posix(): sha256(p.read_bytes()).hexdigest() for p in files})


def group(task, seed, fixed=None):
    path = CACHE / f"{task}-{seed}.json"
    if fixed is None and path.exists():
        return "cached"
    x, y, test, yt = panel.load_split(task, seed)
    key = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    order = np.random.default_rng([key, seed]).permutation(budget.MODELS).tolist()
    first = {name: budget.member(name, seed, x, y, test) for name in order}
    limit = max(0.25, *(v[1] for v in first.values()))
    fitted = []
    data_hash = budget.run.run.digest(x, y, test, yt)
    for name in order:
        starting, cpu, predict = first[name]
        total, cost, over = starting.copy(), [cpu], 0.0
        pred_times = [predict]
        while (budget.more(cost, cpu, limit) if fixed is None else len(cost) < fixed[name]["members"]):
            raw, dt, seconds = budget.member(name, seed + 100 * len(cost), x, y, test)
            pred_times.append(seconds)
            if fixed is None and cpu + dt > limit:
                over = dt
                break
            cost.append(dt)
            cpu += dt
            total += raw
        fitted.append((name, starting, total / len(cost), cost, pred_times, over))

    rows = []
    for name, f, z, cost, pred_times, over in fitted:
        result = dict(task=task, seed=seed, model=name, limit=limit, cpu=sum(cost), costs=cost,
                      excluded_cpu=over, pred_times=pred_times, members=len(cost),
                      first=budget.metrics(f, yt), ensemble=budget.metrics(z, yt),
                      n_train=len(y), n_test=len(yt), features=x.shape[1], data_hash=data_hash)
        if fixed is not None:
            if any(fixed[name][k] != result[k] for k in ("data_hash", "first", "ensemble")):
                raise ValueError(f"{task}, {seed}, {name} did not reproduce")
        rows.append(result)
    if fixed is None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, sort_keys=True, allow_nan=False))
        tmp.replace(path)
    return f"{task} {seed} {limit:.2f}s"


def report(rows, build):
    missing = {(t, s, m) for t, s in jobs() for m in budget.MODELS}
    ids = {}
    records = []
    for r in rows:
        key = r["task"], r["seed"], r["model"]
        missing.remove(key)
        uid = r["limit"], r["data_hash"]
        if ids.setdefault(key[:2], uid) != uid:
            raise ValueError("Unpaired conditions")
        cost = r["costs"]
        if (len(cost) != r["members"] or not cost or sum(cost) != r["cpu"]
                or r["cpu"] > r["limit"] or min(cost) < 0):
            raise ValueError(f"Broken budget {key}")
        for i in range(1, len(cost) + 1):
            attempted = i < len(cost) or r["excluded_cpu"] > 0
            if budget.more(cost[:i], sum(cost[:i]), r["limit"]) != attempted:
                raise ValueError(f"Incorrect stopping {key}")
        if r["excluded_cpu"] and r["cpu"] + r["excluded_cpu"] <= r["limit"]:
            raise ValueError(f"Incorrect overshoot {key}")
        for stage in ("first", "ensemble"):
            n = 1 if stage == "first" else len(cost)
            row = dict(r, stage=stage, wall=np.nan, cpu=sum(cost[:n]),
                       predict=sum(r["pred_times"][:n]), **r[stage])
            records.append(row)
    if missing:
        raise ValueError("Missing models")
    for task, seed in jobs():
        group_rows = [r for r in rows if (r["task"], r["seed"]) == (task, seed)]
        if group_rows[0]["limit"] != max(0.25, *(r["costs"][0] for r in group_rows)):
            raise ValueError("Invalid common ceiling")
    tasks, effects = analyze.estimates(pd.DataFrame(records), "sparse", budget.run.run.BASELINES)
    print(effects.round(6).to_string(index=False))
    cost = pd.DataFrame(rows).groupby("model", as_index=False)[["members", "cpu", "excluded_cpu", "limit"]].mean()
    for name, df in (("effects", effects), ("tasks", tasks), ("cost", cost)):
        blob = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = ROOT / f"{name}.csv"
        if build:
            target.write_bytes(blob)
        elif target.read_bytes() != blob:
            raise ValueError(f"Summary mismatch {target}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    lock = ROOT / "protocol.json"
    if args.freeze:
        if lock.exists() or any(CACHE.glob("*.json")):
            raise FileExistsError("Keep the existing protocol")
        lock.write_bytes((json.dumps(signature(), indent=2, sort_keys=True) + "\n").encode())
        print(f"Frozen {len(jobs())} splits")
        return
    if json.loads(lock.read_text()) != signature():
        raise ValueError("Source or task list mismatch")
    archive = ROOT / "runs.jsonl.gz"
    if not args.build:
        with gzip.open(archive, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        report(rows, False)
        if not args.replay:
            return
    CACHE.mkdir(parents=True, exist_ok=True)
    budget.run.run.warm()
    with ProcessPoolExecutor(args.workers, initializer=budget.run.run.warm) as pool:
        futures = []
        for task, seed in jobs():
            fixed = None if args.build else {r["model"]: r for r in rows
                                           if r["task"] == task and r["seed"] == seed}
            futures.append(pool.submit(group, task, seed, fixed))
        for j, f in enumerate(as_completed(futures)):
            print(j + 1, f.result(), flush=True)
    if args.build:
        rows = [r for t, s in jobs() for r in json.loads((CACHE / f"{t}-{s}.json").read_text())]
        report(rows, True)
        blob = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
        archive.write_bytes(gzip.compress(blob.encode(), mtime=0))


if __name__ == "__main__":
    main()
