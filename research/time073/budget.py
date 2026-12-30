"""One process per paired job. No access to test labels during allocation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import time

from research.sparse072 import panel, run
from research.hybrid071 import analyze
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score


SEEDS = (73011, 73012)
OUT = Path("results/073")
CACHE = Path("outputs/time073")
MODELS = run.METHODS


def member(name, seed, x, y, test):
    fit = run.fit_control if name in run.run.BASELINES else run.ours
    start = time.process_time()
    train, val = run.run.inner_split(x, seed)
    if len(np.unique(y[train])) != 2:
        raise ValueError(f"{seed}: missing class")
    model, _ = fit(name, x, y, train, val, seed)
    cpu = time.process_time() - start
    start = time.perf_counter()
    logits = model.decision_function(test)
    predict = time.perf_counter() - start
    return logits, cpu, predict


def metrics(f, y):
    p = np.clip(expit(f), 1e-15, 1 - 1e-15)
    return dict(logloss=float(-np.where(y, np.log(p), np.log1p(-p)).mean()),
                brier=float(np.mean((y - p)**2)), auc=float(roc_auc_score(y, p)),
                pred_hash=run.run.digest(p))


def more(cost, used, limit):
    return limit - used >= max(1 / 64, 0.9 * used / len(cost))


def measure(task, seed, fixed=None):
    """Given archived counts, replay the fits without making timing decisions."""
    path = CACHE / f"{task}-{seed}.json"
    if fixed is None and path.exists():
        return "cached"
    x, y, test, yt = panel.load_split(task, seed)
    order = np.random.default_rng(seed).permutation(MODELS).tolist()
    first = {name: member(name, seed, x, y, test) for name in order}
    limit = max(0.25, *(v[1] for v in first.values()))
    results = []
    for name in order:
        starting, cpu, predict = first[name]
        total, cost, over = starting.copy(), [cpu], 0.0
        while (more(cost, cpu, limit) if fixed is None else len(cost) < fixed[name]["members"]):
            raw, dt, dt_predict = member(name, seed + 100 * len(cost), x, y, test)
            if fixed is None and cpu + dt > limit:
                over = dt
                break
            cost.append(dt)
            cpu += dt
            predict += dt_predict
            total += raw
        full = metrics(total / len(cost), yt)
        raw_metrics = metrics(starting, yt)
        if fixed is not None:
            if full != fixed[name]["ensemble"] or raw_metrics != fixed[name]["first"]:
                raise ValueError(f"Different predictions for {task} {seed} {name}")
        results.append(dict(task=task, seed=seed, model=name, limit=limit, cpu=cpu,
                            costs=cost, excluded_cpu=over, predict=predict, members=len(cost),
                            first=raw_metrics, ensemble=full, n_train=len(y), n_test=len(yt),
                            features=x.shape[1], data_hash=run.run.digest(x, y, test, yt)))
    if fixed is None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, allow_nan=False, sort_keys=True))
        temporary.replace(path)
    return f"{task} {seed} {limit:.3f}s " + str([row["members"] for row in results])


def jobs():
    previous = analyze.pd.read_csv("results/072/tasks.csv")
    order = previous[previous.stage == "transfer"].groupby("task").cpu.max().sort_values(ascending=False)
    if set(order.index) != set(panel.tasks()):
        raise RuntimeError("Inconsistent source list")
    return [(task, seed) for task in order.index for seed in SEEDS]


def audit(rows):
    missing = {(task, seed, name) for task, seed in jobs() for name in MODELS}
    ids = {}
    for r in rows:
        key = r["task"], r["seed"], r["model"]
        missing.remove(key)
        uid = r["limit"], r["data_hash"]
        if ids.setdefault(key[:2], uid) != uid:
            raise ValueError("Unpaired conditions")
        cost, limit = r["costs"], r["limit"]
        if (len(cost) != r["members"] or not cost or sum(cost) != r["cpu"]
                or r["cpu"] > limit or min(cost) < 0):
            raise ValueError(f"Broken budget {key}")
        for i in range(1, len(cost)):
            if not more(cost[:i], sum(cost[:i]), limit):
                raise ValueError(f"Extra member {key}")
        extra = r["excluded_cpu"]
        if more(cost, r["cpu"], limit):
            if r["cpu"] + extra <= limit:
                raise ValueError(f"Missing member {key}")
        elif extra:
            raise ValueError(f"Unexpected overshoot {key}")
    if missing:
        raise ValueError(f"{len(missing)} missing records")
    for task, seed in jobs():
        group = [r for r in rows if (r["task"], r["seed"]) == (task, seed)]
        if group[0]["limit"] != max(0.25, *(r["costs"][0] for r in group)):
            raise ValueError("Wrong common limit")


def report(rows, build):
    audit(rows)
    records = [dict(stage=kind, **r, wall=np.nan, **r[kind])
               for r in rows for kind in ("first", "ensemble")]
    frame = analyze.pd.DataFrame(records)
    frame.loc[frame.stage == "first", "cpu"] = frame[frame.stage == "first"].costs.map(lambda a: a[0])
    frame.loc[frame.stage == "first", "predict"] = np.nan
    tables, effects = analyze.estimates(frame, "sparse", run.run.BASELINES)
    budget = frame[frame.stage == "ensemble"].groupby("model").agg(
        mean_limit=("limit", "mean"), mean_cpu=("cpu", "mean"), mean_members=("members", "mean"),
        median_members=("members", "median"), mean_excluded=("excluded_cpu", "mean"),
        overshoots=("excluded_cpu", lambda s: int((s > 0).sum()))).reset_index()
    for filename, df in (("effects", effects), ("tasks", tables), ("cost", budget)):
        csv = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = OUT / (filename + ".csv")
        if build:
            target.write_bytes(csv)
        elif target.read_bytes() != csv:
            raise ValueError(f"Mismatch in {target}")
    print(effects.round(6).to_string(index=False), budget.round(4).to_string(index=False), sep="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--replay", nargs="+", help="Task names or all")
    args = parser.parse_args()
    archive = OUT / "runs.jsonl.gz"
    if not args.build:
        with gzip.open(archive, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        report(rows, False)
        if not args.replay:
            return
    CACHE.mkdir(parents=True, exist_ok=True)
    run.run.warm()
    with ProcessPoolExecutor(args.workers, initializer=run.run.warm) as pool:
        futures = []
        for task, seed in jobs():
            fixed = None
            if not args.build:
                if task not in args.replay and "all" not in args.replay:
                    continue
                fixed = {r["model"]: r for r in rows if r["task"] == task and r["seed"] == seed}
            futures.append(pool.submit(measure, task, seed, fixed))
        if not futures:
            parser.error("No tasks to replay")
        for j, f in enumerate(as_completed(futures)):
            print(j + 1, f.result(), flush=True)
    if args.build:
        rows = [r for task, seed in jobs()
                for r in json.loads((CACHE / f"{task}-{seed}.json").read_text())]
        report(rows, True)
        blob = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
        archive.write_bytes(gzip.compress(blob.encode(), mtime=0))


if __name__ == "__main__":
    main()
