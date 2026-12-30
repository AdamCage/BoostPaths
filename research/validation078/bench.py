"""078. Freeze before the first fit. Replay all attempts, including overruns."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import binomtest, trim_mean

from research.hybrid071 import run, baselines
from research.hybrid071.analyze import interval
from research.sparse072.run import ours
from research.sparse072.controls import fit_control
from research.time073.budget import metrics


ROOT = Path("results/078")
CACHE = Path("outputs/validation078/runs")
SEEDS = (78011, 78012, 78013)
METHODS = ("pulse", "trees", *run.BASELINES)
CAP = 16
TABLES = ("tasks", "effects", "cost")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz", *(f"{name}.csv" for name in TABLES))


def _json(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode()


def _source_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def signature():
    from . import panel

    files = [Path(f"src/boostpaths/{m}.py") for m in (
        "direction_kernel", "contrast_kernel", "contrast", "pathcontrast", "pulse_kernel", "pulse",
    )]
    files += [Path(f"research/{name}") for name in (
        "hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py", "hybrid071/analyze.py",
        "sparse072/run.py", "sparse072/controls.py", "time073/budget.py",
        "validation078/panel.py", "validation078/plan.md", "validation078/bench.py",
    )]
    files += [Path("env/regularization/uv.lock"), Path("env/regularization/pyproject.toml")]
    tasks = list(panel.tasks())
    if len(set(tasks)) != len(tasks) or len(tasks) < 2:
        raise ValueError("Require at least two unique tasks")
    return dict(tasks=tasks, seeds=list(SEEDS), methods=list(METHODS), cap=CAP,
                files={p.as_posix(): _source_hash(p) for p in files})


def environment():
    names = ("numpy", "scipy", "scikit-learn", "numba", "pandas", *run.BASELINES)
    return dict(python=platform.python_version(), packages={name: version(name) for name in names})


def freeze():
    if (any(CACHE.glob("*.json")) or any((ROOT / f).exists() for f in ARTIFACTS)
            or (ROOT / "checksums.json").exists()):
        raise FileExistsError("Keep the existing protocol and results")
    registration = dict(signature(), environment=environment())
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as f:
        f.write((json.dumps(registration, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode())
    print(f"Frozen {len(registration['tasks'])} tasks and {len(SEEDS)} seeds")


def locked(training):
    blob = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    env = protocol.pop("environment")
    if protocol != signature():
        raise ValueError("Frozen sources or panel changed")
    if training and env != environment():
        raise ValueError("Training environment changed")
    return protocol["tasks"], sha256(blob).hexdigest()


def warm():
    """Keep initial JIT and library initialization outside all timing windows."""
    from boostpaths.pulse import PulseBoost

    x = np.random.default_rng(7).normal(size=(100, 10))
    y = (x[:, 0] > 0).astype(np.int8)
    run.warm()
    PulseBoost(random_state=7, n_estimators=5).fit(x, y).decision_function(x[:5])
    for name in run.BASELINES:
        params = baselines._configs(name, len(x), 7)[0]
        baselines._train(name, params, x, y, 2)


def split(x, y, seed):
    """Keep duplicate profiles together. Only the training labels enter retries."""
    for retry in range(32):
        train, val = run.inner_split(x, seed + 100000 * retry)
        if len(train) >= 4 and len(np.unique(y[train])) == len(np.unique(y[val])) == 2:
            return train, val
    raise ValueError(f"No nondegenerate inner split for {seed}")


def member(name, seed, x, y, test):
    from boostpaths.pulse import PulseBoost

    start = time.process_time()
    train, val = split(x, y, seed)
    if name == "pulse":
        model = PulseBoost(random_state=seed).fit(x, y, validation_indices=val)
        rounds, weights = model.rounds_, model.weights_
    else:
        fit = ours if name == "trees" else fit_control
        model, d = fit(name, x, y, train, val, seed)
        rounds, weights = d["rounds"], d["weights"]
    cpu = time.process_time() - start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=np.float64)
    predict = time.perf_counter() - start
    if raw.shape != (len(test),) or not np.isfinite(raw).all():
        raise ValueError(f"Bad predictions for {name} {seed}")
    extra = {}
    if name == "pulse":
        steps = model.estimators_[1].steps_
        extra = dict(searches=sum(int(s.searched) for s in steps),
                     chosen=sum(s.challenger is not None for s in steps))
    return raw, dict(seed=seed, split_hash=run.digest(train, val), raw_hash=run.digest(raw),
                     cpu=cpu, predict=predict, rounds=np.asarray(rounds).tolist(),
                     weights=np.asarray(weights).tolist(), **extra)


def order(task, seed):
    key = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    return np.random.default_rng([key, seed]).permutation(METHODS).tolist()


def more(count, used, limit):
    return count < CAP and limit - used >= max(1 / 64, 0.9 * used / count)


def allocate(task, seed, x, y, test, fixed=None):
    """No test labels. Fixed mode uses recorded attempts and acceptance, never new timing."""
    names = order(task, seed)
    first = {m: member(m, seed, x, y, test) for m in names}
    limit = max(0.25, *(v[1]["cpu"] for v in first.values()))
    for name in names:
        start, info = first[name]
        total, attempts, used = start.copy(), [info], info["cpu"]
        accepted = 1
        history = fixed[name] if fixed is not None else None
        while (len(attempts) < len(history["attempts"]) if history is not None
               else more(accepted, used, limit)):
            raw, info = member(name, seed + 100 * accepted, x, y, test)
            attempts.append(info)
            spent = sum(a["cpu"] for a in attempts)
            reject = (accepted == history["members"] if history is not None
                      else spent > limit)
            if reject:
                break
            used = spent
            total += raw
            accepted += 1
        yield name, start, total / accepted, attempts, accepted, limit


def compare(original, replay):
    for key in ("task", "seed", "model", "data_hash", "members", "first", "ensemble"):
        if original[key] != replay[key]:
            raise ValueError(f"Replay mismatch for {key}")
    for a, b in zip(original["attempts"], replay["attempts"], strict=True):
        for key in (a.keys() | b.keys()) - {"cpu", "predict"}:
            if a.get(key) != b.get(key):
                raise ValueError(f"Replay mismatch for member {a['seed']}, {key}")


def group(task, seed, stamp, fixed=None):
    from . import panel

    path = CACHE / f"{sha256(task.encode()).hexdigest()}-{seed}.json"
    if fixed is None and path.exists():
        rows = json.loads(path.read_bytes())
        audit(rows, [(task, seed)], stamp)
        return rows
    x, y, test, yt = panel.load_split(task, seed)
    predictions = list(allocate(task, seed, x, y, test, fixed))
    identity = run.digest(x, y, test, yt)
    rows = []
    for name, first, final, attempts, n, limit in predictions:
        row = dict(task=task, seed=seed, model=name, protocol=stamp,
                   n_train=len(y), n_test=len(yt), features=x.shape[1], data_hash=identity,
                   attempts=attempts, limit=limit, members=n, cpu=sum(a["cpu"] for a in attempts[:n]),
                   excluded_cpu=attempts[-1]["cpu"] if len(attempts) > n else 0.0,
                   first=metrics(first, yt), ensemble=metrics(final, yt))
        if fixed is not None:
            compare(fixed[name], row)
        rows.append(row)
    if fixed is None:
        audit(rows, [(task, seed)], stamp)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(_json(rows))
        tmp.replace(path)
    return rows


def _hash_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def audit(rows, jobs, stamp):
    """Reconstruct acceptance, stopping and pairings without training."""
    expected = [(t, s, m) for t, s in jobs for m in order(t, s)]
    if [(r["task"], r["seed"], r["model"]) for r in rows] != expected:
        raise ValueError("Unexpected task, seed or method order")
    for pos in range(0, len(rows), len(METHODS)):
        group_rows = rows[pos:pos + len(METHODS)]
        if any(not r["attempts"] for r in group_rows):
            raise ValueError("Missing initial member")
        limit = max(0.25, *(r["attempts"][0]["cpu"] for r in group_rows))
        sizes = {(r["data_hash"], r["n_train"], r["n_test"], r["features"]) for r in group_rows}
        if len(sizes) != 1:
            raise ValueError("Unpaired data")
        splits = {}
        for r in group_rows:
            n, attempts = r["members"], r["attempts"]
            if (r["protocol"] != stamp or not _hash_ok(r["data_hash"]) or r["limit"] != limit
                    or not isinstance(n, int) or min(r["n_train"], r["n_test"], r["features"]) < 1
                    or not 1 <= n <= len(attempts) <= min(CAP, n + 1)):
                raise ValueError("Invalid protocol, pairing or count")
            for i, a in enumerate(attempts):
                if (a["seed"] != r["seed"] + 100 * i or not _hash_ok(a["raw_hash"])
                        or not _hash_ok(a["split_hash"])
                        or splits.setdefault(i, a["split_hash"]) != a["split_hash"]):
                    raise ValueError("Unpaired inner split or bad logit digest")
                if (len(a["rounds"]) != 2 or not all(isinstance(t, int) and 1 <= t <= 768
                                                    for t in a["rounds"])
                        or len(a["weights"]) != 2
                        or not np.isclose(sum(a["weights"]), 1.0, atol=1e-10, rtol=0)
                        or min(a["weights"]) < 0
                        or not all(0 <= a[k] < np.inf for k in ("cpu", "predict"))):
                    raise ValueError("Invalid path or timing")
                if r["model"] == "pulse" and not 0 <= a["chosen"] <= a["searches"] <= a["rounds"][1]:
                    raise ValueError("Invalid Pulse counts")
            for i in range(1, n + 1):
                used = sum(a["cpu"] for a in attempts[:i])
                if used > limit or more(i, used, limit) != (i < len(attempts)):
                    raise ValueError("Invalid accepted cost or stopping decision")
            extra = attempts[-1]["cpu"] if len(attempts) > n else 0.0
            if (used != r["cpu"] or extra != r["excluded_cpu"]
                    or (len(attempts) > n and sum(a["cpu"] for a in attempts) <= limit)):
                raise ValueError("Invalid overrun")
            if n == 1 and r["first"] != r["ensemble"]:
                raise ValueError("First member changed")
            for result in (r["first"], r["ensemble"]):
                if (not _hash_ok(result["pred_hash"]) or not 0 <= result["logloss"] < np.inf
                        or not 0 <= result["brier"] <= 1 or not 0 <= result["auc"] <= 1):
                    raise ValueError("Invalid metrics")


def paired(pulse, other, level):
    """Inputs are Series indexed by task, after averaging the three seeds."""
    delta = pulse - other
    low, high = interval(delta, level)
    loo = (delta.sum() - delta) / (len(delta) - 1)
    wins, losses = int((delta < -1e-12).sum()), int((delta > 1e-12).sum())
    return dict(delta=delta.mean(), level=level, low=low, high=high,
                reduction=1 - pulse.mean() / other.mean() if other.mean() > 0 else np.nan,
                upper_1pct=interval(pulse - 0.99 * other, level)[1],
                loo_low=loo.min(), loo_high=loo.max(), median=delta.median(),
                trimmed20=trim_mean(delta, 0.2), wins=wins, losses=losses,
                ties=len(delta) - wins - losses, harm_01=(delta > 0.01).sum(),
                sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
                worst=delta.idxmax(), best=delta.idxmin())


def summarize(rows):
    scores, costs = [], []
    for r in rows:
        attempts, n = r["attempts"], r["members"]
        costs.append(dict(model=r["model"], members=n, cpu=r["cpu"], limit=r["limit"],
                          excluded_cpu=r["excluded_cpu"], total_cpu=r["cpu"] + r["excluded_cpu"],
                          extra_predict=sum(a["predict"] for a in attempts[n:]),
                          overrun=int(len(attempts) > n), capped=int(n == CAP)))
        for stage, count in (("first", 1), ("ensemble", n)):
            scores.append(dict(stage=stage, task=r["task"], model=r["model"],
                               n_train=r["n_train"], n_test=r["n_test"], features=r["features"],
                               cpu=sum(a["cpu"] for a in attempts[:count]),
                               predict=sum(a["predict"] for a in attempts[:count]),
                               members=count, **{k: r[stage][k] for k in ("logloss", "brier", "auc")}))
    costs = pd.DataFrame(costs).groupby("model", as_index=False).mean()
    grouped = pd.DataFrame(scores).groupby(["stage", "task", "model"])
    tasks = grouped.mean()
    tasks["splits"] = grouped.size()
    tasks = tasks.reset_index()
    tasks["rank"] = tasks.groupby(["stage", "task"])["logloss"].rank()
    effects = []
    for stage in ("first", "ensemble"):
        frame = tasks[tasks.stage == stage]
        losses = frame.pivot(index="task", columns="model", values="logloss")
        for model in METHODS:
            means = frame[frame.model == model].mean(numeric_only=True)
            row = dict(stage=stage, model=model, tasks=len(losses), mean_rank=means["rank"],
                       **{k: means[k] for k in ("logloss", "auc", "brier", "cpu", "predict", "members")})
            if model != "pulse":
                level = 1 - 0.05 / (3 if model in run.BASELINES else 1)
                row.update(paired(losses["pulse"], losses[model], level))
            effects.append(row)
    return {"tasks": tasks, "effects": pd.DataFrame(effects), "cost": costs}


def outputs(rows, build):
    tables = summarize(rows)
    for name, table in tables.items():
        path = ROOT / f"{name}.csv"
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Recalculation mismatch for {path}")
    print(tables["effects"].round(6).to_string(index=False))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in ARTIFACTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("freeze", "build", "replay"):
        mode.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    tasks, stamp = locked(args.build or args.replay)
    jobs = [(t, s) for t in tasks for s in SEEDS]
    archive = ROOT / "runs.jsonl.gz"
    manifest = ROOT / "checksums.json"
    if not args.build:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Result checksum failure")
        with gzip.open(archive, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        audit(rows, jobs, stamp)
        outputs(rows, False)
        if not args.replay:
            return
    elif manifest.exists():
        raise FileExistsError("Completed run exists. Use --replay to verify it.")
    else:
        CACHE.mkdir(parents=True, exist_ok=True)

    warm()
    with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
        futures = []
        for task, seed in jobs:
            fixed = None
            if args.replay:
                fixed = {r["model"]: r for r in rows if (r["task"], r["seed"]) == (task, seed)}
            futures.append(pool.submit(group, task, seed, stamp, fixed))
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()[0]
            print(f"{i}/{len(jobs)} {result['task']} {result['seed']}", flush=True)
    if locked(True) != (tasks, stamp):
        raise ValueError("Protocol changed during the run")
    if args.build:
        rows = [r for f in futures for r in f.result()]
        audit(rows, jobs, stamp)
        archive.write_bytes(gzip.compress(b"".join(map(_json, rows)), mtime=0))
        outputs(rows, True)
        manifest.write_bytes(_json(checksums()))
    else:
        print(f"Reproduced all {sum(len(r['attempts']) for r in rows)} attempts.")


if __name__ == "__main__":
    main()
