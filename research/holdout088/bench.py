"""088. Locked six-way panel, paired first fits and CPU-capped repeats."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

# Set the same thread limits as 078 before importing numerical libraries.
from research.validation078 import bench as previous
from research.validation078.bench import _hash_ok, _json, _source_hash, environment
from research.hybrid071 import run
from research.hybrid071.analyze import interval
from research.time073.budget import metrics
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path("results/088")
CACHE = Path("outputs/holdout088/runs")
SEEDS = (88011, 88012, 88013)
METHODS = ("compact", *previous.METHODS)
CAP = 16
WIDTH = 25
SIZE = 2000
TABLES = ("tasks", "effects", "cost", "strata", "heterogeneity")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz", *(f"{name}.csv" for name in TABLES))


def signature():
    from . import panel

    files = [Path(f"src/boostpaths/{m}.py") for m in (
        "direction_kernel", "contrast_kernel", "contrast", "pathcontrast", "pulse_kernel", "pulse",
        "compact_kernel", "compact", "shapley",
    )]
    files += [Path(f"research/{name}") for name in (
        "hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py", "hybrid071/analyze.py",
        "sparse072/run.py", "sparse072/controls.py", "time073/budget.py",
        "validation078/bench.py", "holdout088/panel.py", "holdout088/plan.md", "holdout088/bench.py",
    )]
    files += [Path("env/regularization/uv.lock"), Path("env/regularization/pyproject.toml")]
    tasks = list(panel.tasks())
    if len(set(tasks)) != len(tasks) or len(tasks) < 2:
        raise ValueError("Require at least two unique tasks")
    return dict(tasks=tasks, seeds=list(SEEDS), methods=list(METHODS), cap=CAP,
                width=WIDTH, size=SIZE,
                files={p.as_posix(): _source_hash(p) for p in files})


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
    from boostpaths.compact import CompactBoost

    previous.warm()
    x = np.random.default_rng(7).normal(size=(100, 10))
    y = (x[:, 0] > 0).astype(np.int8)
    CompactBoost(random_state=7, n_estimators=5).fit(x, y).decision_function(x[:5])


def member(name, seed, x, y, test):
    if name != "compact":
        return previous.member(name, seed, x, y, test)
    from boostpaths.compact import CompactBoost

    start = time.process_time()
    train, val = previous.split(x, y, seed)
    model = CompactBoost(random_state=seed).fit(x, y, validation_indices=val)
    cpu = time.process_time() - start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=np.float64)
    predict = time.perf_counter() - start
    if raw.shape != (len(test),) or not np.isfinite(raw).all():
        raise ValueError(f"Bad predictions for {name} {seed}")
    steps = model.estimators_[1].steps_
    kinds = Counter(s.challenger.kind for s in steps if s.challenger is not None)
    return raw, dict(seed=seed, split_hash=run.digest(train, val), raw_hash=run.digest(raw),
                     searches=sum(int(s.searched) for s in steps), chosen=sum(kinds.values()),
                     kinds=dict(kinds),
                     cpu=cpu, predict=predict, rounds=np.asarray(model.rounds_).tolist(),
                     weights=np.asarray(model.weights_).tolist())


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


def group(task, seed, stamp, fixed=None):
    from . import panel

    path = CACHE / f"{sha256(task.encode()).hexdigest()}-{seed}.json"
    if fixed is None and path.exists():
        rows = json.loads(path.read_bytes())
        audit(rows, [(task, seed)], stamp)
        return rows
    x, y, test, yt = panel.load_split(task, seed)
    before = run.digest(x, y, test)
    predictions = list(allocate(task, seed, x, y, test, fixed))
    if run.digest(x, y, test) != before:
        raise ValueError("A model modified shared data")
    identity = run.digest(x, y, test, yt)
    rows = []
    for name, first, final, attempts, n, limit in predictions:
        row = dict(task=task, seed=seed, model=name, protocol=stamp,
                   n_train=len(y), n_test=len(yt), features=x.shape[1], data_hash=identity,
                   attempts=attempts, limit=limit, members=n, cpu=sum(a["cpu"] for a in attempts[:n]),
                   excluded_cpu=attempts[-1]["cpu"] if len(attempts) > n else 0.0,
                   first=metrics(first, yt), ensemble=metrics(final, yt))
        if fixed is not None:
            for key in ("n_train", "n_test", "features", "protocol"):
                if fixed[name][key] != row[key]:
                    raise ValueError(f"Replay mismatch for {key}")
            previous.compare(fixed[name], row)
        rows.append(row)
    if fixed is None:
        audit(rows, [(task, seed)], stamp)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(_json(rows))
        tmp.replace(path)
    return rows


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
                if r["model"] in ("pulse", "compact"):
                    if not 0 <= a["chosen"] <= a["searches"] <= a["rounds"][1]:
                        raise ValueError("Invalid hybrid counts")
                if r["model"] == "compact" and (
                        any(type(k) is not int or k < 1 for k in a["kinds"].values())
                        or sum(a["kinds"].values()) != a["chosen"]):
                    raise ValueError("Invalid Compact direction counts")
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


def _stratum(delta):
    """Keep empty and singleton cells in the report. Intervals need replication."""
    count = len(delta)
    low, high = interval(delta, 0.95) if count >= 2 else (np.nan, np.nan)
    wins = int((delta < -1e-12).sum())
    losses = int((delta > 1e-12).sum())
    return dict(tasks=count, delta=delta.mean(), low=low, high=high,
                median=delta.median() if count else np.nan,
                wins=wins, ties=count - wins - losses, losses=losses)


def _welch(right, left):
    """Independent task groups. Report a point estimate even with singleton cells."""
    diff = right.mean() - left.mean()
    nr, nl = len(right), len(left)
    low = high = np.nan
    if min(nr, nl) >= 2:
        vr, vl = right.var(ddof=1) / nr, left.var(ddof=1) / nl
        if vr + vl > 0:
            df = (vr + vl)**2 / (vr**2 / (nr - 1) + vl**2 / (nl - 1))
            half = t.ppf(0.975, df) * np.sqrt(vr + vl)
            low, high = diff - half, diff + half
    return dict(right_tasks=nr, left_tasks=nl, right_delta=right.mean(), left_delta=left.mean(),
                difference=diff, low=low, high=high)


def subgroups(stage, frame, losses):
    """Fixed thresholds on training dimensions averaged over the three outer splits."""
    dims = frame[frame.model == "compact"].set_index("task").loc[losses.index]
    wide = dims.features > WIDTH
    large = dims.n_train > SIZE
    masks = dict(narrow=~wide, wide=wide, small=~large, large=large,
                 small_narrow=~large & ~wide, small_wide=~large & wide,
                 large_narrow=large & ~wide, large_wide=large & wide)
    strata, contrasts = [], []
    pairs = [("compact", model) for model in METHODS[1:]] + [("pulse", "catboost")]
    for model, reference in pairs:
        key = dict(stage=stage, model=model, reference=reference)
        delta = losses[model] - losses[reference]
        cells = {k: delta[mask] for k, mask in masks.items()}
        for name, cell in cells.items():
            strata.append(dict(**key, group=name, **_stratum(cell)))
        for right, left in (("wide", "narrow"), ("large", "small"),
                            ("small_wide", "small_narrow"), ("large_wide", "large_narrow")):
            contrasts.append(dict(**key, right=right, left=left, **_welch(cells[right], cells[left])))
    return strata, contrasts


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
    effects, strata, contrasts = [], [], []
    for stage in ("first", "ensemble"):
        frame = tasks[tasks.stage == stage]
        losses = frame.pivot(index="task", columns="model", values="logloss")
        for model in METHODS:
            means = frame[frame.model == model].mean(numeric_only=True)
            row = dict(stage=stage, model=model, tasks=len(losses), mean_rank=means["rank"],
                       **{k: means[k] for k in ("logloss", "auc", "brier", "cpu", "predict", "members")})
            if model != "compact":
                external = model in run.BASELINES
                level = 1 - 0.05 / (3 if external else 2)
                row.update(previous.paired(losses["compact"], losses[model], level))
                row["family"] = "libraries" if external else "internal"
                if stage == "first":
                    row["upper_negative"] = row["high"] < 0
                    row["confirmed"] = row["upper_negative"] and row["loo_high"] < 0
            effects.append(row)
        groups, differences = subgroups(stage, frame, losses)
        strata.extend(groups)
        contrasts.extend(differences)
    for family in ("libraries", "internal"):
        primary = [r for r in effects if r["stage"] == "first" and r.get("family") == family]
        passed = all(r["confirmed"] for r in primary)
        for row in primary:
            row["family_pass"] = passed
    return {"tasks": tasks, "effects": pd.DataFrame(effects), "cost": costs,
            "strata": pd.DataFrame(strata), "heterogeneity": pd.DataFrame(contrasts)}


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
