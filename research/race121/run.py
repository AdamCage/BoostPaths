"""121. Isolated paired timings on the six development tasks of experiment 102."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

# These imports limit numerical thread counts before NumPy and model imports.
from research.large102 import run as large
from research.local106 import run as local
from research.paired117 import run as prior
from boostpaths.paired import PairedTableBoost
import numpy as np
import pandas as pd
from scipy.special import expit


ROOT = Path("results/121")
SEED = large.SEED
METHODS = ("racing", "paired")
METRICS = large.METRICS
TABLES = ("tasks", "means", "speed", "summary", "paths")
FILES = ("protocol.json", "runs.jsonl", *(name+".csv" for name in TABLES))
MEMORY = ("pre_peak_mib", "fit_peak_mib", "peak_mib", "final_peak_mib")
TIMING = ("cpu", "seconds", "predict_cpu", "predict")
PERFORMANCE = (*TIMING, *MEMORY, "workers")
REPRODUCE = ("raw_hash", "pred_hash", "phi_hash", "unchanged",
             "rounds", "weights", "evaluated", "error", *METRICS)
bench, digest, encode = large.bench, large.digest, large.encode


def estimator(name, warm=False):
    kwargs = dict(n_estimators=5, random_state=41) if warm else dict(random_state=SEED)
    if name == "paired":
        return PairedTableBoost(**kwargs)
    if name != "racing":
        raise ValueError("Unknown estimator")
    from boostpaths.racing import RacingTableBoost

    if warm:
        kwargs["pilot"] = 2
    return RacingTableBoost(**kwargs)


def read(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def history():
    """Resolve descriptive controls, including linkage to the actual base used by 106."""
    settings = json.loads(large.PROTOCOL.read_bytes())
    old = read(large.ARCHIVE)
    large.audit(old, settings)
    tasks = set(settings["data"])
    controls = {(r["task"], r["model"]): r for r in old}
    for r in read(local.ARCHIVE):
        if r["series"] != 102:
            continue
        task = r["task"]
        key = task, "local"
        base = controls[task, "tail"]
        if (key in controls or r["base"] != "tail" or r["seed"] != SEED
                or r["base_hash"] != base["raw_hash"] or r["n_inner"] != base["n_inner"]
                or (not r["active"] and any(r[k] != base[k] for k in ("raw_hash", "pred_hash", *METRICS)))):
            raise ValueError(f"{task} does not match the base of 106")
        controls[key] = r
    paired = {}
    for r in read(prior.OUT / "runs.jsonl"):
        if r["panel"] != 102 or r["model"] != "joint":
            continue
        task = r["task"]
        if (task in paired or r["seed"] != SEED or any(
                r[k] != v for k, v in settings["data"][task].items() if k != "n_inner")):
            raise ValueError("Different 117 design")
        paired[task] = r
    if (len(tasks) != 6 or set(paired) != tasks
            or set(controls) != {(t, m) for t in tasks for m in (*bench.METHODS, "local")}):
        raise ValueError("Incomplete controls")
    return settings["data"], paired, controls


def signature(training):
    if (local.setup(training) != json.loads(local.PROTOCOL.read_bytes())
            or prior.signature() != json.loads((prior.OUT / "protocol.json").read_bytes())):
        raise ValueError("Changed source experiment")
    data, paired, _ = history()
    files = ("research/race121/run.py", "research/race121/plan.md",
             "src/boostpaths/racing.py", "src/boostpaths/radius_pair.py",
             "src/boostpaths/group_tail.py", "src/boostpaths/local_pair.py",
             "src/boostpaths/paired.py", "src/boostpaths/tail_tree.py", "src/boostpaths/retention.py",
             "results/102/checksums.json", "results/102/protocol.json", "results/102/runs.jsonl",
             "results/106/protocol.json", "results/106/runs.jsonl",
             "results/117/protocol.json", "results/117/runs.jsonl")
    models = {n: estimator(n).get_params() for n in METHODS}
    order = sorted(data, key=lambda task: (-paired[task]["cpu"], task))
    return dict(seed=SEED, models=models, data=data, order=order,
                files={f: prior.source.hash_file(f) for f in files})


def environment():
    env = bench.previous.environment()
    env["packages"].update({pkg: version(pkg) for pkg in ("llvmlite", "threadpoolctl")})
    return env


def inputs(task, expected):
    path = large.CACHE / (task+".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            x, y, test, yt = (data[key] for key in ("x", "y", "test", "yt"))
    else:
        x, y, test, yt = large.panel.load_split(task, SEED)
    tr, val = bench.previous.split(x, y, SEED)
    if large.identity(x, y, test, yt, tr, val) != expected:
        raise ValueError(f"{task} differs from the frozen 102 inputs")
    return x, y, test, yt, tr, val


def freeze():
    if any((ROOT / f).exists() for f in (*FILES, "checksums.json")):
        raise FileExistsError("Keep the existing protocol")
    settings = signature(True)
    for task, meta in settings["data"].items():
        inputs(task, meta)
    if signature(True) != settings:
        raise ValueError("Sources changed during registration")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(encode(dict(settings, environment=environment())))
    print("Registered six pairs of independent measurements.")


def locked(training):
    payload = (ROOT / "protocol.json").read_bytes()
    settings = json.loads(payload)
    env = settings.pop("environment")
    if settings != signature(training) or (training and env != environment()):
        raise ValueError("Changed sources, inputs or training environment")
    return settings, sha256(payload).hexdigest()


def warm():
    x = np.random.default_rng(41).normal(size=(256, 16))
    y = (np.arange(256) % 2).astype(np.int8)
    for name in METHODS:
        m = estimator(name, warm=True).fit(x, y, validation_indices=np.arange(50))
        m.decision_function(x[:8])
        m.explain(x[:2], reference=x[0])
        del m
    gc.collect()


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    before = time.process_time()
    result = fn(*args, **kwargs)
    return result, time.process_time()-before, time.perf_counter()-start


def score(model, x, test, yt, paired=False):
    raw, cpu, seconds = timed(model.decision_function, test)
    peak = large.peak_mib()
    raw = np.asarray(raw, dtype=float)
    if raw.shape != yt.shape or not np.isfinite(raw).all():
        raise ValueError("Expected finite test logits")
    opts = dict(groups=np.arange(x.shape[1])) if paired else {}
    base, phi = model.explain(test[:8], reference=x[0], **opts)
    proba = np.asarray(model.predict_proba(test[:8]))
    if phi.shape != test[:8].shape or proba.shape != (8, 2):
        raise ValueError("Invalid prediction shape")
    expected = np.column_stack((expit(-raw[:8]), expit(raw[:8])))
    stats = dict(raw_hash=digest(raw), phi_hash=digest(phi), predict=seconds,
                 predict_cpu=cpu, error=float(np.max(abs(base+phi.sum(1)-raw[:8]))),
                 proba_error=float(np.max(abs(proba-expected))), **bench.previous.metrics(raw, yt))
    return stats, peak


def measure(task, name, meta, stamp, workers):
    x, y, test, yt, tr, val = inputs(task, meta)
    warm()
    model = estimator(name)
    pre = large.peak_mib()
    model, cpu, seconds = timed(model.fit, x, y, validation_indices=val)
    fit_peak = large.peak_mib()
    stats, peak = score(model, x, test, yt, paired=name == "paired")
    if name == "racing":
        base, _ = score(model.base_, x, test, yt)
        details = dict(active=bool(model.local_), retained=np.asarray(model.retained_).tolist(),
                       evaluated=np.asarray(model.evaluated_).tolist(), base=base)
    else:
        curves = model.validation_curves_
        details = dict(active=False, retained=list(range(6)), evaluated=list(map(len, curves)),
                       unchanged=digest(*(curves[i] for i in prior.KEEP)), curves_hash=digest(*curves))
    final = large.peak_mib()
    if digest(x, y, test, yt) != meta["data_hash"] or digest(tr, val) != meta["split_hash"]:
        raise ValueError("Training or prediction changed inputs")
    return dict(task=task, seed=SEED, model=name, protocol=stamp, workers=workers, **meta,
                cpu=cpu, seconds=seconds, pre_peak_mib=pre, fit_peak_mib=fit_peak,
                peak_mib=peak, final_peak_mib=final, rounds=np.asarray(model.rounds_).tolist(),
                weights=np.asarray(model.weights_).tolist(), **stats, **details)


def valid_score(r):
    return (all(bench.previous._hash_ok(r[k]) for k in ("raw_hash", "pred_hash", "phi_hash"))
            and all(0 <= r[k] < np.inf for k in ("predict_cpu", "logloss"))
            and 0 < r["predict"] < np.inf and 0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1
            and 0 <= r["error"] <= 1e-8 and 0 <= r["proba_error"] <= 1e-10)


def validate(row, meta, stamp, archived):
    task, name = row["task"], row["model"]
    lengths, evaluated, weights = (row[k] for k in ("rounds", "evaluated", "weights"))
    peak = [row[k] for k in MEMORY]
    if (row["seed"] != SEED or row["protocol"] != stamp or name not in METHODS
            or any(row[k] != v for k, v in meta.items()) or type(row["active"]) is not bool
            or not valid_score(row) or not 1 <= row["workers"] <= 12
            or not all(0 < row[k] < np.inf for k in ("seconds", "cpu"))
            or not 0 < peak[0] <= peak[1] <= peak[2] <= peak[3] < np.inf
            or not bench._probabilities(weights, 6) or len(lengths) != 6 or len(evaluated) != 6
            or any(type(n) is not int or type(t) is not int or not 0 <= n <= min(t, 768) or t < 1
                   for n, t in zip(lengths, evaluated))
            or sorted(row["retained"]) != [i for i, n in enumerate(lengths) if n > 0]):
        raise ValueError(f"Invalid record for {task}/{name}")
    if name == "paired":
        if (row["active"] or row["retained"] != list(range(6))
                or not bench.previous._hash_ok(row["curves_hash"])
                or any(row[k] != archived[k] for k in REPRODUCE)):
            raise ValueError(f"{task} failed to reproduce 117")
    else:
        base = row["base"]
        if (not valid_score(base) or any((n > 0) != (w > 0) for n, w in zip(lengths, weights))
                or (not row["active"] and any(row[k] != base[k] for k in ("raw_hash", "pred_hash", *METRICS)))):
            raise ValueError(f"Invalid racing base or retention for {task}")


def audit(rows, settings, stamp, paired):
    expected = {(task, name) for task in settings["data"] for name in METHODS}
    for r in rows:
        task = r["task"]
        key = task, r["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate fit")
        expected.remove(key)
        validate(r, settings["data"][task], stamp, paired[task])
    if expected or len({r["workers"] for r in rows}) != 1:
        raise ValueError("Missing or unpaired fits")


def isolated(task, name, stamp, workers):
    p = subprocess.run([sys.executable, "-m", "research.race121.run", "--single", task, name, stamp,
                        "--workers", str(workers)], capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{task}/{name} failed: {p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def execute(settings, stamp, workers, paired):
    jobs = [(task, m) for i, task in enumerate(settings["order"])
            for m in (METHODS if i % 2 == 0 else METHODS[::-1])]
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(jobs), workers):
            batch = jobs[start:start+workers]
            jobs_now = {pool.submit(isolated, t, m, stamp, workers): (t, m) for t, m in batch}
            for job in as_completed(jobs_now):
                row = job.result()
                task, name = jobs_now[job]
                if (row["task"], row["model"], row["workers"]) != (task, name, workers):
                    raise ValueError("Unexpected worker output")
                validate(row, settings["data"][task], stamp, paired[task])
                print(task, name, round(row["cpu"], 2), "CPU s", flush=True)
            rows.extend(f.result() for f in jobs_now)
    audit(rows, settings, stamp, paired)
    return rows


def comparable(row):
    return {k: comparable(v) if isinstance(v, dict) else v
            for k, v in row.items() if k not in PERFORMANCE}


def verify_replay(rows, saved):
    for a, b in zip(rows, saved, strict=True):
        if encode(comparable(a)) != encode(comparable(b)):
            raise ValueError(f"Replay mismatch for {a['task']}/{a['model']}")


def tables(rows, settings, stamp):
    data, paired, controls = history()
    if data != settings["data"]:
        raise ValueError("Changed panel")
    audit(rows, settings, stamp, paired)
    index = {(r["task"], r["model"]): r for r in rows}
    scores, comparisons, paths = [], [], []
    for task in sorted(data):
        r, p = (index[task, name] for name in METHODS)
        rivals = {name: controls[task, name] for name in (*bench.METHODS, "local")}
        for name, row in dict(racing=r, paired=p, base=r["base"], **rivals).items():
            source = "121" if name in (*METHODS, "base") else "106" if name == "local" else "102"
            times = PERFORMANCE if name in METHODS else ("predict_cpu", "predict") if name == "base" else ()
            scores.append(dict(task=task, model=name, source=source,
                               delta=r["logloss"]-row["logloss"],
                               **{k: row[k] for k in (*METRICS, *times)}))
        for row in (r, p):
            for i in range(6):
                paths.append(dict(task=task, model=row["model"], path=i+1,
                                  retained=i in row["retained"], weight=row["weights"][i],
                                  rounds=row["rounds"][i], evaluated=row["evaluated"][i]))
        comparisons.append(dict(task=task, n_train=r["n_train"], n_test=r["n_test"], active=r["active"],
                                retained=len(r["retained"]), racing_cpu=r["cpu"], paired_cpu=p["cpu"],
                                cpu_speedup=p["cpu"]/r["cpu"], fit_wall_speedup=p["seconds"]/r["seconds"],
                                predict_wall_speedup=p["predict"]/r["predict"],
                                delta_paired=r["logloss"]-p["logloss"],
                                delta_base=r["logloss"]-r["base"]["logloss"],
                                delta_local=r["logloss"]-controls[task, "local"]["logloss"],
                                racing_evaluated=sum(r["evaluated"]), paired_evaluated=sum(p["evaluated"]),
                                racing_refit=sum(r["rounds"]), paired_refit=sum(p["rounds"])))
    tasks = pd.DataFrame(scores)
    means = []
    for name, group in tasks.groupby("model"):
        d = group.delta
        means.append(dict(model=name, source=group.source.iloc[0], tasks=len(group),
                          **group[[*METRICS, *TIMING, *MEMORY]].mean().to_dict(),
                          delta=d.mean(), wins=int((d < -1e-12).sum()), losses=int((d > 1e-12).sum()),
                          ties=int((abs(d) <= 1e-12).sum()), worst=group.loc[d.idxmax(), "task"],
                          worst_delta=d.max()))
    speed = pd.DataFrame(comparisons)
    summary = dict(tasks=len(speed), active=speed.active.sum(), retained=speed.retained.mean(),
                   cpu_speedup=speed.paired_cpu.sum()/speed.racing_cpu.sum(),
                   median_speedup=speed.cpu_speedup.median(), geometric_speedup=np.exp(np.log(speed.cpu_speedup).mean()),
                   faster=(speed.cpu_speedup > 1.).sum())
    for name in METHODS:
        subset = tasks[tasks.model == name]
        for key in TIMING:
            summary[name+"_"+key] = subset[key].sum()
    return dict(tasks=tasks, means=pd.DataFrame(means), speed=speed,
                summary=pd.DataFrame([summary]), paths=pd.DataFrame(paths))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    mode.add_argument("--single", nargs=3)
    parser.add_argument("--workers", type=int, default=6, choices=(1, 2, 4, 6, 8, 10, 12))
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    settings, stamp = locked(bool(args.build or args.replay or args.single))
    if args.single:
        task, name, token = args.single
        if token != stamp or name not in METHODS or task not in settings["data"]:
            raise ValueError("Unknown measurement")
        row = measure(task, name, settings["data"][task], stamp, args.workers)
        print(encode(row).decode().strip(), flush=True)
        return
    archive = ROOT / "runs.jsonl"
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists() or archive.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        rows = execute(settings, stamp, args.workers, history()[1])
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed result hashes")
        rows = read(archive)
    result = tables(rows, settings, stamp)
    if args.replay:
        verify_replay(execute(settings, stamp, args.workers, history()[1]), rows)
        print(f"Verified {len(rows)} fits and all six base predictions.")
    if (args.build or args.replay) and locked(True) != (settings, stamp):
        raise ValueError("Protocol changed during the experiment")
    for name, table in result.items():
        path = ROOT / (name+".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Changed table {name}")
    if args.build:
        archive.write_bytes(b"".join(map(encode, rows)))
        manifest.write_bytes(encode(checksums()))
    for name in ("means", "speed", "summary"):
        print(result[name].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
