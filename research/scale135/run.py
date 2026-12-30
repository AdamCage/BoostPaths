"""135. Isolated AdaptiveTableBoost timings, trace storage and path-three diagnostics."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

# 121 sets BLAS and OpenMP thread counts before model imports.
from research.race121 import run as race
from boostpaths.adaptive_paths import smooth_tables
from boostpaths.adaptive_table import AdaptiveTableBoost
import numpy as np
import pandas as pd


ROOT = Path("results/135")
large, prior = race.large, race.prior
digest, encode = race.digest, race.encode
SEED = race.SEED
TABLES = ("tasks", "means", "third", "paths", "memory")
FILES = ("protocol.json", "runs.jsonl", *(n+".csv" for n in TABLES))
PERFORMANCE = (*race.PERFORMANCE, "curve_cpu", "refit_cpu", "select_cpu")
KEEP = prior.KEEP
LIBS = race.bench.run.BASELINES
MIB = 2**20


def history(training):
    settings, stamp = race.locked(training)
    if any(module.checksums() != json.loads((root / "checksums.json").read_bytes())
           for module, root in ((large, large.OUT), (race, race.ROOT))):
        raise ValueError("Changed historical archive")
    data, original, old = race.history()
    rows = race.read(race.ROOT / "runs.jsonl")
    race.audit(rows, settings, stamp, original)
    controls = {(r["task"], r["model"]): r for r in rows}
    for task in data:
        for name in LIBS:
            controls[task, name] = old[task, name]
    return settings, controls


def signature(training):
    settings, _ = history(training)
    files = ("research/scale135/run.py", "research/scale135/plan.md",
             "research/race121/run.py", "results/121/checksums.json", "results/121/protocol.json",
             "src/boostpaths/adaptive_table.py", "src/boostpaths/adaptive_paths.py",
             "src/boostpaths/adaptive_kernel.py", "src/boostpaths/adaptive_split.py",
             "src/boostpaths/tail.py", "src/boostpaths/retention.py", "src/boostpaths/tail_tree.py")
    return dict(seed=SEED, data=settings["data"], order=settings["order"],
                model=AdaptiveTableBoost(random_state=SEED).get_params(),
                files={f: prior.source.hash_file(f) for f in files})


def freeze():
    if any((ROOT / f).exists() for f in (*FILES, "checksums.json")):
        raise FileExistsError("Keep the existing protocol")
    cfg = signature(True)
    for task, meta in cfg["data"].items():
        race.inputs(task, meta)
    if cfg != signature(True):
        raise ValueError("Sources changed during registration")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(encode(dict(cfg, environment=race.environment())))
    print("All six large designs verified.")


def locked(training):
    blob = (ROOT / "protocol.json").read_bytes()
    cfg = json.loads(blob)
    env = cfg.pop("environment")
    if cfg != signature(training) or (training and env != race.environment()):
        raise ValueError("Changed sources, inputs or training environment")
    return cfg, sha256(blob).hexdigest()


def storage(evaluated, n, pairs, cap):
    return dict(trace_bytes=8*n*sum(evaluated), max_trace_bytes=8*n*6*cap,
                signs_bytes=8*n*2*pairs, loss_block_bytes=8*n*max(evaluated))


def profile(model, x, y, val):
    """Keep the original arrays replaced by smooth_tables, never a copy of the traces."""
    curve, refit, select = model._fit_curve, model._refit, model.select
    before, info = {}, dict(curve_cpu=[], refit_cpu=[])

    def trace(i, *args):
        result, cpu, _ = race.timed(curve, i, *args)
        info["curve_cpu"].append(cpu)
        return result

    def choose(curves, traces, vy):
        sizes = storage(list(map(len, curves)), len(vy), model.pairs, model.n_estimators)
        if (len(traces) != 6 or sum(t.nbytes for t in traces) != sizes["trace_bytes"]
                or any(t.dtype != np.float64 or t.shape != (len(c), len(vy))
                       for t, c in zip(traces, curves, strict=True))):
            raise ValueError("Wrong validation logit storage")
        result, cpu, _ = race.timed(select, curves, traces, vy)
        info.update(sizes, select_cpu=cpu)
        return result

    def fit_path(i, *args):
        path, cpu, _ = race.timed(refit, i, *args)
        info["refit_cpu"].append(cpu)
        if i in KEEP:
            # collapse scales in place. The subsequent projection replaces the arrays.
            before[i] = [step.tree.values for step in path.steps_]
        return path

    with patch.object(model, "_fit_curve", trace), patch.object(model, "_refit", fit_path), \
            patch.object(model, "select", choose):
        _, cpu, seconds = race.timed(model.fit, x, y, validation_indices=val)
    return before, dict(info, cpu=cpu, seconds=seconds)


def loss(z, y):
    return race.bench.previous.metrics(z, y)["logloss"]


def influence(model, x, test, yt, before, stats):
    """After all scoring, replay smoothing with six and then five votes."""
    paths = model.estimators_
    w = model.weights_
    path = paths[2]
    z = [p.decision_function(test) for p in paths]
    raw = sum(a*b for a, b in zip(w, z, strict=True))
    if digest(raw) != stats["raw_hash"]:
        raise ValueError("Prediction changed")
    info = dict(levels=sum(len(t.kind) for t in path.estimators_),
                multi=sum(int((t.kind > 1).sum()) for t in path.estimators_),
                paired=sum(int(t.paired) for t in path.estimators_),
                third_hash=digest(z[2]), third_loss=loss(z[2], yt))
    mass = sum(w[i] for i in KEEP)
    if mass == 0:
        return dict(info, contrast=None)
    # Preserve exact arithmetic when the third path has zero direct coefficient.
    weights = [w[i] / mass if w[2] else w[i] for i in KEEP]
    direct = sum(a*z[i] for a, i in zip(weights, KEEP, strict=True))
    if w[2] == 0. and not np.array_equal(raw, direct):
        raise ValueError("Zero-weight path changed mixture")

    def restore():
        for i in KEEP:
            for step, original in zip(paths[i].steps_, before[i], strict=True):
                step.tree.values = original

    strength = model.shrink*min(1., 2000./len(x))
    restore()
    keep = smooth_tables(paths, x, strength)
    if not np.array_equal(keep, model.retention_) or digest(model.decision_function(test)) != stats["raw_hash"]:
        raise ValueError("Failed to reconstruct six-vote smoothing")
    restore()
    subset = [paths[i] for i in KEEP]
    keep5 = smooth_tables(subset, x, strength)
    five = sum(a*p.decision_function(test) for a, p in zip(weights, subset, strict=True))
    return dict(info, contrast=dict(direct_hash=digest(direct), five_hash=digest(five),
                                    direct_loss=loss(direct, yt), five_loss=loss(five, yt),
                                    direct_abs=float(abs(raw-direct).mean()),
                                    direct_max=float(abs(raw-direct).max()),
                                    smoothing_abs=float(abs(direct-five).mean()),
                                    smoothing_max=float(abs(direct-five).max()),
                                    keep_max=float(abs(keep-keep5).max())))


def measure(task, meta, stamp, workers):
    x, y, test, yt, tr, val = race.inputs(task, meta)
    toy = np.random.default_rng(41).normal(size=(256, 16))
    warm = AdaptiveTableBoost(random_state=41, n_estimators=5)
    warm.fit(toy, np.arange(256) % 2, validation_indices=np.arange(50))
    warm.decision_function(toy[:8])
    warm.explain(toy[:2], reference=toy[0])
    del warm, toy
    gc.collect()
    model = AdaptiveTableBoost(random_state=SEED)
    pre = large.peak_mib()
    before, cost = profile(model, x, y, val)
    fit_peak = large.peak_mib()
    stats, peak = race.score(model, x, test, yt, paired=True)
    curves = model.validation_curves_
    details = influence(model, x, test, yt, before, stats)
    final = large.peak_mib()
    if large.identity(x, y, test, yt, tr, val) != meta:
        raise ValueError("Changed input matrices")
    return dict(task=task, seed=SEED, model="adaptive", protocol=stamp, workers=workers, **meta,
                pre_peak_mib=pre, fit_peak_mib=fit_peak, peak_mib=peak, final_peak_mib=final,
                rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                evaluated=list(map(len, curves)), curves_hash=digest(*curves),
                conditional_hash=digest(*model.conditional_), unchanged=digest(*(curves[i] for i in KEEP)),
                **stats, **cost, **details)


def validate(row, meta, stamp, old, spec):
    n = meta["n_train"]-meta["n_inner"]
    lengths, evaluated, w = (row[k] for k in ("rounds", "evaluated", "weights"))
    peaks = [row[k] for k in race.MEMORY]
    cost = storage(evaluated, n, spec["pairs"], spec["n_estimators"])
    if (row["seed"] != SEED or row["model"] != "adaptive" or row["protocol"] != stamp
            or any(row[k] != v for k, v in (meta | cost).items())
            or row["unchanged"] != old["unchanged"] or not race.valid_score(row)
            or not all(race.bench.previous._hash_ok(row[k]) for k in
                       ("curves_hash", "conditional_hash", "third_hash"))
            or not 1 <= row["workers"] <= 3 or not 0 < peaks[0] <= peaks[1] <= peaks[2] <= peaks[3] < np.inf
            or not all(0 < row[k] < np.inf for k in ("cpu", "seconds"))
            or not 0 <= row["third_loss"] < np.inf or not 0 <= row["select_cpu"] <= row["cpu"]
            or any(len(row[k]) != 6 or not all(0 <= t <= row["cpu"] for t in row[k])
                   for k in ("curve_cpu", "refit_cpu"))
            or not race.bench._probabilities(w, 6) or len(lengths) != 6 or len(evaluated) != 6
            or any(type(a) is not int or type(b) is not int or not 1 <= a <= b <= spec["n_estimators"]
                   for a, b in zip(lengths, evaluated))
            or not 0 <= row["multi"] <= row["levels"] <= lengths[2]*spec["depth"]
            or not 0 <= row["paired"] <= lengths[2]):
        raise ValueError(f"Invalid record or changed common paths for {row['task']}")
    c = row["contrast"]
    if (c is None) != (sum(w[i] for i in KEEP) == 0):
        raise ValueError("Missing or undefined path contrast")
    if c is not None and (not all(race.bench.previous._hash_ok(c[k]) for k in ("direct_hash", "five_hash"))
                          or not all(0 <= v < np.inf for k, v in c.items() if not k.endswith("hash"))
                          or (not w[2] and (c["direct_max"] or c["direct_loss"] != row["logloss"]))):
        raise ValueError("Invalid path contrast")


def isolated(task, stamp, workers):
    p = subprocess.run([sys.executable, "-m", "research.scale135.run", "--single", task, stamp,
                        "--workers", str(workers)], capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{task} failed: {p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def execute(settings, stamp, workers):
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(isolated, t, stamp, workers): t for t in settings["order"]}
        for job in as_completed(jobs):
            row = job.result()
            if row["task"] != jobs[job] or row["workers"] != workers:
                raise ValueError("Unexpected worker output")
            print(row["task"], round(row["cpu"], 2), "CPU s", flush=True)
    return [f.result() for f in jobs]


def replay(rows, saved):
    def comparable(row):
        return encode({k: v for k, v in row.items() if k not in PERFORMANCE})

    for a, b in zip(rows, saved, strict=True):
        if comparable(a) != comparable(b):
            raise ValueError(f"Replay mismatch for {a['task']}")


def tables(rows, settings, stamp, controls):
    if [r["task"] for r in rows] != settings["order"] or len({r["workers"] for r in rows}) != 1:
        raise ValueError("Wrong order or missing tasks")
    scores, effects, paths, memory = [], [], [], []
    for r in rows:
        t = r["task"]
        validate(r, settings["data"][t], stamp, controls[t, "paired"], settings["model"])
        for name in ("adaptive", "paired", "racing", *LIBS):
            record = r if name == "adaptive" else controls[t, name]
            source = 135 if name == "adaptive" else 102 if name in LIBS else 121
            scores.append(dict(task=t, model=name, source=source, n_train=r["n_train"], n_test=r["n_test"],
                               delta=r["logloss"]-record["logloss"],
                               **{k: record[k] for k in (*race.METRICS, *large.TIMING)}))
        for i in range(6):
            paths.append(dict(task=t, path=i+1, weight=r["weights"][i], rounds=r["rounds"][i],
                              evaluated=r["evaluated"][i], curve_cpu=r["curve_cpu"][i],
                              refit_cpu=r["refit_cpu"][i]))
        memory.append(dict(task=t, n_valid=r["n_train"]-r["n_inner"], prefixes=sum(r["evaluated"]),
                           **{k: r[k] for k in (*race.MEMORY, "cpu", "select_cpu", "predict_cpu")},
                           **{k[:-6]+"_mib": v/MIB for k, v in r.items() if k.endswith("_bytes")}))
        info = dict(task=t, weight=r["weights"][2], zero=r["weights"][2] == 0.,
                    cpu3=r["curve_cpu"][2]+r["refit_cpu"][2], rounds=r["rounds"][2],
                    **{k: r[k] for k in ("logloss", "levels", "multi", "paired", "third_loss")})
        c = r["contrast"]
        if c is not None:
            info.update({k: v for k, v in c.items() if not k.endswith("hash")})
            info.update(negligible=c["direct_max"] <= 1e-12,
                        direct=r["logloss"]-c["direct_loss"], smoothing=c["direct_loss"]-c["five_loss"],
                        total=r["logloss"]-c["five_loss"])
        effects.append(info)
    tasks = pd.DataFrame(scores)
    means = []
    for name, g in tasks.groupby("model"):
        d = g.delta
        means.append(dict(model=name, source=g.source.iloc[0], tasks=len(g),
                          **g[[*race.METRICS, "delta"]].mean().to_dict(),
                          **g[["cpu", "seconds", "predict"]].sum().to_dict(),
                          max_peak_mib=g.peak_mib.max(), wins=int((d < -1e-12).sum()),
                          losses=int((d > 1e-12).sum()), ties=int((abs(d) <= 1e-12).sum())))
    return dict(tasks=tasks, means=pd.DataFrame(means), third=pd.DataFrame(effects),
                paths=pd.DataFrame(paths), memory=pd.DataFrame(memory))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    mode.add_argument("--single", nargs=2)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    settings, stamp = locked(bool(args.build or args.replay or args.single))
    if args.single:
        task, token = args.single
        if token != stamp or task not in settings["data"]:
            raise ValueError("Unknown job")
        row = measure(task, settings["data"][task], stamp, args.workers)
        print(encode(row).decode().strip(), flush=True)
        return
    archive = ROOT / "runs.jsonl"
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists() or archive.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        rows = execute(settings, stamp, args.workers)
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed result hashes")
        rows = race.read(archive)
    controls = history(False)[1]
    result = tables(rows, settings, stamp, controls)
    if args.replay:
        repeated = execute(settings, stamp, args.workers)
        tables(repeated, settings, stamp, controls)
        replay(repeated, rows)
        print(f"Verified {len(rows)} fits and path exclusions.")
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
    print(result["means"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
