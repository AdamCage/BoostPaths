"""122. Retrospective matched replacements of path three on the entire 118 panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout118 import bench
from boostpaths.paired import PairedTableBoost
import numpy as np
import pandas as pd
from scipy.special import expit


ROOT = Path("results/122")
MODES = ("axis", "greedy", "compact")
KEEP = (0, 1, 3, 4, 5)
TABLES = ("fits", "tasks", "means", "effects")
FILES = ("protocol.json", "runs.jsonl", *(name+".csv" for name in TABLES))
encode, digest = bench.encode, bench.digest


def setup(training):
    p, stamp = bench.locked(training)
    manifest = (bench.ROOT / "checksums.json").read_bytes()
    if json.loads(manifest) != bench.checksums() or len(p["tasks"]) != 24:
        raise ValueError("Changed 118 archive or task count")
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, p, stamp)
    first = {(r["task"], r["seed"]): r for r in rows if r["model"] == "joint"}
    defaults = p["defaults"]["joint"]
    models = {m: PairedTableBoost(mode=m).get_params() for m in MODES}
    if (PairedTableBoost().get_params() != defaults or len(first) != 72
            or any(models[m] != dict(defaults, mode=m) for m in MODES)):
        raise ValueError("Different parameters or incomplete reference")
    files = [Path("research/comparison122") / f for f in ("run.py", "plan.md")]
    signature = dict(prior=stamp, checksums118=sha256(manifest).hexdigest(),
                     tasks=p["tasks"], seeds=list(bench.SEEDS), models=models, keep=list(KEEP),
                     hashes={f.as_posix(): bench.previous._source_hash(f) for f in files})
    return signature, p, first


def observed_fit(model, x, y, val):
    """Observe validation outputs of this instance only, leaving all training calls intact."""
    original = model._path
    traces = {}

    def observe(i, length, n_inner, data, target, valid=None):
        path = original(i, length, n_inner, data, target, valid)
        if valid is not None:
            if i in traces or n_inner != len(y)-len(val):
                raise ValueError("Unexpected validation call")
            traces[i] = np.asarray(path, dtype=float).copy()
        return path

    model._path = observe
    try:
        model.fit(x, y, validation_indices=val)
    finally:
        del model._path
    if set(traces) != set(range(6)):
        raise ValueError("Incomplete validation traces")
    curves = [traces[i] for i in range(6)]
    if (any(c.ndim != 1 or not np.isfinite(c).all() for c in curves)
            or digest(*curves) != digest(*model.validation_curves_)):
        raise ValueError("Changed validation curves")
    return dict(curves_hash=digest(*curves), unchanged=digest(*(curves[i] for i in KEEP)),
                third_hash=digest(curves[2]), evaluated=list(map(len, curves)),
                weights=model.weights_.tolist(), rounds=model.rounds_.tolist())


def measure(meta, stamp):
    task, seed = meta["task"], meta["seed"]
    observed, inputs, _ = bench.prepare(task, seed, bool(meta["categorical"]))
    if observed != meta:
        raise ValueError(f"{task} does not match 118")
    x, y, test, yt, tr, val, groups, _ = inputs
    records = []
    for mode in MODES:
        model = PairedTableBoost(mode=mode, random_state=seed)
        start = time.process_time()
        details = observed_fit(model, x, y, val)
        cpu = time.process_time()-start
        start = time.perf_counter()
        raw = np.asarray(model.decision_function(test), dtype=float)
        duration = time.perf_counter()-start
        if raw.shape != yt.shape or not np.isfinite(raw).all():
            raise ValueError("Invalid prediction")
        np.testing.assert_allclose(model.predict_proba(test), np.column_stack((expit(-raw), expit(raw))),
                                   rtol=0., atol=1e-12)
        if (digest(x, y, test, yt) != meta["data_hash"] or digest(tr, val) != meta["split_hash"]
                or digest(groups) != meta["groups_hash"]):
            raise ValueError("Changed inputs")
        records.append(dict(**meta, protocol=stamp, model=mode, **details,
                            cpu=cpu, predict=duration, raw_hash=digest(raw),
                            **bench.previous.metrics(raw, yt)))
        del model
    return records


def audit(rows, p, stamp, first):
    designs = {(t, s) for t in p["tasks"] for s in bench.SEEDS}
    if set(first) != designs:
        raise ValueError("Missing joint reference")
    expected = {(t, s, m) for t, s in designs for m in MODES}
    seen = {}
    for r in rows:
        t, s, m = key = r["task"], r["seed"], r["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate fit")
        expected.remove(key)
        row = dict(r, model="joint")
        for field in ("unchanged", "third_hash"):
            if not bench.previous._hash_ok(row.pop(field)):
                raise ValueError("Invalid trace hash")
        bench.check_row(row, (t, s, "joint"), p, stamp)
        if seen.setdefault((t, s), r["unchanged"]) != r["unchanged"]:
            raise ValueError("Five validation curves differ between new fits")
        if any(r[k][i] != first[t, s][k][i] for k in ("rounds", "evaluated") for i in KEEP):
            raise ValueError("Common path lengths differ from 118")
    if expected:
        raise ValueError("Incomplete panel")


def execute(p, stamp, workers):
    # One job per split. No trained objects are shared across fits.
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(measure, meta, stamp) for meta in bench.designs(p)]
        for i, done in enumerate(as_completed(jobs), 1):
            rows.extend(done.result())
            if i % 6 == 0 or i == len(jobs):
                print(i, "/", len(jobs), "splits", flush=True)
    return sorted(rows, key=lambda r: (r["task"], r["seed"], r["model"]))


def sign(delta):
    return int(delta < -1e-12)-int(delta > 1e-12)


def tables(rows, p, stamp, first):
    audit(rows, p, stamp, first)
    fits = []
    for row in rows:
        task, seed = row["task"], row["seed"]
        ref = first[task, seed]
        d = dict(task=task, seed=seed, model=row["model"],
                 changed=int(row["raw_hash"] != ref["raw_hash"]),
                 changed_proba=int(row["pred_hash"] != ref["pred_hash"]),
                 delta=ref["logloss"]-row["logloss"], delta_weight3=ref["weights"][2]-row["weights"][2])
        for prefix, value in (("joint_", ref), ("", row)):
            d.update({prefix+k: value[k] for k in bench.METRICS})
            d.update({f"{prefix}weight{i+1}": w for i, w in enumerate(value["weights"])})
            d[prefix+"rounds3"] = value["rounds"][2]
            d[prefix+"evaluated3"] = value["evaluated"][2]
        fits.append(d)
    fits = pd.DataFrame(fits).sort_values(["task", "model", "seed"])
    tasks = fits.drop(columns="seed").groupby(["task", "model"], as_index=False).mean()
    tasks["delta"] = tasks.joint_logloss-tasks.logloss
    tasks["win"] = tasks.delta.map(sign)
    fits["win"] = fits.delta.map(sign)
    means = tasks.drop(columns=["task", "win"]).groupby("model", as_index=False).mean()
    effects = []
    for name in MODES:
        part = tasks[tasks.model == name].set_index("task")
        stats = bench.previous.paired(part.joint_logloss, part.logloss, 1-.05/len(MODES))
        effects.append(dict(model="joint", reference=name, tasks=len(part), **stats,
                            sign_p_adjusted=min(1., len(MODES)*stats["sign_p"]),
                            signed_wins=int(part.win.sum()), upper_negative=stats["high"] < 0,
                            loo_negative=stats["loo_high"] < 0,
                            changed_fits=int(fits[fits.model == name].changed.sum()),
                            changed_tasks=int((part.changed > 0).sum())))
    return dict(fits=fits, tasks=tasks, means=means, effects=pd.DataFrame(effects))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 62))
    args = parser.parse_args()
    signature, p, first = setup(args.freeze or args.build or args.replay)
    protocol = ROOT / "protocol.json"
    archive = ROOT / "runs.jsonl"
    manifest = ROOT / "checksums.json"
    if args.freeze:
        if any((ROOT / f).exists() for f in (*FILES, "checksums.json")):
            raise FileExistsError("Keep the existing protocol")
        ROOT.mkdir(exist_ok=True, parents=True)
        with protocol.open("xb") as file:
            file.write(encode(signature))
        print(f"Registered {len(first)*len(MODES)} new fits.")
        return
    if protocol.read_bytes() != encode(signature):
        raise ValueError("Changed sources")
    stamp = sha256(encode(signature)).hexdigest()
    if args.build:
        if archive.exists() or manifest.exists():
            raise FileExistsError("Use --replay for a complete archive")
        rows = execute(p, stamp, args.workers)
    else:
        if checksums() != json.loads(manifest.read_bytes()):
            raise ValueError("Changed archive")
        rows = list(map(json.loads, archive.read_bytes().splitlines()))
    result = tables(rows, p, stamp, first)
    if args.replay:
        actual = execute(p, stamp, args.workers)
        audit(actual, p, stamp, first)
        for new, old in zip(actual, rows, strict=True):
            bench.matched.verify_replay(new, old)
        print(f"Reproduced {len(rows)} fits and prediction digests.")
    if (args.build or args.replay) and (setup(True)[0] != signature or protocol.read_bytes() != encode(signature)):
        raise ValueError("Sources changed during the experiment")
    for name, frame in result.items():
        path = ROOT / (name+".csv")
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Changed table {name}")
    if args.build:
        archive.write_bytes(b"".join(map(encode, rows)))
        manifest.write_bytes(encode(checksums()))
    for name in ("means", "effects"):
        print(result[name].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
