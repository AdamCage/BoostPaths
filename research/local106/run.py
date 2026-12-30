"""106. Validation-selected local pair correction on the fixed 100 and 102 panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench, panel
from research.large102 import run as large
from boostpaths.local_pair import LocalPairBoost, pairs
import numpy as np
import pandas as pd

OUT = Path("results/106")
PROTOCOL = OUT/"protocol.json"
ARCHIVE = OUT/"runs.jsonl"
LIBS = bench.run.BASELINES
METRICS = ("logloss", "brier", "auc")
encode = bench.previous._json
digest = bench.run.digest


def setup(training):
    local = [Path("research/local106")/n for n in ("run.py", "plan.md")]
    local.append(Path("src/boostpaths/local_pair.py"))
    for source in (bench, large):
        if source.checksums() != json.loads((source.ROOT if source == bench else source.OUT)
                                             .joinpath("checksums.json").read_bytes()):
            raise ValueError("Changed source archive")
    if json.loads(large.PROTOCOL.read_bytes())["setup"] != large.setup(training):
        raise ValueError("Unregistered large inputs")
    return dict(models=["local", "base", *LIBS],
                parents={str(n): sha256((Path(f"results/{n}/checksums.json")).read_bytes()).hexdigest()
                         for n in (100, 102)}, files={f.as_posix(): bench.previous._source_hash(f) for f in local})


def reference():
    with gzip.open(bench.ROOT/"runs.jsonl.gz", "rt", encoding="utf-8") as file:
        small = list(map(json.loads, file))
    big = list(map(json.loads, large.ARCHIVE.read_bytes().splitlines()))
    return {(r["task"], r["seed"] if "seed" in r else large.SEED, r["model"]): r
            for r in small+big}


def jobs():
    return ([(t, large.SEED) for t in large.panel.tasks()]
            + [(t, s) for t in panel.tasks() for s in bench.SEEDS])


def fit(job):
    task, seed = job
    source = large.panel if seed == large.SEED else panel
    x, y, test, yt = source.load_split(task, seed)
    train, val = bench.previous.split(x, y, seed)
    base = "tail" if len(train) > 16384 else "compact_six"
    ref = reference()[task, seed, base]
    if ref["data_hash"] != digest(x, y, test, yt) or ref["split_hash"] != digest(train, val):
        raise ValueError("Changed data")
    eligible = pairs(x[train])
    record = dict(task=task, seed=seed, base=base, series=102 if seed == large.SEED else 100,
                  pairs=len(eligible), n_inner=len(train), base_hash=ref["raw_hash"])
    if not eligible:
        return dict(**record, cpu=None, active=False, selected=None, raw_hash=ref["raw_hash"],
                    error=None, **{k:ref[k] for k in (*METRICS, "pred_hash")})
    start = time.process_time()
    model = LocalPairBoost(random_state=seed).fit(x, y, validation_indices=val)
    cpu = time.process_time()-start
    if digest(model.base_.decision_function(test)) != ref["raw_hash"]:
        raise ValueError(f"{task} baseline mismatch")
    raw = model.decision_function(test)
    group = np.arange(x.shape[1]) % 4
    a, phi = model.explain(test[:16], reference=x[0], groups=group)
    error = float(np.max(np.abs(raw[:16]-a-phi.sum(axis=1))))
    if error > 1e-9:
        raise ValueError("Grouped decomposition failed")
    return dict(**record, cpu=cpu, raw_hash=digest(raw), active=model.index_ is not None, error=error,
                selected=model.choice_, **bench.previous.metrics(raw, yt))


def tables(rows):
    if [(r["task"], r["seed"]) for r in rows] != jobs():
        raise ValueError("Incomplete fits")
    ref = reference()
    data = []
    for r in rows:
        t, s = r["task"], r["seed"]
        base = ref[t, s, r["base"]]
        if (base["raw_hash"] != r["base_hash"] or (not r["active"] and r["raw_hash"] != r["base_hash"])
                or (r["error"] is not None and not 0 <= r["error"] <= 1e-9)):
            raise ValueError("Invalid prediction")
        rule = r["selected"]
        if rule is not None and (rule["before"]-rule["after"] < rule["bound"]-1e-7
                                 or (rule["bound"] > rule["threshold"]) != r["active"]):
            raise ValueError("Invalid gain")
        d = {k:r[k] for k in ("series","task","seed","n_inner","pairs","active","cpu","error")}
        if rule:
            d.update(rule)
        for name in ("local","base",*LIBS):
            m = r if name == "local" else base if name == "base" else ref[t,s,name]
            d.update({name+"_"+metric:m[metric] for metric in METRICS})
        d["delta"] = r["logloss"]-base["logloss"]
        data.append(d)
    fits = pd.DataFrame(data)
    scores = [name+"_"+metric for name in ("local","base",*LIBS) for metric in METRICS]
    group = fits.groupby(["series", "task"])
    tasks = group[[*scores, "delta"]].mean().assign(splits=group.size(), eligible=group.pairs.max()>0,
                                                   active=group.active.sum()).reset_index()
    means = []
    for series, frame in tasks.groupby("series"):
        for name in ("local","base",*LIBS):
            diff = frame.local_logloss-frame[name+"_logloss"]
            means.append(dict(series=series, model=name, tasks=len(frame), wins=int((diff < -1e-12).sum()),
                              losses=int((diff > 1e-12).sum()), delta=diff.mean(),
                              **{m:frame[name+"_"+m].mean() for m in METRICS}))
    return dict(fits=fits, tasks=tasks, means=pd.DataFrame(means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    signature = setup(args.build or args.replay or args.freeze)
    if args.freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(signature))
        return
    if json.loads(PROTOCOL.read_bytes()) != signature:
        raise ValueError("Protocol changed")
    if args.build and ARCHIVE.exists():
        raise FileExistsError("Use --replay to verify a completed run")
    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers, initializer=bench.warm) as pool:
            futures = [pool.submit(fit, j) for j in jobs()]
            for i, done in enumerate(as_completed(futures)):
                row = done.result()
                if row["pairs"] or (i+1)%10 == 0:
                    print(i+1, len(futures), row["task"], row["seed"], flush=True)
            actual = [json.loads(encode(f.result())) for f in futures]
        if setup(True) != signature:
            raise ValueError("Source changed during training")
        if args.build:
            tables(actual)
            ARCHIVE.write_bytes(b"".join(map(encode, actual)))
    rows = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    if args.replay and [dict(r, cpu=None) for r in rows] != [dict(r, cpu=None) for r in actual]:
        raise ValueError("Replay mismatch")
    result = tables(rows)
    for name, table in result.items():
        path = OUT/(name+".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
