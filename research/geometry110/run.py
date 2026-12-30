"""110. Factorial controls for sparse multivariate splits on known response laws."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench
from boostpaths.geometry import GeometryBoost, FAMILIES
from boostpaths.compact_six import CompactBoostSix
from . import panel
import numpy as np
import pandas as pd

OUT = Path("results/110")
PROTOCOL, ARCHIVE = OUT/"protocol.json", OUT/"runs.jsonl"
CACHE = Path("outputs/geometry110")
ARMS = {
    "all": {}, "axis": dict(families="axis"), "axis4": dict(families="axis",depth=4),
    **{f:dict(families=f) for f in (*FAMILIES[2:], *("no_"+k for k in FAMILIES[2:]))},
    "terminal": dict(terminal=True), "root": dict(root_only=True), "fixed": dict(families="fixed"),
    "unpenalized": dict(penalty=0.), "unguarded": dict(guard=False), "compact_six": {},
}
METRICS = ("expected","excess","logloss","brier","auc","cpu","steps","error")
encode = bench.previous._json
digest = bench.run.digest


def estimator(arm, seed):
    cls = CompactBoostSix if arm == "compact_six" else GeometryBoost
    return cls(random_state=seed, n_estimators=64, patience=12, **ARMS[arm])


def setup(training):
    local = [Path("research/geometry110")/n for n in ("panel.py","run.py","plan.md","laws.md")]
    local.extend(Path("src/boostpaths")/f for f in ("geometry.py","geometry_kernel.py"))
    return dict(tasks=panel.tasks(), seeds=list(panel.SEEDS), prior=bench.locked(training)[1],
                models={k:estimator(k, 0).get_params() for k in ARMS},
                files={f.as_posix():bench.previous._source_hash(f) for f in local})


def structure(model, task, seed):
    counts = np.zeros(6, dtype=int)
    subsequent = inner = 0
    for tree in model.estimators_:
        counts += np.bincount(tree.kind, minlength=6)
        inner += int(np.sum(tree.kind[1:]>1))
        for i in np.flatnonzero(tree.kind>1):
            subsequent += int(tree.kind[2*i+1] != 0 or tree.kind[2*i+2] != 0)
    first = model.estimators_[0]
    active = panel.active_columns(task,seed)
    cols = [list(map(int,first.columns[i,:first.arity[i]])) for i in range(3)]
    gate = branch = None
    if task == "nested_xor":
        gate = set(cols[0]) == set(active[:2]) and int(first.kind[0]) in (4,5)
        branch = gate and list(first.kind[1:3]) == [1,1] and set(cols[1]+cols[2]) == set(active[2:])
    if task == "branches":
        gate = cols[0] == [active[0]]
        branch = (gate and list(first.kind[1:3]) == [2,3]
                  and set(cols[2]) == set(active[1:3]) and set(cols[1]) == set(active[3:]))
    return dict(**{k:int(counts[i]) for i,k in enumerate(FAMILIES) if i},
                nonlinear=int(counts[2:].sum()), continued=subsequent, inside=inner,
                gate=gate, branch=branch, first=FAMILIES[first.kind[0]], first_columns=cols,
                child_types=[FAMILIES[k] for k in first.kind[1:3]])


def fit(job):
    task, seed, name = job
    x,y,test,yt,truth = panel.load_split(task,seed)
    tr,val = bench.previous.split(x,y,seed)
    start = time.process_time()
    model = estimator(name,seed).fit(x,y,validation_indices=val)
    cpu = time.process_time()-start
    raw = model.decision_function(test)
    a, phi = model.explain(test[:16],reference=x[0],groups=np.arange(x.shape[1])%4)
    error = float(np.max(np.abs(a+phi.sum(axis=1)-raw[:16])))
    expected = float(np.mean(np.logaddexp(0.,raw)-truth*raw))
    entropy = float(np.mean(-truth*np.log(truth)-(1-truth)*np.log1p(-truth)))
    if name == "compact_six":
        info = dict(steps=int(sum(model.rounds_)), curve_hash=digest(*model.validation_curves_))
    else:
        info = dict(steps=model.rounds_, curve_hash=digest(model.validation_loss_),
                    **structure(model,task,seed))
    return dict(task=task, seed=seed, model=name, cpu=cpu, error=error,
                data_hash=digest(x,y,test,yt,truth,tr,val), raw_hash=digest(raw),
                expected=expected, excess=expected-entropy, **info, **bench.previous.metrics(raw,yt))


def jobs():
    return [(task,s,k) for task in reversed(panel.tasks()) for s in panel.SEEDS for k in ARMS]


def audit(rows):
    if [(r["task"],r["seed"],r["model"]) for r in rows] != jobs():
        raise ValueError("Incomplete fits")
    data = {}
    for r in rows:
        key = r["task"],r["seed"]
        if data.setdefault(key,r["data_hash"]) != r["data_hash"]:
            raise ValueError("Data mismatch")
        if (not 0 <= r["error"] <= 1e-9 or not -1e-12 <= r["excess"] < np.inf
                or not all(np.isfinite(r[k]) for k in METRICS)):
            raise ValueError("Invalid prediction")
        name = r["model"]
        if name != "compact_six":
            if (r["continued"] > r["nonlinear"] or r["inside"] > r["nonlinear"]
                    or (name.startswith("axis") and r["nonlinear"])
                    or (name=="root" and r["inside"]) or (name=="terminal" and r["continued"])
                    or (name.startswith("no_") and r[name[3:]])):
                raise ValueError("Disallowed geometry")


def tables(rows):
    audit(rows)
    df = pd.DataFrame(rows)
    groups = df.groupby(["task","model"])
    tasks = groups[list(METRICS)].mean().reset_index()
    tasks["error"] = groups.error.max().values
    tasks["rank"] = tasks.groupby("task").expected.rank()
    means = tasks.groupby("model",as_index=False)[[*METRICS,"rank"]].mean().sort_values("expected")
    means["error"] = means.model.map(tasks.groupby("model").error.max())
    geo = df[df.model!="compact_six"]
    counts = [*FAMILIES[1:],"nonlinear","continued","inside"]
    types = geo.groupby(["task","model"])[counts].sum()
    types["splits"] = types.nonlinear+types.axis
    types["fraction"] = types.nonlinear/types.splits.clip(lower=1)
    first = geo[geo.task.isin(["nested_xor","branches"])].groupby(["task","model"])
    gate = first[["gate","branch"]].sum().reset_index()
    wide = tasks.pivot(index="task",columns="model",values="expected")
    effects = wide.subtract(wide["all"], axis=0).drop(columns="all")
    return dict(means=means,tasks=tasks,nodes=types.reset_index(),gates=gate,
                effects=effects.reset_index())


def compute(workers, stamp, replay):
    CACHE.mkdir(exist_ok=True,parents=True)
    records, pending = {}, {}
    def part(job):
        return CACHE/(sha256(encode([stamp,*job])).hexdigest()+".part")
    with ProcessPoolExecutor(workers) as pool:
        for j in jobs():
            if not replay and part(j).exists():
                records[j] = json.loads(part(j).read_bytes())
            else:
                pending[pool.submit(fit,j)] = j
        for done in as_completed(pending):
            j = pending[done]
            r = done.result()
            records[j] = r
            if not replay:
                tmp = part(j).with_suffix(".tmp")
                tmp.write_bytes(encode(r))
                tmp.replace(part(j))
            if len(records)%20 == 0:
                print(len(records),len(jobs()), flush=True)
    return [records[j] for j in jobs()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze","build","replay"):
        mode.add_argument("--"+arg,action="store_true")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    signature = setup(args.freeze or args.build or args.replay)
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(signature))
        return
    if json.loads(PROTOCOL.read_bytes()) != signature:
        raise ValueError("Protocol changed")
    if args.build and ARCHIVE.exists():
        raise FileExistsError("Use --replay to verify a completed run")
    if args.build or args.replay:
        actual = compute(args.workers,sha256(PROTOCOL.read_bytes()).hexdigest(), args.replay)
        if setup(True) != signature:
            raise ValueError("Source changed during training")
        if args.build:
            tables(actual)
            ARCHIVE.write_bytes(b"".join(map(encode,actual)))
    rows = list(map(json.loads,ARCHIVE.read_bytes().splitlines()))
    if args.replay and [dict(r,cpu=None) for r in rows] != [dict(r,cpu=None) for r in actual]:
        raise ValueError("Replay mismatch")
    result = tables(rows)
    for name,table in result.items():
        path = OUT/(name+".csv")
        blob = table.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
