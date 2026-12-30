"""Spatially blocked stress test of the validation-selected two-field correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench
from research.local106 import run as source
from boostpaths.local_pair import LocalPairBoost
from boostpaths.radius_pair import RadiusPairBoost, attenuate
from . import panel
import numpy as np
import pandas as pd

SEED = 107011
OUT = Path("results/107")
ARCHIVE, PROTOCOL = OUT/"runs.jsonl", OUT/"protocol.json"
LIBS = bench.run.BASELINES
METRICS = ("logloss", "brier", "auc")
encode = bench.previous._json
digest = bench.run.digest


def setup(training):
    local = [Path("research/block107")/n for n in ("panel.py", "run.py", "plan.md")]
    local.append(Path("src/boostpaths/radius_pair.py"))
    if source.setup(training) != json.loads(source.PROTOCOL.read_bytes()):
        raise ValueError("Changed 106")
    return dict(seed=SEED, tasks=list(panel.tasks()), models=["base","local","radius",*LIBS],
                prior=sha256(source.PROTOCOL.read_bytes()).hexdigest(),
                files={f.as_posix():bench.previous._source_hash(f) for f in local})


def prepare(task):
    x, y, test, yt = panel.load_split(task, SEED)
    train, val = bench.previous.split(x, y, SEED)
    if np.isin(bench.run.data._profile_keys(test), bench.run.data._profile_keys(x)).any():
        raise ValueError("Overlapping observations")
    meta = dict(data_hash=digest(x, y, test, yt), split_hash=digest(train, val),
                n_train=len(x), n_test=len(yt), n_inner=len(train), features=x.shape[1])
    return meta, (x, y, test, yt, train, val)


def fit(task, name, data, replay):
    x, y, test, yt, train, val = data
    timing = time.process_time()
    if name in LIBS:
        model, _ = bench.fit(name, x, y, train, val, SEED)
        cpu = time.process_time()-timing
        models = [(name, model)]
        selected = {}
    else:
        model = RadiusPairBoost(random_state=SEED).fit(x, y, validation_indices=val)
        cpu = time.process_time()-timing
        # The local and radius models share every learned quantity except the radius array.
        local = LocalPairBoost(random_state=SEED)
        if replay:
            local.fit(x, y, validation_indices=val)
        else:
            for field in ("index_", "choice_", "base_", "classes_", "n_features_in_", "n_pairs_"):
                setattr(local, field, getattr(model, field))
        active = model.index_ is not None
        keep = None
        if active:
            keep = float(attenuate(model.index_, model.radii_, model.choice_["k"],
                                   test[:, model.choice_["pair"]]).mean())
        models = [("base", model.base_), ("local", local), ("radius", model)]
        selected = dict(active=active, keep=keep, rule=model.choice_)
    results = []
    for arm, estimator in models:
        raw = estimator.decision_function(test)
        if not np.isfinite(raw).all() or raw.shape != yt.shape:
            raise ValueError("Invalid prediction")
        r = dict(task=task, model=arm, cpu=cpu if arm == "radius" or arm in LIBS else None,
                 data_hash=digest(x,y,test,yt), split_hash=digest(train,val),
                 raw_hash=digest(raw), **bench.previous.metrics(raw, yt))
        if arm in ("local","radius"):
            base, phi = estimator.explain(test[:16], reference=x[0], groups=np.arange(x.shape[1])%3)
            error = float(np.max(np.abs(base+phi.sum(1)-raw[:16])))
            if error > 1e-9:
                raise ValueError("Decomposition mismatch")
            r.update(error=error, **selected)
        results.append(r)
    return results


def compute(config, workers, replay):
    bench.warm()
    tasks = sorted(config["setup"]["tasks"], key=lambda t: -config["data"][t]["n_train"])
    futures = []
    with ProcessPoolExecutor(workers, initializer=bench.warm) as pool:
        for task in tasks:
            meta, inputs = prepare(task)
            if config["data"][task] != meta:
                raise ValueError("Changed inputs")
            for name in ("radius", *LIBS):
                futures.append(pool.submit(fit, task, name, inputs, replay))
        for i, done in enumerate(as_completed(futures)):
            r = done.result()[-1]
            print(i+1, len(futures), r["task"], r["model"], flush=True)
        return [json.loads(encode(r)) for f in futures for r in f.result()]


def tables(rows, config):
    refs = config["data"]
    expected = {(t, m) for t in refs for m in config["setup"]["models"]}
    base = {r["task"]:r for r in rows if r["model"] == "base"}
    records = []
    for r in rows:
        t, m = r["task"], r["model"]
        if (t, m) not in expected or any(r[k] != refs[t][k] for k in ("data_hash", "split_hash")):
            raise ValueError("Unexpected fit")
        expected.remove((t,m))
        if m in ("local","radius") and not r["active"] and r["raw_hash"] != base[t]["raw_hash"]:
            raise ValueError("An inactive correction altered the prediction")
        records.append(dict(task=t, model=m, n_train=refs[t]["n_train"], n_test=refs[t]["n_test"],
                            active=r.get("active"), keep=r.get("keep") if m=="radius" else None,
                            error=r.get("error"), k=(r.get("rule") or {}).get("k"),
                            delta=r["logloss"]-base[t]["logloss"], cpu=r["cpu"],
                            **{k:r[k] for k in METRICS}))
    if expected:
        raise ValueError("Missing models")
    tasks = pd.DataFrame(records)
    means = tasks.groupby("model", as_index=False)[[*METRICS,"delta","cpu"]].mean()
    return dict(tasks=tasks, means=means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    signature = setup(args.freeze or args.build or args.replay)
    if args.freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        meta = {t:prepare(t)[0] for t in panel.tasks()}
        with PROTOCOL.open("xb") as file:
            file.write(encode(dict(setup=signature, data=meta)))
        return
    config = json.loads(PROTOCOL.read_bytes())
    if config["setup"] != signature:
        raise ValueError("Protocol changed")
    if args.build and ARCHIVE.exists():
        raise FileExistsError("Use --replay to verify a completed run")
    if args.build or args.replay:
        actual = compute(config, args.workers, args.replay)
        if setup(True) != signature:
            raise ValueError("Source changed during training")
        if args.build:
            tables(actual, config)
            ARCHIVE.write_bytes(b"".join(map(encode, actual)))
    rows = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    if args.replay and [dict(r, cpu=None) for r in rows] != [dict(r, cpu=None) for r in actual]:
        raise ValueError("Replay mismatch")
    result = tables(rows, config)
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
