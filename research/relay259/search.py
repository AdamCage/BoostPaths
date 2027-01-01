"""Frozen SieveBoost, internal ablations and learner 257 on matching inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import process_time_ns

import numpy as np

from boostpaths.loom_paths import LoomBoost
from boostpaths.sieve_paths import SieveBoost
from research.capped246.data import digest
from research.loom257 import run as old
from research.relay259 import common as c, data, libraries
from research.relay259.common import encode, require, save

ARM = "sieve"
PLAN = c.location(ARM, "protocol.json")
TRIALS = c.location(ARM, "validation.jsonl")
LOCK = c.location(ARM, "decisions.json")
FILES = (*c.FILES, "research/relay259/search.py", "research/relay259/libraries.py",
         "research/relay259/plan.md", "research/relay259/games.py",
         *(f"src/boostpaths/sieve_paths/{s}.py" for s in
           ("__init__", "ensemble", "model", "gate", "encoding", "bounds")))


def grid(m, n):
    if m in ("solo", "loom"):
        return old.grid(m, n)
    result = []
    for p in old.grid("loom", n):
        q = {k: v for k, v in p.items() if k not in ("pair_targets", "coupled")}
        result.append(SieveBoost(**q, policy=m).get_params())
    return result


def design():
    meta = json.loads(c.SOURCES.read_bytes())["meta"]
    specs = {t: [{m: grid(m, d["n"][0]) for m in c.CORE} for d in folds] for t, folds in meta.items()}
    return dict(meta=meta, grid=specs, modes=list(c.CORE),
                files={p: c.hash_file(p) for p in FILES})


def fit(m, params, train, valid, g, info):
    start = process_time_ns()
    learner = LoomBoost if m in ("solo", "loom") else SieveBoost
    kwargs = {} if learner == LoomBoost else dict(entities=g)
    model = learner(**params).fit(*train, eval_set=valid, groups=info["groups_x"],
                                  cats=info["cats"], **kwargs)
    raw = model.decision_function(valid[0])
    clock = process_time_ns()-start
    curve = model.validation_curve_.tolist()
    i = int(np.argmin(curve))
    loss = float(np.logaddexp(0., (1.-2.*valid[1])*raw).mean())
    path = dict(params=params, curve=curve, best=curve[i], rounds=i+1, kept=model.n_estimators_,
                hash=c.path_hash(curve), checked=loss, digest=digest(raw))
    return path, clock, model


def job(key, params, info):
    task, j, m = key
    x, y, g = data.part(task, j, 0, info)
    v, z, _ = data.part(task, j, 1, info)
    paths, clocks = [], []
    for p in params:
        path, elapsed, _ = fit(m, p, (x, y), (v, z), g, info)
        paths.append(path)
        clocks.append(elapsed)
    row = dict(key=list(key), paths=paths, clocks=[clocks])
    c.choice(row, params)
    return row


def batch(doc, workers, cache, function, arguments, cost):
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    with ProcessPoolExecutor(workers, initializer=libraries.warm) as pool:
        futures = {}
        for k in sorted(c.keys(doc), key=cost, reverse=True):
            dest = cache/"{}-{}-{}.json".format(*k)
            if dest.exists():
                records[k] = json.loads(dest.read_bytes())
                require(records[k]["key"] == list(k), "Changed key")
                continue
            t, j, m = k
            f = pool.submit(function, k, doc["grid"][t][j][m], doc["meta"][t][j], *arguments(k))
            futures[f] = k, dest
        for future in as_completed(futures):
            k, dest = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                raise RuntimeError(f"Failed {k}") from exc
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(encode(row))
            tmp.replace(dest)
            records[k] = row
            print(cache.name, len(records), *k, flush=True)
    return {k: records[k] for k in c.keys(doc)}


def run(workers):
    doc = design()
    save(PLAN, encode(doc))
    print("Sieve protocol", c.hash_file(PLAN), flush=True)
    cache = c.CACHE / c.hash_file(PLAN) / "select"

    def cost(key):
        t, j, m = key
        d = doc["meta"][t][j]
        pairs = min(18, len(d["cats"])**2) if m in ("sieve", "loose") else 0
        return d["n"][0]*(d["width"]+15+pairs*8)

    rows = batch(doc, workers, cache, job, lambda k: (), cost)
    require(c.plan(ARM) == doc, "Code drift")
    save(TRIALS, b"".join(encode(r) for r in rows.values()))
    save(LOCK, encode(c.decisions(ARM, doc, rows)))
    print("Locked", c.hash_file(LOCK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    run(parser.parse_args().workers)
