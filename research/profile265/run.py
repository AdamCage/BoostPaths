"""Train three tree variants with paired table controls, lock decisions, audit test games and reproduce from scratch."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from time import process_time_ns

import numpy as np

from boostpaths.profile_paths import ProfileBoost
from boostpaths.crest_paths.model import clusters
from research.capped246.data import digest
from research.crest260 import native
from research.guarded247.audit import score
from research.relay259 import games, data, libraries as lib
from research.profile265 import ledger as l
from research.profile265.ledger import require, save, encode
from research.strand261.run import table_hash


def trace(path):
    levels = path.levels_
    used = levels[..., 0] > 0
    x = levels[used]
    return dict(trees=path.n_estimators_, hash=digest(path.rules_, path.parents_, path.encoder_.fold_,
                *path.thresholds_), levels=digest(levels), updates=digest(path.steps_),
                slope=path.slope_, variation=float(np.abs(path.steps_).sum()),
                nodes=int(x[:, 0].sum()), selected=len(x), multiple=int((x[:, 0] > 1).sum()),
                gain=float(x[:, 3].sum()), coupling=float(x[:, 8].sum()),
                maximum=float(x[:, 8].max(initial=0.)), extra=float(x[:, 9].sum()),
                resumed=int(x[:, 11].sum()), cut_after=int(x[:, 12].sum()),
                cut_residual=int(x[:, 13].sum()), field_after=int(x[:, 14].sum()),
                field_residual=int(x[:, 15].sum()))


def job(key, info, grid, expected):
    task, j, arm = key
    x, y, entities = data.part(task, j, 0, info)
    v, z, group = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    training = clusters(x, entities)
    policies = ("bundle", "late", "tree") if arm == "profile" else ("bundle",)
    start = process_time_ns()
    family = ProfileBoost(strategy=arm).fit_family(
        x, y, cats=info["cats"], eval_set=(v, z), entities=entities,
        validation_entities=group, policies=policies)
    cpu = process_time_ns()-start
    main = family["bundle"]
    require(tuple(family) == policies and np.array_equal(main.validation_fold_, assign), "Shared roles")
    require([m.get_params() for m in main.estimators_] == grid[arm], "Path settings")
    fit = dict(fold=digest(g, assign), training=digest(training),
        dictionary=main.dictionary_, halves=main.calibration_, deployed=main.n_estimators_,
        structure=[trace(m) for m in main.estimators_], crossfit=main.crossfit_,
        outputs={k: dict(merge=m.merge_error_, tables=table_hash(m), validation=digest(m.decision_function(v)),
                    trees=[digest(a.values_, np.array([a.intercept_])) for a in m.estimators_])
                 for k, m in family.items()})
    if expected is None:
        return dict(key=list(key), fit=fit, cpu=cpu)
    require(encode(fit) == encode(expected), "Validation replay changed")
    u, r, _ = data.part(task, j, 2, info)
    results = {}
    for k, model in family.items():
        def exact(a, ref):
            return model.explain(a, reference=ref)
        name = {"bundle": arm, "late": "late", "tree": "bare"}[k]
        results[name] = dict(score=score(r, model.decision_function(u)),
                             game=games.audit(task, x, u, model.decision_function, exact))
    return dict(key=list(key), results=results)


def run(stage, workers):
    if stage == "select":
        l.OUT.mkdir(parents=True, exist_ok=True)
        save(l.PLAN, encode(l.design()))
    meta = l.plan() if stage == "select" else l.locked()
    plan_hash = l.hash_file(l.PLAN)
    grid = json.loads(l.PLAN.read_bytes())["grid"]
    work = l.CACHE/plan_hash/stage
    prior = {}
    if stage != "select":
        prior = l.read(l.FIT)
        require(list(prior) == l.keys(meta), "Incomplete validation")
        work = work/l.hash_file(l.LOCK)
    work.mkdir(parents=True, exist_ok=True)
    order = l.keys(meta)
    print("Frozen", plan_hash, flush=True)
    history = l.read(l.PARENT/"validation.jsonl")

    def priority(key):
        t, j, arm = key
        p = meta[t][j]["width"]
        return ((prior[key]["cpu"]+(2**p if p <= 10 else 8*p)*1.e7*(3 if arm=="profile" else 1))
                if prior else history[t, j]["cpu"]["weave"]*(1.2 if arm=="profile" else 1.))

    records = {}
    with ProcessPoolExecutor(workers, initializer=lib.warm) as pool:
        futures = {}
        for key in sorted(order, key=priority, reverse=True):
            task, j, arm = key
            dest = work/f"{task}-{j}-{arm}.json"
            if dest.exists():
                records[key] = json.loads(dest.read_bytes())
                require(records[key]["key"] == list(key), "Wrong key")
                continue
            f = pool.submit(job, key, meta[task][j], grid, prior[key]["fit"] if prior else None)
            futures[f] = key, dest
        for f in as_completed(futures):
            key, dest = futures[f]
            try:
                row = f.result()
            except Exception as exc:
                raise RuntimeError(f"Failed {key}") from exc
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(encode(row))
            tmp.replace(dest)
            records[key] = row
            print(stage, len(records), *key, flush=True)
    require(meta == l.plan() and plan_hash == l.hash_file(l.PLAN), "Study changed")
    payload = b"".join(encode(records[k]) for k in order)
    if stage == "select":
        save(l.FIT, payload)
        save(l.LOCK, encode(l.receipt()))
    elif stage == "score":
        save(l.EVAL, payload)
    else:
        require(payload == l.EVAL.read_bytes().replace(b"\r\n", b"\n"), "Unstable evaluations")
        save(l.REPLAY, encode(dict(evaluations=sha256(payload).hexdigest(),
                                   jobs=len(records), lock=l.hash_file(l.LOCK))))
    print("Verified", stage, len(records), sha256(payload).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "score", "replay"))
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    run(args.stage, args.workers)
