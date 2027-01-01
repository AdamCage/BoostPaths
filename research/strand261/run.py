"""Train the four variants, lock decisions, audit test games and reproduce from scratch."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from time import process_time_ns

import numpy as np

from boostpaths.strand_paths import StrandBoost
from boostpaths.crest_paths.model import clusters
from research.capped246.data import digest
from research.crest260 import native
from research.guarded247.audit import score
from research.relay259 import games, data, libraries as lib
from research.strand261 import ledger as l
from research.strand261.ledger import require, save, encode


def table_hash(model):
    h = sha256()
    for key, value in model.tables_.terms:
        h.update(encode([list(map(int, key.fields)), key.block, list(map(int, key.sizes))]))
        h.update(digest(key.seen, key.support, value).encode())
        for category, cuts in key.specs:
            h.update(digest(np.array([category]), cuts).encode())
    return h.hexdigest()


def job(key, info, grid, expected):
    task, j = key
    x, y, entities = data.part(task, j, 0, info)
    v, z, group = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    start = process_time_ns()
    models = StrandBoost().fit_family(x, y, cats=info["cats"], eval_set=(v, z),
                                      entities=entities, validation_entities=group)
    elapsed = process_time_ns()-start
    main = models["strand"]
    require(tuple(models) == l.METHODS and np.array_equal(main.validation_fold_, assign), "Shared roles")
    require([m.get_params() for m in main.estimators_] == grid, "Path settings")
    training = clusters(x, entities)
    fit = dict(fold=digest(g, assign), training=digest(training),
        dictionary=main.dictionary_, halves=main.calibration_, deployed=main.n_estimators_,
        structure=[dict(trees=m.n_estimators_, hash=digest(m.rules_, m.parents_, m.encoder_.fold_,
                  *m.thresholds_)) for m in main.estimators_],
        outputs={k: dict(merge=m.merge_error_, tables=table_hash(m), validation=digest(m.decision_function(v)),
                    trees=[digest(a.values_, np.array([a.intercept_])) for a in m.estimators_])
                 for k, m in models.items()})
    if expected is None:
        return dict(key=list(key), fit=fit, cpu=elapsed)
    require(encode(fit) == encode(expected), "Validation replay changed")
    u, r, _ = data.part(task, j, 2, info)
    results = {}
    for k, model in models.items():
        def exact(a, ref):
            return model.explain(a, reference=ref)
        results[k] = dict(score=score(r, model.decision_function(u)),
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
    history = l.read(l.OLD/"crest_validation.jsonl")

    def priority(key):
        t, j = key
        p = meta[t][j]["width"]
        return ((prior[key]["cpu"]+(2**p if p <= 10 else 8*p)*1.e7) if prior else
                history[t, j, "crest"]["cpu"]+3.e9*sum(n > 64 for n in meta[t][j]["levels"]))

    records = {}
    with ProcessPoolExecutor(workers, initializer=lib.warm) as pool:
        futures = {}
        for key in sorted(order, key=priority, reverse=True):
            task, j = key
            dest = work/f"{task}-{j}.json"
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
