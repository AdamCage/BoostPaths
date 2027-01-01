"""Fit and calibrate before test access, then verify every recorded decision on replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from time import process_time_ns

import numpy as np

from boostpaths.cohort_paths import CohortBoost
from boostpaths.cohort_paths.calibration import unit_weights
from boostpaths.crest_paths.model import clusters
from research.capped246.data import digest
from research.cohort264 import ledger as l, native
from research.external263 import data
from research.cohort264.ledger import require, save, encode
from research.external263.units import queries, summarize
from research.relay259 import games, libraries as lib
from research.strand261.run import table_hash
from research.weave262.run import trace


def fit_paths(task, j, m, grid, info, options):
    x, y, entities, ids = data.part(task, j, 0, info)
    v, z, group, units = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    args = dict(units=ids, validation_units=units) if task in l.ACTIVE else {}
    adj, balance = options
    start = process_time_ns()
    estimator = CohortBoost(adjustment=adj, balance=balance)
    family = estimator.fit_family(x, y, cats=info["cats"], eval_set=(v, z), entities=entities,
                                  validation_entities=group, policies=("strand", "tree"), **args)
    cpu = process_time_ns()-start
    main = family["strand"]
    require(np.array_equal(main.validation_fold_, assign), "Shared roles")
    require([a.get_params() for a in main.estimators_] == grid, "Path settings")
    models = {m: main}
    if m == "cohort":
        models["bare"] = family["tree"]

    def describe(a):
        used = a.levels_[..., 0] > 0
        alpha = a.levels_[..., 15][used]
        return dict(trace(a), amount=float(a.levels_[..., 14].sum()),
                    minimum=float(alpha.min()) if alpha.size else 1.,
                    reduced=int(a.levels_[..., 16].sum()), raw=float(a.levels_[..., 17].sum()),
                    adjusted=float(a.levels_[..., 18].sum()), parent_levels=digest(a.levels_[..., :14]))

    def weight(u):
        return digest(unit_weights(u) if args and balance else np.ones(len(u)))

    fit = dict(fold=digest(g, assign), training=digest(clusters(x, entities)),
        dictionary=main.dictionary_, halves=main.calibration_, deployed=main.n_estimators_,
        structure=[describe(a) for a in main.estimators_],
        outputs={k: dict(merge=model.merge_error_, tables=table_hash(model),
                    validation=digest(model.decision_function(v)),
                    trees=[digest(a.values_, np.array([a.intercept_])) for a in model.estimators_])
                 for k, model in family.items()})
    for side, half in enumerate(fit["halves"]):
        take = assign == side
        half["weight_hashes"] = dict(train=weight(ids), stop=weight(units[take]), calibrate=weight(units[~take]))
    return x, fit, cpu, {k: model.decision_function for k, model in models.items()}, models


def job(key, info, grid, stage, expected):
    task, j, m = key
    if m in l.LIBS:
        x, details, cpu, prediction = native.fit(task, j, m, grid, info)
        predictors, models = {m: prediction}, {}
    else:
        x, details, cpu, predictors, models = fit_paths(task, j, m, grid, info, l.SPECS[m])
    if stage == "select":
        return dict(key=list(key), fit=details, cpu=cpu)
    require(encode(details) == encode(expected), "Validation trajectories, weights or model changed")
    test, response, _, ids = data.part(task, j, 2, info)
    chosen = queries(task, j, ids)
    report = {}
    for name, predict in predictors.items():
        score = summarize(task, response, predict(test), ids)
        game = None
        if name in l.LIBS or (name == "cohort" and task in l.ACTIVE):
            exact = None
            if name == "cohort":
                def exact(a, r):
                    return models[name].explain(a, reference=r)
            game = games.audit(task, x, test[chosen], predict, exact)
        report[name] = dict(score=score, game=game)
    return dict(key=list(key), results=report, queries=digest(chosen),
                distinct_ids=len(np.unique(ids[chosen])))


def run(stage, workers):
    if stage == "select":
        l.OUT.mkdir(parents=True, exist_ok=True)
        save(l.PLAN, encode(l.design()))
    doc = l.planned() if stage == "select" else l.locked()
    plan_hash = l.hash_file(l.PLAN)
    work = l.CACHE/plan_hash/("run_"+stage)
    meta = doc["meta"]
    order = l.keys(meta)
    prior = {}
    if stage != "select":
        prior = l.read(l.FIT)
        require(list(prior) == order, "Incomplete validation")
        work = work/l.hash_file(l.LOCK)
    work.mkdir(parents=True, exist_ok=True)
    records = {}

    def priority(key):
        t, j, m = key
        p = meta[t][j]["width"]
        if prior and m in l.PRIMARY and t in l.ACTIVE:
            return 2**p if p <= 10 else 8*p
        return p/10 if m not in l.LIBS else 0.

    print("Frozen", plan_hash, flush=True)
    with ProcessPoolExecutor(workers, initializer=lib.warm) as pool:
        futures = {}
        for key in sorted(order, key=priority, reverse=True):
            task, j, m = key
            dest = work/f"{task}-{j}-{m}.json"
            if dest.exists():
                records[key] = json.loads(dest.read_bytes())
                require(records[key]["key"] == list(key), "Wrong key")
                continue
            f = pool.submit(job, key, meta[task][j], doc["grid"][task][str(j)][m], stage,
                            prior[key]["fit"] if prior else None)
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
    require(doc == l.planned() and plan_hash == l.hash_file(l.PLAN), "Study changed")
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
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.stage, args.workers)
