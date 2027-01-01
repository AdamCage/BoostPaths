"""Fit and calibrate before test access, then verify every recorded decision on replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from time import process_time_ns

import numpy as np

from boostpaths.crest_paths.calibrate import optimize
from boostpaths.crest_paths.model import clusters
from boostpaths.strand_paths import StrandBoost
from boostpaths.weave_paths import WeaveBoost
from research.capped246.data import digest
from research.external263 import ledger as l, data, native
from research.external263.ledger import require, save, encode
from research.external263.units import queries, summarize
from research.relay259 import games, libraries as lib
from research.strand261.run import table_hash
from research.weave262.run import trace


def fit_paths(task, j, m, grid, info, replica):
    x, y, entities, _ = data.part(task, j, 0, info)
    v, z, group, _ = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    start = process_time_ns()
    estimator = WeaveBoost() if m == "weave" else StrandBoost()
    family = estimator.fit_family(x, y, cats=info["cats"], eval_set=(v, z), entities=entities,
                                  validation_entities=group, policies=("strand", "tree"))
    cpu = process_time_ns()-start
    main = family["strand"]
    require(np.array_equal(main.validation_fold_, assign), "Shared roles")
    require([a.get_params() for a in main.estimators_] == grid, "Path settings")
    models = {m: main, ("bare" if m == "weave" else "tree"): family["tree"]}

    def describe(a):
        if m == "weave":
            return trace(a)
        return dict(trees=a.n_estimators_, hash=digest(a.rules_, a.parents_, a.encoder_.fold_,
                    *a.thresholds_), levels=digest(a.levels_))

    fit = dict(fold=digest(g, assign), training=digest(clusters(x, entities)),
        dictionary=main.dictionary_, halves=main.calibration_, deployed=main.n_estimators_,
        structure=[describe(a) for a in main.estimators_],
        outputs={k: dict(merge=model.merge_error_, tables=table_hash(model),
                    validation=digest(model.decision_function(v)),
                    trees=[digest(a.values_, np.array([a.intercept_])) for a in model.estimators_])
                 for k, model in family.items()})
    return x, fit, cpu, {k: model.decision_function for k, model in models.items()}, models


def prepare_native(task, j, m, grid, info, replica):
    x, y, _, _ = data.part(task, j, 0, info)
    v, z, group, _ = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    schema = lib.old.Schema(x, info)
    traces, parts = [], []
    cpu = 0
    fold = digest(g, assign)
    root = native.directory(replica)
    for side in range(2):
        take = assign == side
        check = (schema.convert(v[take], m), z[take])
        models, paths = [], []
        for i in range(6):
            path = lib.path_for(root/str(side), (task, j, m, i))
            row = json.loads(path.with_suffix(".json").read_bytes())
            require(row["fold"] == fold and row["key"] == [task, j, m, side, i] and
                    row["n"] == int(take.sum()) and row["path"]["params"] == grid[i], "Native fit mismatch")
            models.append(lib.official.wrap(m, lib.load(m, path, check, row)))
            paths.append(row["path"])
            cpu += row["ns"]
        start = process_time_ns()

        def unscaled(a):
            encoded = schema.convert(a, m)
            return np.mean([model.decision_function(encoded) for model in models], axis=0)

        mu = float(unscaled(x).mean())
        raw = unscaled(v[~take])
        b, w, checks = optimize((raw-mu)[:, None], z[~take], mu, g[~take], scale_only=True)
        cpu += process_time_ns()-start
        traces.append(dict(paths=paths, stop=int(take.sum()), calibrate=int((~take).sum()),
                           groups=int(len(np.unique(g[~take]))), digest=digest(raw),
                           mu=mu, b=b, w=float(w[0]), **checks))
        parts.append((models, mu+b-mu*w[0], w[0]))

    def evaluate(a, calibrated):
        encoded = schema.convert(a, m)
        result = []
        for models, shift, scale in parts:
            raw = np.mean([model.decision_function(encoded) for model in models], axis=0)
            result.append(shift+scale*raw if calibrated else raw)
        return (result[0]+result[1])*.5

    return x, dict(fold=fold, traces=traces), cpu, {
        m: lambda a: evaluate(a, True), "plain_"+m: lambda a: evaluate(a, False)}, {}


def job(key, info, grid, stage, expected):
    task, j, m = key
    fit = prepare_native if m in l.LIBS else fit_paths
    x, details, cpu, predictors, models = fit(task, j, m, grid, info, "replay" if stage == "replay" else "fit")
    if stage == "select":
        return dict(key=list(key), fit=details, cpu=cpu)
    require(encode(details) == encode(expected), "Validation trajectories, weights or model changed")
    test, response, _, ids = data.part(task, j, 2, info)
    chosen = queries(task, j, ids)
    report = {}
    for name, predict in predictors.items():
        score = summarize(task, response, predict(test), ids)
        game = None
        if name in l.PRIMARY:
            exact = None
            if name == "weave":
                def exact(a, r):
                    return models[name].explain(a, reference=r)
            game = games.audit(task, x, test[chosen], predict, exact)
        report[name] = dict(score=score, game=game)
    return dict(key=list(key), results=report, queries=digest(chosen),
                distinct_ids=len(np.unique(ids[chosen])))


def run(stage, workers):
    doc = l.plan() if stage == "select" else l.locked()
    require(doc == native.design(), "Original grids changed")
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
        if prior and m in l.PRIMARY:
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
            f = pool.submit(job, key, meta[task][j], doc["grid"][task][j][m], stage,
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
    require(doc == l.plan() and plan_hash == l.hash_file(l.PLAN), "Study changed")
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
