"""Study 260. Compute all validation records before any outer score. Replay from training."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from time import process_time_ns

import numpy as np

from boostpaths.crest_paths import CrestBoost
from boostpaths.crest_paths.calibrate import optimize
from research.capped246.data import digest
from research.crest260 import ledger as l, native
from research.crest260.ledger import require, encode, save
from research.guarded247.audit import score
from research.relay259 import libraries as lib, games, data


def prepare_crest(task, j, m, grid, info, replica):
    x, y, _ = data.part(task, j, 0, info)
    v, z, group = data.part(task, j, 1, info)
    g, assign = native.halves(v, group)
    start = process_time_ns()
    models = CrestBoost().fit_family(x, y, eval_set=(v, z), groups=info["groups_x"],
                                      cats=info["cats"], validation_entities=group)
    cpu = process_time_ns()-start
    main = models["crest"]
    require(np.array_equal(main.validation_fold_, assign), "Shared validation roles")
    require([a.get_params() for a in main.estimators_] == grid, "Parameter mismatch")
    desc = dict(fold=digest(g, assign), traces=main.calibration_, deployed=main.n_estimators_,
                structure=[dict(trees=a.n_estimators_, hash=digest(a.rules_, a.parents_))
                           for a in main.estimators_],
                values={k: [digest(a.values_, np.array([a.intercept_])) for a in model.estimators_]
                        for k, model in models.items()},
                error={k: model.merge_error_ for k, model in models.items()})
    return x, desc, cpu, {k: model.decision_function for k, model in models.items()}, models


def prepare_native(task, j, m, grid, info, replica):
    x, y, _ = data.part(task, j, 0, info)
    v, z, group = data.part(task, j, 1, info)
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
    fit = prepare_crest if m == "crest" else prepare_native
    x, details, cpu, predictors, models = fit(task, j, m, grid, info, "replay" if stage == "replay" else "fit")
    if stage == "select":
        return dict(key=list(key), fit=details, cpu=cpu)
    require(encode(details) == encode(expected), "Validation trajectories, weights or model changed")
    test, response, _ = data.part(task, j, 2, info)
    report = {}
    for name, predict in predictors.items():
        exact = None
        if name in models:
            def exact(a, r):
                return models[name].explain(a, reference=r)
        report[name] = dict(score=score(response, predict(test)),
                            game=games.audit(task, x, test, predict, exact))
    return dict(key=list(key), results=report)


def run(arm, stage, workers):
    doc = l.plan() if stage == "select" else l.verify_lock()
    require(doc == native.design(), "Original grids changed")
    current = l.hash_file(__file__)
    run_lock = l.OUT/"runner.json"
    save(run_lock, encode(dict(source=current, protocol=l.hash_file(l.PLAN))))
    schedule = l.keys(doc, arm)
    work = l.CACHE/current/(stage+"_"+arm)
    if stage != "select":
        work = work/l.hash_file(l.LOCK)
    work.mkdir(parents=True, exist_ok=True)
    records = {}
    prev = {} if stage == "select" else l.read(l.validation(arm))

    def cost(key):
        t, j, m = key
        meta = doc["meta"][t][j]
        p = meta["width"]
        return meta["n"][0]*(p+5) if stage == "select" else prev[key]["cpu"]+(2**p if p <= 10 else 8*p)*1.e7

    with ProcessPoolExecutor(workers, initializer=lib.warm) as pool:
        futures = {}
        for key in sorted(schedule, key=cost, reverse=True):
            task, j, m = key
            dest = work/f"{task}-{j}-{m}.json"
            if dest.exists():
                records[key] = json.loads(dest.read_bytes())
                require(records[key]["key"] == list(key), "Wrong key")
                continue
            f = pool.submit(job, key, doc["meta"][task][j], doc["grid"][task][j][m], stage,
                            prev[key]["fit"] if prev else None)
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
            print(stage, arm, len(records), *key, flush=True)
    require(current == l.hash_file(__file__) and doc == l.plan(), "Protocol changed")
    payload = b"".join(encode(records[k]) for k in schedule)
    out = l.OUT/(arm+"_evaluations.jsonl")
    if stage == "select":
        out = l.validation(arm)
        save(out, payload)
        if all(l.validation(a).exists() for a in ("native", "crest")):
            save(l.LOCK, encode(l.receipt()))
    elif stage == "score":
        save(out, payload)
    else:
        require(payload == out.read_bytes().replace(b"\r\n", b"\n"), "Unstable outer result")
        save(l.OUT/(arm+"_replay.json"), encode(dict(evaluations=sha256(payload).hexdigest(),
             jobs=len(records), lock=l.hash_file(l.LOCK), source=current)))
    print("Verified", stage, arm, len(records), l.hash_file(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("crest", "native"))
    parser.add_argument("stage", choices=("select", "score", "replay"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.arm, args.stage, args.workers)
