"""Paired categorical evaluation of the immutable 257 estimator and libraries."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from time import process_time_ns

import numpy as np
import pandas as pd

from research.capped246 import libraries
from research.capped246.data import digest
from research.carte258 import ledger as l
from research.carte258.ledger import require, encode, save
from research.carte258.measure import display
from research.cpu202 import search as cpu
from research.energy255.native import frame
from research.guarded247 import audit
from research.loom257 import run as frozen


def part(task, j, z, info):
    blob = (l.CACHE/"arrays"/f"{task}-{j}-{z}.npz").read_bytes()
    require(sha256(blob).hexdigest() == info["sha256"][z], "Changed role array")
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        x, y = archive["x"], archive["y"]
    require(x.shape == (info["n"][z], info["width"]) and np.isfinite(x).all()
            and x.dtype == np.float64 and y.shape == (len(x),) and y.dtype == np.int64
            and set(y) == {0, 1}, "Role shape or labels")
    return x, y


def design():
    meta = json.loads(l.SOURCES.read_bytes())["meta"]
    grid = {t: [{m: frozen.grid(m.removeprefix("rank_"), d["n"][0]) for m in l.MODES}
                for d in folds] for t, folds in meta.items()}
    return dict(meta=meta, grid=grid, files={p: l.hash_file(p) for p in l.FILES})


class Schema:
    """Use a common train-only vocabulary, including the code 0 for unseen keys."""
    def __init__(self, x, info):
        self.groups, self.cats = info["groups_x"], info["cats"]
        self.widths = {i: int(x[:, i].max())+1 for i in self.cats}
        for j, width in self.widths.items():
            require(np.array_equal(np.unique(x[:, j]), np.arange(1, width)), "Training ranks")

    def convert(self, x, name):
        if name not in l.LIBS:
            return x
        data = frame(x, self.groups, self.cats)
        if name != "catboost":
            for j, width in self.widths.items():
                data[str(j)] = pd.Categorical.from_codes(x[:, j].astype(np.int32), categories=range(width))
        return data


def fit(m, params, train, valid, schema, cap=l.CAP):
    if m not in l.LIBS:
        return frozen.fit(m.removeprefix("rank_"), params, train, valid, schema.groups, schema.cats)
    start = process_time_ns()
    model, curve = cpu.train(m, params, *train, cap, valid, schema.cats)
    curve = [float(v) for v in curve]
    i = int(np.argmin(curve))
    if libraries.count(m, model) > i+1:
        if m == "xgboost":
            model = model[:i+1]
            model.set_param({"nthread": 1})
        elif m == "catboost":
            model.shrink(ntree_end=i+1)
        else:
            model.model_from_string(model.model_to_string(num_iteration=i+1))
            model.best_iteration = i+1
    kept = libraries.count(m, model)
    require(1 <= kept <= i+1 and (m == "lightgbm" or kept == i+1), "Best prefix")
    wrapped = libraries.wrap(m, model)
    raw = wrapped.decision_function(valid[0])
    clock = process_time_ns()-start
    loss = float(np.logaddexp(0., (1.-2.*valid[1])*raw).mean())
    path = dict(params=params, curve=curve, best=curve[i], rounds=i+1, kept=kept,
                hash=l.path_hash(curve), checked=loss, digest=digest(raw))
    return path, wrapped, model, raw, clock


def job(key, params, info, lock=None):
    task, j, m = key
    x, y = part(task, j, 0, info)
    v, z = part(task, j, 1, info)
    schema = Schema(x, info)
    train, valid = (schema.convert(x, m), y), (schema.convert(v, m), z)
    paths, models, native, _, clocks = zip(*(fit(m, p, train, valid, schema) for p in params))
    if lock is None:
        return dict(key=list(key), paths=list(paths), clocks=[list(clocks)])
    expected, rules = lock
    require(encode(paths) == encode(expected), "Refit changed validation records")
    test, response = part(task, j, 2, info)

    def predict(a):
        u = schema.convert(a, m)
        return np.column_stack([model.decision_function(u) for model in models])

    from research.carte258 import native_shap
    raw = predict(test)
    group = schema.groups
    library = m.removeprefix("rank_") in l.LIBS
    if m == "catboost":
        games = native_shap.games(task, x, test, group, schema.cats, native)
    elif library:
        games = native_shap.generic_games(task, x, test, group, predict)
    else:
        games = audit.games(task, m, x, test, group, models, native)
    bases, phi, design_hash, errors, _, refs = games
    cross = None
    if m == "loom":
        base2, phi2, ref_design, *_ = native_shap.generic_games(task, x, test, group, predict)
        cross = float(max(np.max(np.abs(bases-base2)), np.max(np.abs(phi-phi2))))
        require(ref_design == design_hash and cross < 1.e-8, "LoomBoost exhaustive discrepancy")
    results = {}
    for name, ids in rules.items():
        f = raw[:, ids].mean(axis=-1)
        game = display(bases[:, ids].mean(-1), phi[:, :, :, ids].mean(-1), f,
                       test[:32], refs, design_hash, lambda a: predict(a)[:, ids].mean(-1),
                       max(errors[i] for i in ids))
        require(game["error"] < 1.e-8, "Shapley efficiency")
        results[name] = dict(score=audit.score(response, f), display=game)
    return dict(key=list(key), results=results, scores=[audit.score(response, v) for v in raw.T],
                cross=cross, structure=[] if library else [frozen.structure(model) for model in models])


def batch(doc, workers, phase, locks=None):
    cache = l.CACHE/l.hash_file(l.LOCK if locks else l.PLAN)/phase
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}

    def cost(key):
        t, j, m = key
        n = doc["meta"][t][j]["n"][0]
        return sum(locks[key][2]) if locks else n*(10 if m == "catboost" else
                                                   3 if m == "rank_catboost" else 1)

    with ProcessPoolExecutor(workers, initializer=frozen.warm) as pool:
        jobs = {}
        for k in sorted(l.keys(), key=cost, reverse=True):
            t, j, m = k
            dest = cache/f"{t}-{j}-{m}.json"
            if phase != "replay" and dest.exists():
                rows[k] = json.loads(dest.read_bytes())
                require(rows[k]["key"] == list(k), "Cache mismatch")
                continue
            f = pool.submit(job, k, doc["grid"][t][j][m], doc["meta"][t][j],
                            locks[k][:2] if locks else None)
            jobs[f] = k, dest
        for f in as_completed(jobs):
            k, dest = jobs[f]
            try:
                row = json.loads(encode(f.result()))
                if locks is None:
                    l.validate(row, doc["grid"][k[0]][k[1]][k[2]])
            except Exception as exc:
                raise RuntimeError(f"Failed job {k}") from exc
            if phase != "replay":
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(encode(row))
                tmp.replace(dest)
            rows[k] = row
            print(phase, len(rows), *k, flush=True)
    require(l.plan() == doc, "Protocol changed")
    return b"".join(encode(rows[k]) for k in l.keys())


def run(stage, workers):
    if stage == "freeze":
        save(l.PLAN, encode(design()))
    doc = l.plan()
    require(encode(design()) == l.PLAN.read_bytes(), "Grid changed")
    print("Protocol", l.hash_file(l.PLAN), flush=True)
    if stage == "freeze":
        return
    frozen.warm()
    if stage == "select":
        save(l.TRIALS, batch(doc, workers, "select"))
        save(l.LOCK, encode(l.decisions(doc, l.read(l.TRIALS))))
        print("Decisions", l.hash_file(l.LOCK))
        return
    trials = l.read(l.TRIALS)
    locked = l.decisions(doc, trials)
    require(encode(locked) == l.LOCK.read_bytes(), "Decision mismatch")
    locks = {(t, j, m): (r["paths"], locked["choices"][t][j][m], r["clocks"][0])
             for (t, j, m), r in trials.items()}
    content = batch(doc, workers, stage, locks)
    if stage == "score":
        save(l.FITS, content)
    else:
        require(l.FITS.read_bytes().replace(b"\r\n", b"\n") == content, "Replay mismatch")
        save(l.OUT/"replay.json", encode(dict(evaluations=l.hash_file(l.FITS), jobs=len(locks),
                                             plan=l.hash_file(l.PLAN), lock=l.hash_file(l.LOCK))))
    print(stage, len(locks), "jobs", l.hash_file(l.FITS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "select", "score", "replay"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)
