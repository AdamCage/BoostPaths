"""Freeze, train, lock decisions, evaluate, independently replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.offset_paths import OffsetBoost
from research.capped246.data import digest
from research.offset256 import data, ledger as l
from research.offset256.ledger import require, encode, save
from research.guarded247 import audit, search
from research.shared249 import search as grid249


def grid(m, n):
    if m in l.LIBS:
        return grid249.parameters(m, n)
    options = dict(offset={}, cold=dict(offset=0.), encoded=dict(strength=0.),
                   smooth=dict(evidence=False), bare=dict(strength=0., evidence=False),
                   hard=dict(offset=0., strength=.4, evidence=False))[m]
    return [OffsetBoost(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                        l2=p["l2"], **options).get_params()
            for p in grid249.parameters("shared", n)]


def design():
    meta = json.loads(data.META.read_bytes())
    return dict(meta=meta, grid={t: [{m: grid(m, i["n"][0]) for m in l.MODES} for i in rows]
                                 for t, rows in meta.items()},
                files={p: l.hash_file(p) for p in l.FILES})


def fit(m, p, train, valid, groups, cats=()):
    if m in l.LIBS:
        return search.path(m, p, train, valid, l.CAP)
    start = process_time_ns()
    model = OffsetBoost(**p).fit(*train, groups=groups, cats=cats, eval_set=valid)
    raw = model.decision_function(valid[0])
    curve = model.validation_curve_.tolist()
    i = int(np.argmin(curve))
    ns = process_time_ns()-start
    loss = float(np.logaddexp(0., (1.-2.*valid[1])*raw).mean())
    return (dict(params=p, curve=curve, best=curve[i], rounds=i+1, kept=model.n_estimators_,
                 hash=l.path_hash(curve), checked=loss, digest=digest(raw)), model, model, raw, ns)


def structure(model):
    trace = model.levels_[model.levels_[:, :, 0] > 0]
    gain, score, scale, past, added = trace[:, 3:].T
    spent = (2.*scale-scale**2)*gain-score
    tau = model.tau_
    h = model.offset*tau
    norm = (np.sqrt(model.energy_)-h).sum()
    cost = 2.*tau*norm
    require(np.isclose(cost, spent.sum(), atol=1.e-6, rtol=1.e-8), "Field norm accounting")
    require(np.isclose((model.energy_-h*h).sum(), added.sum()), "Energy accounting")
    if model.offset == 2.:
        require((scale >= 2./3.-1.e-12).all() and (score >= gain*(2./3.-1.e-12)).all(),
                "Positive entry bound")
    return dict(nodes=int(trace[:, 0].sum()), levels=len(trace),
                eligible=model.encoder_.fields_, evidence=int((trace[:, 1] >= model.n_features_in_).sum()),
                fields=int((model.energy_ > h*h).sum()), minimum=float(scale.min(initial=1.)),
                norm=float(norm), paid=float(cost), tau=tau,
                raw=float(gain.sum()), score=float(score.sum()), energy=float(added.sum()),
                digest=digest(model.rules_, model.values_, model.levels_, model.energy_))


def job(key, params, info, lock=None):
    t, j, m = key
    train, valid = (data.part(t, j, z, info) for z in (0, 1))
    paths, models, native, _, clocks = zip(*(fit(m, p, train, valid, info["groups_x"], info["cats"])
                                             for p in params))
    if lock is None:
        return dict(key=list(key), paths=list(paths), clocks=[list(clocks)])
    expected, rules = lock
    require(list(paths) == expected, "Refit changed validation records")
    test, y = data.part(t, j, 2, info)
    bases, phi, design_hash, errors, _, _ = audit.games(t, m, train[0], test, info["groups_x"],
                                                       models, native)
    raw = np.stack([model.decision_function(test) for model in models], axis=-1)
    results = {}
    for name, ids in rules.items():
        f = raw[:, ids].mean(axis=-1)
        game = audit.explanation(t, bases[:, ids].mean(axis=-1), phi[:, :, :, ids].mean(axis=-1),
                                 f, design_hash, max(errors[i] for i in ids))
        require(game["error"] < (5.e-4 if m == "xgboost" else 1.e-8), "Shapley efficiency")
        results[name] = dict(score=audit.score(y, f), display=game)
    return dict(key=list(key), results=results, scores=[audit.score(y, v) for v in raw.T],
                structure=[] if m in l.LIBS else [structure(model) for model in models])


def warm():
    global limits
    limits = threadpool_limits(limits=1)
    x = np.random.default_rng(42).normal(size=(500, 7))
    y = (x[:, 0] > x[:, 1]).astype(np.int64)
    for m in ("offset", *l.LIBS):
        p = grid(m, 400)[0]
        if m in l.LIBS:
            search.path(m, p, (x[:400], y[:400]), (x[400:], y[400:]), 3)
        else:
            fit(m, dict(p, n_estimators=3), (x[:400], y[:400]), (x[400:], y[400:]), list(range(7)))


def batch(doc, workers, phase, locks=None):
    cache = data.CACHE/l.hash_file(l.PLAN)/phase
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    def cost(key):
        t, j, m = key
        info = doc["meta"][t][j]
        return info["n"][0]*info["width"]*len(doc["grid"][t][j][m])
    order = sorted(l.keys(doc), key=cost, reverse=True)
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        jobs = {}
        for k in order:
            t, j, m = k
            dest = cache/f"{t}-{j}-{m}.json"
            if phase != "replay" and dest.exists():
                rows[k] = json.loads(dest.read_bytes())
                require(rows[k]["key"] == list(k), "Cache mismatch")
                continue
            f = pool.submit(job, k, doc["grid"][t][j][m], doc["meta"][t][j],
                            locks[k] if locks else None)
            jobs[f] = k, dest
        for f in as_completed(jobs):
            k, dest = jobs[f]
            row = json.loads(encode(f.result()))
            if locks is None:
                l.validate(row, doc["grid"][k[0]][k[1]][k[2]])
            if phase != "replay":
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(encode(row))
                tmp.replace(dest)
            rows[k] = row
            print(phase, len(rows), *k, flush=True)
    require(l.plan() == doc, "Protocol changed")
    return {k: rows[k] for k in l.keys(doc)}


def run(stage, workers):
    if stage == "freeze":
        l.OUT.mkdir(parents=True, exist_ok=True)
        save(l.PLAN, encode(design()))
    doc = l.plan()
    require(encode(design()) == l.PLAN.read_bytes(), "Grid changed")
    print("Protocol", l.hash_file(l.PLAN), flush=True)
    if stage == "freeze":
        return
    warm()
    if stage == "select":
        first = batch(doc, workers, "first")
        save(l.TRIALS, b"".join(map(encode, first.values())))
        save(l.LOCK, encode(l.decisions(doc, first)))
        print("Decisions", l.hash_file(l.LOCK))
        return
    trials = l.read(l.TRIALS)
    locked = l.decisions(doc, trials)
    require(encode(locked) == l.LOCK.read_bytes(), "Decision mismatch")
    locks = {(t, j, m): (r["paths"], locked["choices"][t][j]["modes"][m])
             for (t, j, m), r in trials.items()}
    results = batch(doc, workers, stage, locks)
    content = b"".join(map(encode, results.values()))
    if stage == "score":
        save(l.FITS, content)
    else:
        require(l.FITS.read_bytes().replace(b"\r\n", b"\n") == content, "Replay mismatch")
        save(l.OUT/"replay.json", encode(dict(evaluations=l.hash_file(l.FITS), jobs=len(results),
                                             plan=l.hash_file(l.PLAN), lock=l.hash_file(l.LOCK))))
    print(stage, len(results), "jobs", l.hash_file(l.FITS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "select", "score", "replay"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)
