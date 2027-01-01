"""Freeze, train, lock decisions, evaluate, independently replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.offset_paths import OffsetBoost
from boostpaths.loom_paths import LoomBoost
from research.offset256.proof import solve
from research.capped246.data import digest
from research.loom257 import data, ledger as l
from research.loom257.ledger import require, encode, save
from research.guarded247 import audit, search
from research.shared249 import search as grid249


def grid(m, n):
    if m in l.LIBS:
        return grid249.parameters(m, n)
    options = dict(loom={}, solo=dict(max_pairs=0), targets=dict(pair_targets=True),
                   flat=dict(strength=0.), detached=dict(coupled=False), offset={})[m]
    estimator = OffsetBoost if m == "offset" else LoomBoost
    return [estimator(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                      l2=p["l2"], random_state=data.SEED+i, **options).get_params()
            for i, p in enumerate(grid249.parameters("shared", n))]


def design():
    meta = json.loads(data.META.read_bytes())
    return dict(meta=meta, grid={t: [{m: grid(m, i["n"][0]) for m in l.MODES} for i in rows]
                                 for t, rows in meta.items()},
                files={p: l.hash_file(p) for p in l.FILES})


def fit(m, p, train, valid, groups, cats=()):
    if m in l.LIBS:
        return search.path(m, p, train, valid, l.CAP)
    start = process_time_ns()
    estimator = OffsetBoost if m == "offset" else LoomBoost
    model = estimator(**p).fit(*train, groups=groups, cats=cats, eval_set=valid)
    raw = model.decision_function(valid[0])
    curve = model.validation_curve_.tolist()
    i = int(np.argmin(curve))
    ns = process_time_ns()-start
    loss = float(np.logaddexp(0., (1.-2.*valid[1])*raw).mean())
    return (dict(params=p, curve=curve, best=curve[i], rounds=i+1, kept=model.n_estimators_,
                 hash=l.path_hash(curve), checked=loss, digest=digest(raw)), model, model, raw, ns)


def copies(trace, accounts, energy, tau):
    """Bound the joint optimum by independent optimizers on virtual field copies."""
    gain, score, scale, past, added, other = trace[:, 3:].T
    pair = accounts[:, 0] != accounts[:, 1]
    weight = np.where(pair, .5, 1.)
    r = np.sqrt(gain)*scale
    x = r*(1.+tau/np.sqrt(past+weight*r*r))
    y = r*(1.+tau/np.sqrt(other+weight*r*r))
    a = weight*x + (1.-weight)*y
    require(np.allclose(a, np.sqrt(gain), rtol=1.e-9, atol=1.e-9), "Stationarity")
    raw = np.bincount(accounts[:, 0], weights=weight*x*x, minlength=len(energy))
    raw += np.bincount(accounts[:, 1], weights=(1.-weight)*y*y, minlength=len(energy))
    delta = float(np.sum((x[pair]-y[pair])**2)/4.)
    require(abs(raw.sum()-gain.sum()-delta) < 1.e-7*(1.+gain.sum()), "Virtual mass")
    solutions = [solve(float(np.sqrt(m)), 2.*tau, tau) for m in raw]
    upper = float(sum(s for _, s in solutions))
    factors = np.array([b/np.sqrt(m) if m else 0. for m, (b, _) in zip(raw, solutions)])
    diff = x*factors[accounts[:, 0]]-y*factors[accounts[:, 1]]
    distance = float(np.sum(diff[pair]**2)/4.)
    require(.9903472644261834*upper-1.e-7 <= score.sum() <= upper-distance+1.e-7,
            "Frozen overlapping bound")
    return dict(upper=upper, excess=delta, distance=distance)


def structure(model):
    trace = model.levels_[model.levels_[:, :, 0] > 0]
    gain, score, scale, past, added = trace[:, 3:8].T
    tau = model.tau_
    h = 2.*tau
    norm = (np.sqrt(model.energy_)-h).sum()
    cost = 2.*tau*norm
    spent = (2.*scale-scale**2)*gain-score
    require(np.isclose(cost, spent.sum(), atol=1.e-6, rtol=1.e-8), "Field norm accounting")
    require(np.isclose((model.energy_-h*h).sum(), added.sum()), "Energy accounting")
    require((scale >= 2./3.-1.e-12).all() and (score >= gain*(2./3.-1.e-12)).all(),
            "Positive entry bound")
    ix = trace[:, 1].astype(np.int64)
    if isinstance(model, LoomBoost):
        parents = model.parents_[ix]
        accounts = model.charges_[ix]
        pairs = [list(map(int, key)) for key in model.encoder_.pairs_]
        extra = copies(trace, accounts, model.energy_, tau) if tau else {}
        eligible = list(map(int, model.encoder_.singles_))
    else:
        parents = np.repeat(model.encoder_.groups_[ix, None], 2, axis=1)
        pairs, extra, eligible = [], {}, model.encoder_.fields_
    return dict(nodes=int(trace[:, 0].sum()), levels=len(trace), eligible=eligible,
                evidence=int((ix >= model.n_features_in_).sum()), pairs=pairs,
                uses=int((parents[:, 0] != parents[:, 1]).sum()), copies=extra,
                fields=len(np.unique(parents)), minimum=float(scale.min(initial=1.)),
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
    for m in ("loom", *l.LIBS):
        p = grid(m, 400)[0]
        if m in l.LIBS:
            search.path(m, p, (x[:400], y[:400]), (x[400:], y[400:]), 3)
        else:
            fit(m, dict(p, n_estimators=3), (x[:400], y[:400]), (x[400:], y[400:]), list(range(7)))


def batch(doc, workers, phase, locks=None):
    cache = data.CACHE/l.hash_file(l.LOCK if locks else l.PLAN)/phase
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    def cost(key):
        t, j, m = key
        info = doc["meta"][t][j]
        if locks:
            return sum(len(x["curve"]) for x in locks[key][0]) * info["n"][0] * (
                info["width"] + 60 if m not in l.LIBS else 90 if m == "catboost" else 10)
        return info["n"][0]*(info["width"]+60) * (4 if m == "catboost" else 1)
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
