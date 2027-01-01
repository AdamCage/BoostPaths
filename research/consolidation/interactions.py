"""Interaction diagnostics on numeric D folds. No scorer or access to held-out labels."""
from __future__ import annotations

import os
if __name__ in {"__main__", "__mp_main__"}:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import inspect
import io
import json
from pathlib import Path
import pickle
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.cycle_paths import CycleBoost
from boostpaths.expression_paths import ExpressionBoost
from boostpaths.expression_paths.grammar import Expression, ARITY, tolerances
from boostpaths.expression_paths.search import threshold
from research.expression254 import data as simulation, dictionary

from . import adapters, data
from .inventory import BASE, HERE, OUT, ROOT
from .trajectory import digest, encode, jobs, publish, rss, D_FILE, SEED

HOME = ROOT / "outputs/consolidation/c01/interactions"
PLAN = OUT / "interactions_plan.json"
LOCK = OUT / "interactions_lock.json"
LEDGER = OUT / "interactions_predictions.jsonl"
SYNTH = OUT / "interactions_geometry.jsonl"
MANIFEST = OUT / "interactions_manifest.json"
LOCAL = ("axis-local", "local-2", "local-4", "shared-pool", "global-FE")
LEVEL = ("axis252", "common252", "cycle252")
METHODS = LOCAL + LEVEL + adapters.RIVALS + tuple(name+"-FE" for name in adapters.RIVALS)
ROUNDS, PATIENCE = 96, 24
CONFIG = dict(max_depth=6, learning_rate=.10, l2=6., max_bins=128, min_leaf=8)
LAWS = ("ros", "product", "radial")
SEEDS = tuple(range(25401, 25411))


def plan():
    paths = [Path(__file__), D_FILE, HERE/"data.py", HERE/"trajectory.py",
             HERE/"INTERACTIONS.md", HERE/"decision_rule.yaml", ROOT/"env/regularization/uv.lock",
             ROOT/"tests/test_consolidation_interactions.py", ROOT/"research/expression254/data.py",
             ROOT/"research/expression254/dictionary.py"]
    for folder in ("expression_paths", "canopy_paths", "cycle_paths"):
        paths.extend(sorted((ROOT/"src/boostpaths"/folder).glob("*.py")))
    code = {p.relative_to(ROOT).as_posix(): data.sha(p) for p in paths}
    for obj in (adapters.Encoder, adapters.split_valid, adapters.calibrate,
                adapters.library, adapters.raw):
        code[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    roster = [dict(task=m["task"], fold=m["fold"], family=m["family"], inputs=digest(m))
              for m in jobs()]
    versions = {lib: version(lib) for lib in (*adapters.RIVALS, "numpy", "numba",
                                              "scipy", "scikit-learn")}
    return dict(base=BASE, roles="D", threads=1, seed=SEED, profile=CONFIG, methods=METHODS,
                library_grid=adapters.GRID[0], code=code, jobs=roster, rounds=ROUNDS,
                patience=PATIENCE, simulations=LAWS, seeds=SEEDS,
                python=platform.python_version(), versions=versions)


def fixed():
    if PLAN.read_bytes() != encode(plan()):
        raise ValueError("Interaction plan, inputs or code changed")
    return data.sha(PLAN)


def components(x, groups):
    """Transitive closure of duplicate profiles and shared entities."""
    _, group = np.unique(groups, return_inverse=True)
    group = group.ravel()
    parent = np.arange(group.max()+1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.array(x, order="C", dtype="<f4")
    arr[arr == 0] = 0.
    arr[np.isnan(arr)] = np.nan
    profiles = arr.view(f"V{arr.strides[0]}").ravel()
    first = {}
    for value, entity in zip(profiles, group, strict=True):
        a = root(first.setdefault(value.tobytes(), entity))
        b = root(entity)
        parent[max(a, b)] = min(a, b)
    return np.array([root(i) for i in group])


def folds(train, seed):
    rng = np.random.default_rng([254, seed, 121])
    ids = components(train["x"], train["g"])
    if "time" in train:
        t = train["time"]
        periods = np.array_split(np.unique(t), 4)
        if not len(periods[-1]):
            raise ValueError("Four periods required")
        parts = [np.flatnonzero(np.isin(t, p)) for p in periods]
        pairs = [(np.concatenate(parts[:j]), parts[j]) for j in range(1, 4)]
    else:
        levels = np.array_split(rng.permutation(np.unique(ids)), 3)
        parts = [rng.permutation(np.flatnonzero(np.isin(ids, v))) for v in levels]
        pairs = [(np.concatenate(parts[:j]+parts[j+1:]), v) for j, v in enumerate(parts)]
    for a, b in pairs:
        a = a[~np.isin(ids[a], ids[b])]
        a = rng.permutation(a)[:512]
        b = rng.permutation(b)[:256] if "time" in train else b[:256]
        times = (t[a], t[b]) if "time" in train else None
        data.safe_roles((ids[a], ids[b]), times)
        yield a, b


def eligibility(x):
    return np.array([len(np.unique(v[np.isfinite(v)])) > 10 for v in x.T], dtype=bool)


def select(train, mask, seed):
    """254 dictionary with group-aware or forward inner validation, train only."""
    keys = dictionary.universe(mask, seed)
    scores = np.zeros(len(keys))
    parts = []
    for a, b in folds(train, seed):
        parts.append([digest(a.tolist()), digest(b.tolist())])
        # Each inner screen learns its numerical transformation from a alone.
        x = adapters.Encoder().fit(train["x"][a]).transform(train["x"][np.r_[a,b]])
        y = train["y"][np.r_[a,b]].astype(float)
        ia, ib = np.arange(len(a)), np.arange(len(a), len(a)+len(b))
        scores += dictionary.score(x, y, keys, tolerances(x[ia]), ia, ib) / 3.
    if not np.isfinite(scores).all():
        raise ArithmeticError("Invalid dictionary scores")
    idx = np.argsort(-scores, kind="stable")[:dictionary.KEEP]
    bank = [Expression.from_key(keys[i]) for i in idx]
    return bank, dict(keys=[e.key for e in bank], candidates=len(keys), folds=parts)


def design(x, obj):
    x = obj["encoder"].transform(x)
    if obj["extra"]:
        return dictionary.extend(x, obj["bank"], obj["tol"])
    return x


def forecast(obj, x):
    if obj["model"] is None:
        return np.full(len(x), obj["fallback"], dtype=float)
    raw = adapters.raw(obj["base"], obj["model"], design(x, obj))
    result = np.asarray(raw * obj["scale"] + obj["offset"], dtype=np.float64)
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise ArithmeticError("Invalid logits")
    return result


def estimate(train, valid, name, seed, rounds=ROUNDS, patience=PATIENCE):
    if name not in METHODS:
        raise ValueError("Unknown interaction procedure")
    y = train["y"]
    stop, cal = adapters.split_valid(valid, seed)
    times = (valid["time"][stop], valid["time"][cal]) if "time" in valid else None
    data.safe_roles((valid["g"][stop], valid["g"][cal]), times)
    z = valid["y"][stop]
    encoder = adapters.Encoder().fit(train["x"])
    base = name.removesuffix("-FE")
    mask = eligibility(train["x"])
    selection, bank = None, []
    t0 = time.process_time()
    if name.endswith("-FE"):
        bank, selection = select(train, mask, seed)
    prep = time.process_time()-t0
    extra = base in adapters.RIVALS and name.endswith("-FE")
    obj = dict(base=base, encoder=encoder, extra=extra, bank=bank, scale=1., offset=0.)
    if extra:
        obj["tol"] = tolerances(encoder.transform(train["x"]))
    x = design(train["x"], obj)
    v = design(valid["x"][stop], obj)
    args = dict(n_estimators=rounds, patience=patience, **CONFIG)
    if name in LOCAL:
        model = ExpressionBoost(mode=name, seed=seed, **args)
        model.fit(x, y, eligible=mask, eval_set=(v,z),
                  dictionary=bank if name=="global-FE" else None)
    elif name in LEVEL:
        model = CycleBoost(mode=name[:-3], **args).fit(x, y, eval_set=(v,z))
    else:
        model = adapters.library(base, x, y, v, z, (), seed, rounds, patience, 0)
    obj["model"] = model
    f = forecast(obj, valid["x"][cal])
    obj["scale"], obj["offset"] = adapters.calibrate(valid["y"][cal], f)
    decisions = dict(selection=selection, selection_cpu=prep, fields=int(mask.sum()),
                     stop_rows=int(stop.sum()), calibration_rows=int(cal.sum()),
                     scale=obj["scale"], offset=obj["offset"])
    return obj, decisions


def structure(name, model):
    if name in LOCAL:
        ops = model.trees_[:,0].astype(int)
        arity = np.asarray(ARITY)[ops[ops >= 0]]
        return dict(rounds=model.best_iteration, tried=model.attempted,
                    splits=len(arity), arities=np.bincount(arity, minlength=5)[1:].tolist(),
                    arithmetic_roots=int((ops[model.roots_] > 0).sum()))
    if name in LEVEL:
        return dict(rounds=model.n_estimators_, tried=model.evaluated_,
                    splits=int(model.levels_[:,:,8].sum()),
                    paired=int(model.levels_[:,:,9].sum()))
    base = name.removesuffix("-FE")
    if base == "catboost":
        return dict(rounds=int(model.tree_count_))
    return dict(rounds=int(model.best_iteration_) if base=="lightgbm"
                else int(model.best_iteration)+1)


def elapsed(cpu, wall):
    return time.process_time()-cpu, time.perf_counter()-wall


def record(meta, name, frozen):
    token = digest([meta, name, frozen])
    path = HOME/"fit"/(token+".json")
    payload = json.loads(path.read_bytes())
    row = payload["row"]
    if (digest(row) != payload["digest"] or row["key"] != token or row["method"] != name
            or row["inputs"] != digest(meta) or row["task"] != meta["task"]
            or row["fold"] != meta["fold"] or row["family"] != meta["family"]
            or row["model_sha256"] != data.sha(path.with_suffix(".bin"))):
        raise ValueError("Interaction fit cache mismatch")
    return row


def train_one(meta, train, valid, name, position, frozen):
    token = digest([meta, name, frozen])
    path = HOME/"fit"/(token+".json")
    if path.exists():
        return record(meta, name, frozen)
    seed = SEED + meta["fold"]
    status, error = "ok", None
    t, w = time.process_time(), time.perf_counter()
    try:
        obj, decision = estimate(train, valid, name, seed)
    except (MemoryError, ArithmeticError, ValueError, RuntimeError) as exc:
        # Keep every method in each fold. Never try an alternative configuration.
        status, error = type(exc).__name__, str(exc).split("\n")[0][:160]
        y = train["y"]
        obj = dict(model=None, fallback=float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5))))
        decision = dict(fallback=obj["fallback"])
    cpu, wall = elapsed(t, w)
    t = time.process_time()
    summary = structure(name, obj["model"]) if status == "ok" else {}
    blob = pickle.dumps(obj, protocol=5)
    fingerprint = publish(path.with_suffix(".bin"), blob)
    # Check serialization on allowed inputs before committing the fit.
    before = forecast(obj, valid["x"])
    after = forecast(pickle.loads(blob), valid["x"])
    np.testing.assert_allclose(before, after, rtol=0., atol=1e-10)
    row = dict(task=meta["task"], fold=meta["fold"], family=meta["family"], method=name,
               key=token, seed=seed, inputs=digest(meta), position=position, status=status,
               error=error, model_sha256=fingerprint, cpu=cpu, wall=wall, fit_rss=rss(),
               diagnostic_cpu=time.process_time()-t, decision=decision, structure=summary,
               validation_parity=float(np.max(np.abs(before-after))))
    publish(path, encode(dict(row=row, digest=digest(row))))
    return row


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(192, 4))
    y = (x[:,0] > .2).astype(np.int64)
    g = np.arange(len(x))
    tr = dict(x=x[:128], y=y[:128], g=g[:128])
    va = dict(x=x[128:], y=y[128:], g=g[128:])
    for name in ("local-4", "global-FE", "cycle252", *adapters.RIVALS):
        estimate(tr, va, name, SEED, rounds=2, patience=2)


def train_fold(meta, frozen):
    train, valid = data.read(meta, "train"), data.read(meta, "valid")
    times = (train["time"], valid["time"]) if meta["temporal"] else None
    data.safe_roles((train["g"], valid["g"]), times)
    order = np.random.default_rng([SEED, 254, meta["fold"], *meta["task"].encode()])
    with threadpool_limits(limits=1):
        for i, method in enumerate(order.permutation(METHODS)):
            train_one(meta, train, valid, str(method), i, frozen)
    return meta["task"], meta["fold"]


def lock(frozen):
    rows = []
    for meta in jobs():
        choices = set()
        for method in METHODS:
            row = record(meta, method, frozen)
            if method.endswith("-FE") and row["status"] == "ok":
                choices.add(digest(row["decision"]["selection"]))
            rows.append(row)
        if len(choices)>1:
            raise ValueError("Global feature dictionaries differ")
    return dict(plan=frozen, records=rows)


def predict_one(meta, row, query, replay=False):
    if "y" in query:
        raise PermissionError("Test labels are scorer-only")
    path = HOME/"pred"/(row["key"] + ".npy")
    note = path.with_suffix(".json")
    expected = {k: row[k] for k in ("task", "fold", "family", "method", "cpu", "wall", "status")}
    expected.update(filename=path.relative_to(HOME).as_posix(), entry=digest(row))
    if note.is_file():
        payload = json.loads(note.read_bytes())
        out = payload["row"]
        if (payload["digest"] != digest(out) or any(out[k] != v for k,v in expected.items())
                or out["sha256"] != data.sha(path)):
            raise ValueError("Interaction prediction cache mismatch")
        if not replay:
            return out
    elif replay:
        raise ValueError("Missing prediction receipt")
    model_blob = (HOME/"fit"/(row["key"]+".bin")).read_bytes()
    if sha256(model_blob).hexdigest() != row["model_sha256"]:
        raise ValueError("Interaction model changed")
    obj = pickle.loads(model_blob)
    x = query["x"]
    t = time.perf_counter()
    logits = forecast(obj, x)
    batch_s = time.perf_counter()-t
    if len(logits) != meta["n"][2]:
        raise ValueError("Wrong number of query rows")
    buf = io.BytesIO()
    np.save(buf, logits, allow_pickle=False)
    if replay:
        if path.read_bytes() != buf.getvalue():
            raise ValueError("Interaction replay mismatch")
        return out
    fingerprint = publish(path, buf.getvalue())
    samples = []
    for j in range(32):
        i = j % len(logits)
        start = time.perf_counter_ns()
        value = forecast(obj, x[i:i+1])
        if j:
            samples.append((time.perf_counter_ns()-start)/1e6)
        np.testing.assert_allclose(value, logits[i:i+1], rtol=0., atol=1e-6)
    p50, p95 = np.percentile(samples,[50,95])
    out = dict(expected, sha256=fingerprint, p50=float(p50), p95=float(p95),
               batch_s=batch_s, rss=max(rss(), row["fit_rss"]))
    publish(note, encode(dict(row=out, digest=digest(out))))
    return out


def predict_all(frozen, replay=False):
    if LOCK.read_bytes() != encode(lock(frozen)):
        raise ValueError("Unsealed interaction decisions")
    rows = []
    with threadpool_limits(limits=1):
        for meta in jobs():
            query = data.read(meta, "query")
            for name in METHODS:
                rows.append(predict_one(meta, record(meta, name, frozen), query, replay))
    return b"".join(map(encode, rows))


def ratio_identity(x, cut):
    p, r = x.T
    if np.any(r <= 0.) or not np.isfinite(x).all():
        raise ValueError("Strictly positive finite denominator required")
    return int(np.count_nonzero((p/r > cut) != (p-cut*r > 0.)))


def witness(law, cut):
    # A half-space containing both extremes of a segment must contain its midpoint.
    x = np.array([[1.,1.], [-1.,-1.], [0.,0.]])
    value = x[:,0]*x[:,1] if law=="product" else np.sum(x*x,axis=1)
    return (value > cut).tolist()


def geometry(law, seed):
    sample = simulation.load(law, seed)
    expr = Expression(*sample.truth[0])
    cols = list(expr.indices)
    y = sample.train.y.astype(float)
    pi = float(y.mean())
    grad = y-pi
    hess = np.full(len(y), pi*(1.-pi)+.05/np.sqrt(len(y)))
    train, query = sample.train.X[:,cols], sample.test.X[:,cols]
    tol = tolerances(sample.train.X)

    def cut(v):
        return threshold(np.ascontiguousarray(v), grad, hess, 8, 6., 128)

    def expected(rule, v):
        _, at, _, q, jump = rule
        f = np.log(pi/(1.-pi)) + jump*((v>at)-q)
        return float(np.mean(np.logaddexp(0., f)-sample.test.p*f))

    def best(normals):
        rules = [cut(train@vec) for vec in normals]
        i = int(np.argmax([r[0] for r in rules]))
        return expected(rules[i], query@normals[i])

    formula = cut(dictionary.evaluate(expr, sample.train.X, tol))
    values = dictionary.evaluate(expr, sample.test.X, tol)
    angles = np.arange(128)*np.pi/128.
    row = dict(law=law, seed=seed, n=len(query), cut=float(formula[1]),
               formula=expected(formula,values), axis=best(np.eye(2)),
               linear_grid=best(np.column_stack((np.cos(angles), np.sin(angles)))))
    if law == "ros":
        t = row["cut"]
        row.update(oblique=expected((formula[0],0.,*formula[2:]),query[:,0]-t*query[:,1]),
                   mismatch=ratio_identity(query, t),
                   shift_mismatch=ratio_identity(sample.shift.X[:,cols], t))
        if row["mismatch"] or row["shift_mismatch"] or row["oblique"] != row["formula"]:
            raise ArithmeticError("Ratio / oblique mismatch")
    else:
        row["segment"] = witness(law, sample.thresholds[0])
        if row["segment"] != [True, True, False]:
            raise ArithmeticError("Invalid nonlinear witness")
    return row


def verify(replay=False):
    manifest = json.loads(MANIFEST.read_bytes())
    for path in (PLAN, LOCK, SYNTH, LEDGER):
        if manifest[path.name] != data.sha(path):
            raise ValueError("Interaction manifest changed")
    plan_data = json.loads(PLAN.read_bytes())
    decisions = json.loads(LOCK.read_bytes())
    items = decisions["records"]
    required = {(e["task"],e["fold"],name) for e in plan_data["jobs"]
                for name in plan_data["methods"]}
    expected = {(r["task"],r["fold"],r["method"]): digest(r) for r in items}
    expected_inputs = {(r["task"],r["fold"]): r.get("inputs", digest(r))
                       for r in plan_data["jobs"]}
    if any(r["inputs"] != expected_inputs.get((r["task"],r["fold"])) for r in items):
        raise ValueError("Invalid interaction input identity")
    if (len(items) != len(expected) or set(expected) != required
            or decisions["plan"] != data.sha(PLAN)):
        raise ValueError("Invalid interaction fit coverage")
    rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()]
    observed = {(r["task"],r["fold"],r["method"]): r["entry"] for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("Interaction prediction coverage")
    by_digest = {digest(r):r for r in items}
    for row in rows:
        fit = by_digest[row["entry"]]
        if (row["filename"] != f'pred/{fit["key"]}.npy' or
                any(row[k]!=fit[k] for k in ("family","status","cpu","wall"))):
            raise ValueError("Prediction metadata mismatch")
    cases = [json.loads(line) for line in SYNTH.read_bytes().splitlines()]
    if [(c["law"],c["seed"]) for c in cases] != [
            (law,seed) for law in plan_data["simulations"] for seed in plan_data["seeds"]]:
        raise ValueError("Inconsistent synthetic coverage")
    if replay and LEDGER.read_bytes() != predict_all(fixed(), replay=True):
        raise ValueError("Replay ledger mismatch")
    print(f"Verified {len(rows)} interaction predictions and {len(cases)} synthetic checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "lock", "predict", "verify"))
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.replay)
    elif args.action == "freeze":
        print(publish(PLAN, encode(plan())))
    elif args.action == "fit":
        frozen = fixed()
        rows = jobs()
        # Run costly wide tasks early. Relative method order is randomized inside each fold.
        rows.sort(key=lambda r:r["n"][0]*r["p"],reverse=True)
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=warm) as pool:
            progress = [pool.submit(train_fold,r,frozen) for r in rows]
            for i, done in enumerate(as_completed(progress),1):
                print(i, "of", len(rows), *done.result(), flush=True)
    elif args.action == "lock":
        print(publish(LOCK, encode(lock(fixed()))))
        publish(SYNTH, b"".join(encode(geometry(law,k)) for law in LAWS for k in SEEDS))
    else:
        blob = predict_all(fixed())
        publish(LEDGER,blob)
        print(publish(MANIFEST,encode({p.name:data.sha(p) for p in (PLAN,LOCK,SYNTH,LEDGER)})))
        verify()


if __name__ == "__main__":
    main()

