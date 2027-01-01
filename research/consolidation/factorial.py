"""Study 266. Preregistered 261/262 factorial, with no access to the scorer.

Run with python -m research.consolidation.factorial. Only the prediction step
opens features of the external fold. Models and row-level logits stay local.
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from hashlib import sha256
import inspect
import io
import json
import math
from pathlib import Path
import pickle
import platform
import tempfile
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.canopy_paths.model import _encode
from boostpaths.crest_paths.model import clusters
from boostpaths.direction_kernel import njit
from boostpaths.strand_paths.trees import EntityMap
from boostpaths.weave_paths import WeaveBoost

from . import adapters
from .data import read, safe_roles, sha
from .inventory import OUT, ROOT, HERE

HOME = ROOT / "outputs/consolidation/c01/factorial"
D_FILE = OUT / "D.json"
PLAN = OUT / "factorial_plan.json"
LOCK = OUT / "factorial_lock.json"
LEDGER = OUT / "factorial_predictions.jsonl"
MANIFEST = OUT / "factorial_manifest.json"
SEED, ROUNDS, PATIENCE = 266011, 256, 50

# The last two fields are the policy sent to 262, and the historical identity.
ARMS = {
    "A": (False, 0., "tree", "261/tree"),
    "B": (True, 0., "tree", "262/defer without tables"),
    "C": (False, .45, "tree", "262/shrink without tables"),
    "D": (False, 0., "strand", "261/strand"),
    "E": (True, .45, "tree", "262/bare"),
    "F": (True, 0., "strand", "262/defer"),
    "G": (False, .45, "strand", "262/shrink"),
    "H": (True, .45, "strand", "262/weave"),
}
CONTROLS = ("A_nodes", "B_nodes", "A_cpu", "B_cpu")
EXPECTED = tuple(ARMS) + CONTROLS
FACTORS = ("defer", "shrink", "tables")


def budget(meta):
    n, p = meta["n"][0], meta["p"]
    return math.ceil(12 + .0015*n + .000115*n*p + .07*p)


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def save(path, blob):
    """Atomic and immutable publication on the local filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(blob)
    tmp = Path(f.name)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != blob:
                raise ValueError(f"Frozen artifact changed: {path.name}")
    finally:
        tmp.unlink()
    return sha256(blob).hexdigest()


def arrays_hash(*arrays):
    h = sha256()
    for a in arrays:
        b = np.ascontiguousarray(a)
        h.update(encode([b.shape, b.dtype.str]))
        h.update(b.view("u1"))
    return h.hexdigest()


def plan():
    import numba
    import scipy
    import sklearn
    historical = json.loads((ROOT / "results/262/protocol.json").read_bytes())["files"]
    inputs = [ROOT / f for f in historical if f.startswith("src/")]
    inputs += [D_FILE, Path(__file__), HERE / "data.py", HERE / "panels.json",
               HERE / "decision_rule.yaml", ROOT / "env/regularization/uv.lock",
               HERE / "FACTORIAL.md"]
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs}
    for obj in (adapters.Encoder, adapters.forward_family, adapters.split_valid):
        code[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    rows = json.loads(D_FILE.read_bytes())
    ids = [(r["task"], r["fold"]) for r in rows]
    if len(set(ids)) != len(rows) or not ids or any(r["panel"] != "D" for r in rows):
        raise ValueError("Invalid D panel")
    return dict(code=code, arms=ARMS, controls=CONTROLS, seed=SEED, rounds=ROUNDS,
                patience=PATIENCE, settings=WeaveBoost.settings, min_leaf=3,
                feature_fraction=.8, strength=.2,
                environment=[platform.python_version(), np.__version__, numba.__version__,
                             scipy.__version__, sklearn.__version__],
                jobs=[dict(task=r["task"], fold=r["fold"], cpu_budget=budget(r),
                           input=sha256(encode(r)).hexdigest()) for r in rows])


def require_plan():
    if PLAN.read_bytes() != encode(plan()):
        raise ValueError("Factorial configuration, implementation or inputs changed")
    return sha(PLAN)


def paths_hash(raw):
    """Hash decisions *before* household/table calibration, including the full validation traces."""
    h = sha256()
    for side in raw:
        for path in side:
            h.update(arrays_hash(path.rules_, path.values_, path.levels_, path.parents_,
                                 path.validation_curve_, path.encoder_.fold_, *path.thresholds_).encode())
    return h.hexdigest()


@njit(cache=True)
def _traverse(bins, rules, levels, minimum, defer):
    """Reconstruct eligible waits from retained heaps and count training visits.

    The first possible matching split after a parent creates its children is
    unambiguous: neither rows nor derivatives of that node change while waiting.
    Validate counts against the two independent counters in the historical kernel.
    """
    splits = deferred = resumed = branches = visits = unique = total_depth = deepest = 0
    n = len(bins)
    limit = rules.shape[1]
    d = levels.shape[1]
    for t in range(len(rules)):
        layer = np.full(limit, -1, np.int64)
        born = np.zeros(limit, np.int64)
        seen = np.zeros(limit, np.int64)
        again = np.zeros(limit, np.bool_)
        check = np.zeros((d, 3), np.int64)
        for k in range(limit):
            col, cut = rules[t, k, 0], rules[t, k, 1]
            if k > 0:
                born[k] = layer[(k-1)//2]+1
            if col < 0:
                continue
            for j in range(born[k], d):
                if (levels[t, j, 0] > 0 and levels[t, j, 1] == col and levels[t, j, 2] == cut):
                    layer[k] = j
                    check[j, 0] += 1
                    break
            if layer[k] < 0:
                raise ValueError("No matching historical level")
            splits += 1
            if layer[k] > born[k]:
                again[k] = True
                resumed += 1
                check[layer[k], 2] += 1
        for row in range(n):
            k = 0
            depth = 0
            hit = 0
            while k < limit:
                seen[k] += 1
                col = rules[t, k, 0]
                if col < 0:
                    break
                if again[k]:
                    hit = 1
                    visits += 1
                k = 2*k + 1 + int(bins[row, col] > rules[t, k, 1])
                depth += 1
            unique += hit
            total_depth += depth
            deepest = max(deepest, depth)
        if defer:
            for k in range(limit):
                if seen[k] < 2*minimum:
                    continue
                end = layer[k] if layer[k] >= 0 else d-1
                if end > born[k]:
                    branches += 1
                for j in range(born[k], end):
                    deferred += 1
                    check[j, 1] += 1
        for j in range(d):
            if (check[j, 0] != levels[t, j, 0] or check[j, 1] != levels[t, j, 12]
                    or check[j, 2] != levels[t, j, 13]):
                raise ValueError("Deferral accounting disagrees with 262")
    return splits, deferred, branches, resumed, visits, unique, total_depth, deepest


def geometry(model, x, y, cats, group):
    # Rebuild the OOF codes, not the deployment codes. The two intentionally
    # differ for high-cardinality fields in the implementation of 261 and 262.
    g = clusters(x, group)
    rows = []
    for path in model.estimators_:
        mapper = EntityMap()
        a = mapper.fit_transform(x, y.astype(float), cats, g, int(path.random_state))
        if not np.array_equal(mapper.fold_, path.encoder_.fold_):
            raise ValueError("Different training coding")
        bins = _encode(a, path.thresholds_)
        record = _traverse(bins, path.rules_, path.levels_, path.min_leaf, path.defer)
        rows.append(dict(zip(("splits", "wait_events", "wait_nodes", "resumed", "resumed_visits",
                              "hit_row_trees", "depth_sum", "max_depth"), map(int, record), strict=True),
                         trees=path.n_estimators_, capacity=path.max_depth, kappa=path.kappa))
    summary = {k:sum(r[k] for r in rows) for k in rows[0] if k not in ("kappa", "max_depth", "capacity")}
    denom = len(x)*summary["trees"]
    summary.update(nodes=2*summary["splits"]+summary["trees"], max_depth=max(r["max_depth"] for r in rows),
                   resumed_share=summary["resumed"]/summary["wait_nodes"] if summary["wait_nodes"] else None,
                   row_mass=summary["hit_row_trees"]/denom, row_depth=summary["depth_sum"]/denom,
                   paths=rows)
    return summary


def _prefix(path, target):
    """Nearest whole prefix, ties favor fewer steps. No look at calibration observations."""
    cumulative = np.cumsum(path.levels_[..., 0].sum(axis=1)*2 + 1, dtype=np.int64)
    k = int(np.argmin(np.abs(cumulative - target))) + 1
    out = copy(path)
    for attr in ("rules_", "levels_", "values_"):
        setattr(out, attr, getattr(path, attr)[:k])
    out.n_estimators_ = k
    # energy_ is an endpoint trace. Calibration derives energy from levels_
    # and prediction only needs the predicates, thresholds and values.
    out.energy_ = np.full(len(path.energy_), (2*path.tau_)**2)
    for r in out.levels_.reshape(-1, 14):
        if r[0]:
            out.energy_[out.parents_[int(r[1]), 0]] += r[7]
    return out


def matching(left, right):
    matched = [[], []]
    for sides in zip(left, right, strict=True):
        pair = [[], []]
        for paths in zip(*sides, strict=True):
            cap = min(int(p.levels_[..., 0].sum()*2) + p.n_estimators_ for p in paths)
            for i, p in enumerate(paths):
                pair[i].append(_prefix(p, cap))
        for i in range(2):
            matched[i].append(pair[i])
    return matched


def fit_arm(meta, train, val, seed, arm, rounds, patience, prefixes=None, both=False):
    """Call the historical family. Intercept raw trajectories only inside this process."""
    defer, kappa, policy, _ = ARMS[arm]
    model = WeaveBoost(n_estimators=rounds, patience=patience, random_state=seed,
                       defer=defer, kappa=kappa, policy=policy)
    enc = adapters.Encoder().fit(train["x"], meta["cats"])
    x, v = enc.transform(train["x"]), enc.transform(val["x"])
    y, z, g, h = train["y"], val["y"], train["g"], val["g"]
    cats = enc.cats
    raw = []
    original = WeaveBoost._trees

    def record(self, *args):
        new = original(self, *args) if prefixes is None else prefixes[len(raw)]
        raw.append(new)
        return new

    policies = ("strand", "tree") if both else (policy,)
    # Processes are single threaded, never run multiple fits concurrently in one interpreter.
    with patch.object(WeaveBoost, "_trees", record):
        if meta["temporal"]:
            family = adapters.forward_family(model, x, y, cats, g, v, z, h, val["time"], policies)
        else:
            family = model.fit_family(x, y, eval_set=(v,z), cats=cats, entities=g,
                                      validation_entities=h, policies=policies)
    if len(raw) != (1 if meta["temporal"] else 2):
        raise ArithmeticError("Wrong number of stopping/calibration directions")
    return enc, family[policy], raw, family


def fit_fold(meta, train, val, rounds=ROUNDS, patience=PATIENCE, *, store=None):
    if meta["panel"] != "D":
        raise ValueError("D only")
    safe_roles([train["g"], val["g"]], [train["time"], val["time"]] if meta["temporal"] else None)
    seed = SEED + meta["fold"]
    pairs = {}
    diagnostics, before, order = {}, {}, []
    cpu_budget = budget(meta)
    models, results = {}, {}
    sequence = np.random.default_rng([seed, 262, *meta["task"].encode()]).permutation(list(ARMS))
    x = adapters.Encoder().fit(train["x"], meta["cats"]).transform(train["x"])
    with threadpool_limits(limits=1):
        for name in list(map(str, sequence))+list(CONTROLS[:2]):
            arm = name[0]
            args = (meta, train, val, seed, arm, rounds, patience)
            cpu0, wall0 = time.process_time(), time.perf_counter()
            if name == "A_nodes":
                truncated = matching(pairs["A"], pairs["B"])
                matched_cpu = time.process_time()-cpu0
                matched_wall = time.perf_counter()-wall0
            enc, model, raw, _ = fit_arm(*args, prefixes=None if name in ARMS else truncated[arm=="B"])
            cpu, wall = time.process_time()-cpu0, time.perf_counter()-wall0
            diagnostic_start = time.process_time()
            order.append(name)
            if name in ("A","B"):
                pairs[name] = raw
            origin = paths_hash(raw)
            if name in ARMS:
                key = ARMS[name][:2]
                if origin != before.setdefault(key, origin):
                    raise ArithmeticError("Trees changed when altering table policy")
            if origin not in diagnostics:
                diagnostics[origin] = geometry(model, x, train["y"], () if meta["temporal"] else meta["cats"],
                                               train["g"])
            traces = model.calibration_
            if name in CONTROLS:
                # The node control requires both standalone original fits.
                cpu += results["A"]["cpu"] + results["B"]["cpu"]
                wall += results["A"]["wall"] + results["B"]["wall"]
                if name == "B_nodes":
                    cpu += matched_cpu
                    wall += matched_wall
            entry = dict(task=meta["task"], fold=meta["fold"], family=meta["family"], method=name,
                         cpu=cpu, wall=wall, position=len(order), seed=seed, status="ok", cpu_budget=cpu_budget,
                         prefix_sha256=origin, policy=model.policy, growth=diagnostics[origin],
                         coefficients=model.slopes_.tolist(), validation=arrays_hash(model.validation_fold_),
                         calibration=[dict(stop=t["stop"], calibrate=t["calibrate"],
                                           estimates=t["fits"][model.policy],
                                           kept=[p["kept"] for p in t["paths"]]) for t in traces])
            if store is not None:
                entry["model_sha256"] = store(name, enc, model)
            else:
                models[name] = (enc, model)
            entry["diagnostic_cpu"] = time.process_time()-diagnostic_start
            results[name] = entry
        for k in "AB":
            tag = k+"_cpu"
            entry = dict(results[k], method=tag, reused=k)
            if entry["cpu"] > cpu_budget:
                y = train["y"]
                cpu0 = time.process_time()
                f = float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
                entry.update(status="over_budget", fallback=f, fallback_cpu=time.process_time()-cpu0)
                entry["cpu"] += entry["fallback_cpu"]
            results[tag] = entry
    if tuple(sorted(results)) != tuple(sorted(EXPECTED)):
        raise ValueError("Incomplete factorial")
    return results, models


def _label(meta):
    return f"{meta['task']}-{meta['fold']}"


def _folder(meta):
    return HOME/"models"/_label(meta)


def _require_rows(rows, meta):
    if (tuple(sorted(rows)) != tuple(sorted(EXPECTED))
            or any(r["method"] != k or _label(r) != _label(meta) for k,r in rows.items())):
        raise ValueError("Missing or unexpected factorial cell")
    if len({r["validation"] for r in rows.values()}) != 1:
        raise ValueError("Validation roles changed across factorial cells")
    if len({tuple(r["growth"]["paths"][i]["capacity"] for i in range(6))
            for r in rows.values()}) != 1:
        raise ValueError("Unequal configured depth")
    for a,b in (("A","D"),("B","F"),("C","G"),("E","H")):
        if rows[a]["prefix_sha256"] != rows[b]["prefix_sha256"]:
            raise ValueError("Mismatch before table calibration")
    for k,j in rows.items():
        fallback = k.endswith("_cpu") and j["cpu"] > j["cpu_budget"]
        if j["status"] != ("over_budget" if fallback else "ok"):
            raise ValueError("Invalid budget status")


def checked(meta, verify_models=True):
    path = _folder(meta)/"fit.json"
    d = json.loads(path.read_bytes())
    if d["plan"] != sha(PLAN) or d["input"] != sha256(encode(meta)).hexdigest():
        raise ValueError("Input or plan mismatch")
    rows = d["rows"]
    _require_rows(rows, meta)
    if verify_models:
        for k,r in rows.items():
            if k.endswith("_cpu"):
                if r["model_sha256"] != rows[k[0]]["model_sha256"]:
                    raise ValueError("Invalid CPU reference")
            elif sha(path.parent/(k+".pkl.z")) != r["model_sha256"]:
                raise ValueError("Model cache mismatch")
    return d


def _fit(meta):
    import zlib
    folder = _folder(meta)
    path = folder/"fit.json"
    if path.exists():
        checked(meta)
        return _label(meta), "verified"
    if LOCK.exists():
        raise ValueError("Cannot create new fits after lock")
    train, val = read(meta,"train"), read(meta,"valid")
    # Unfinished files are only reused by exact byte comparison. All cold startup
    # effects are handled separately in the worker initializer.
    def store(name, enc, model):
        blob = zlib.compress(pickle.dumps((enc, model), protocol=5), 1)
        return save(folder/(name+".pkl.z"), blob)

    rows, _ = fit_fold(meta, train, val, store=store)
    _require_rows(rows, meta)
    save(path, encode(dict(plan=sha(PLAN), input=sha256(encode(meta)).hexdigest(), rows=rows)))
    return _label(meta), "fit"


def lock(rows):
    current = require_plan()
    checks = {}
    for meta in rows:
        checked(meta)
        checks[_label(meta)] = sha(_folder(meta)/"fit.json")
    if set(checks) != {_label(r) for r in json.loads(D_FILE.read_bytes())}:
        raise ValueError("Incomplete panel")
    return save(LOCK, encode(dict(plan=current, fits=checks)))


def _predict(meta):
    import zlib
    fixed = json.loads(LOCK.read_bytes())
    folder = _folder(meta)
    if fixed["plan"] != sha(PLAN) or fixed["fits"][_label(meta)] != sha(folder/"fit.json"):
        raise ValueError("Cannot predict with changed decisions")
    rows = checked(meta, verify_models=False)["rows"]
    query = read(meta,"query")
    if "y" in query or len(query["x"]) != meta["n"][2]:
        raise PermissionError("Expected unlabelled query only")
    for k,r in rows.items():
        if k.endswith("_cpu"):
            continue
        blob = (folder/(k+".pkl.z")).read_bytes()
        if sha256(blob).hexdigest() != r["model_sha256"]:
            raise ValueError("Model cache mismatch")
        # Only locally produced models covered by the complete lock are loaded.
        enc, model = pickle.loads(zlib.decompress(blob))
        raw = model.decision_function(enc.transform(query["x"]))
        _persist(meta, k, raw, r)
    for k in ("A","B"):
        r = rows[k+"_cpu"]
        if r["status"] == "ok":
            r.update(filename=rows[k]["filename"], sha256=rows[k]["sha256"])
        else:
            _persist(meta, k+"_cpu", np.full(len(query["x"]), r["fallback"]), r)
    return list(rows.values())


def _persist(meta, key, raw, row):
    x = np.asarray(raw, dtype="<f8")
    if x.shape != (meta["n"][2],) or not np.isfinite(x).all():
        raise ArithmeticError("Invalid predictions")
    buf = io.BytesIO()
    np.save(buf, x, allow_pickle=False)
    filename = f"predictions/{_label(meta)}/{key}.npy"
    row.update(filename=filename, sha256=save(HOME/filename, buf.getvalue()))


def verify(files=True):
    """Check all declared cells and numerical output hashes, no training or labels."""
    require_plan()
    m = json.loads(MANIFEST.read_bytes())
    fixed = json.loads(LOCK.read_bytes())
    if (m != dict(plan=sha(PLAN), lock=sha(LOCK), ledger=sha(LEDGER))
            or fixed["plan"] != sha(PLAN)):
        raise ValueError("Manifest mismatch")
    source = {_label(r):r for r in json.loads(D_FILE.read_bytes())}
    by_fold = {k:{} for k in source}
    for line in LEDGER.read_bytes().splitlines():
        r = json.loads(line)
        key = _label(r)
        if key not in by_fold or r["method"] in by_fold[key]:
            raise ValueError("Unexpected or duplicate entry")
        by_fold[key][r["method"]] = r
        name = r["method"]
        if name.endswith("_cpu") and r["status"] == "ok":
            name = name[0]
        if r["filename"] != f"predictions/{key}/{name}.npy":
            raise ValueError("Unexpected path")
        if files and sha(HOME/r["filename"]) != r["sha256"]:
            raise ValueError("Prediction cache mismatch")
    if set(fixed["fits"]) != set(source):
        raise ValueError("Missing locked fold")
    for key,rows in by_fold.items():
        _require_rows(rows, source[key])
        payload = dict(plan=m["plan"], input=sha256(encode(source[key])).hexdigest(),
                       rows={k:{k2:v for k2,v in r.items() if k2 not in ("filename","sha256")}
                             for k,r in rows.items()})
        if sha256(encode(payload)).hexdigest() != fixed["fits"][key]:
            raise ValueError("Validation log changed")
    return len(source)*len(EXPECTED)


def contrasts(values):
    """One loss per cell, already averaged within a primary-source family.

    Orthogonal, equally weighted differences of order 1, 2 and 3. No division
    by a factor-of-two interaction normalization after differencing.
    """
    if set(values) != set(EXPECTED) or not np.isfinite(list(values.values())).all():
        raise ValueError("One finite loss per planned treatment is required")
    result = {}
    for mask in range(1,8):
        which = [i for i in range(3) if (mask>>i)&1]
        effect = 0.
        for k,(defer,kappa,policy,_) in ARMS.items():
            x = [defer, kappa > 0, policy=="strand"]
            effect += values[k]*math.prod(1 if x[i] else -1 for i in which)
        result["*".join(FACTORS[i] for i in which)] = effect/(2**(3-len(which)))
    for a,b in (("A","B"),("A_nodes","B_nodes"),("A_cpu","B_cpu")):
        result[b+"-"+a] = values[b]-values[a]
    return result


def _warm():
    from .pilot import fixture
    meta, train, val, _ = fixture()
    meta.update(panel="D", p=7, n=[200,88,24], family="fixture")
    fit_fold(meta, train, val, rounds=2, patience=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "run", "fit", "lock", "predict",
                                         "verify", "audit", "smoke", "pilot"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--task", help="Single task for partial fit or label-blind pilot")
    parser.add_argument("--rounds", type=int, default=8, help="Pilot only")
    args = parser.parse_args()
    if args.step == "smoke":
        _warm()
        print("12 treatments on a local fixture, no benchmark score")
        return
    if args.step == "freeze":
        print(PLAN, save(PLAN, encode(plan())))
        return
    rows = json.loads(D_FILE.read_bytes())
    if args.task:
        if args.step not in ("fit", "pilot"):
            raise ValueError("Cannot restrict lock, predict, run or verification to a subset")
        rows = [r for r in rows if r["task"] == args.task]
        if not rows:
            raise ValueError("Task absent from D")
    if args.step == "pilot":
        _warm()
        for meta in rows:
            if meta["fold"] or (not args.task and meta["task"] not in ("banknote","campaign","gas")):
                continue
            tick = time.process_time()
            items,_ = fit_fold(meta, read(meta,"train"), read(meta,"valid"),
                               rounds=args.rounds, patience=PATIENCE)
            print(meta["task"], time.process_time()-tick, {k:v["cpu"] for k,v in items.items()},
                  flush=True)
        return
    require_plan()
    if args.step in ("fit","run"):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_warm) as executor:
            # Start the largest dictionary problems first. Individual treatment
            # order inside the fold is randomized independently of machine load.
            order = sorted(rows, key=lambda r: r["p"]**2*r["n"][0], reverse=True)
            for future in as_completed([executor.submit(_fit, r) for r in order]):
                print(*future.result(), flush=True)
    if args.step in ("lock","run"):
        print("locked", lock(rows), flush=True)
    if args.step in ("predict","run"):
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            receipts = [v for group in executor.map(_predict, rows) for v in group]
        require_plan()
        save(LEDGER, b"".join(encode(r) for r in receipts))
        save(MANIFEST, encode(dict(plan=sha(PLAN), lock=sha(LOCK), ledger=sha(LEDGER))))
    if args.step in ("predict","run","verify","audit"):
        print("verified", verify(files=args.step!="audit"))


if __name__ == "__main__":
    main()
