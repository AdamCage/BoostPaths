"""Blinded cohort-264 controls on the four repeated-unit tasks of panel D."""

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
from unittest.mock import patch
import zlib

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.cohort_paths import CohortBoost, CohortPath
from boostpaths.cohort_paths.calibration import calibrate, unit_weights
from boostpaths.crest_paths.model import clusters
from boostpaths.weave_paths import WeaveBoost, WeavePath

from . import adapters, data
from .factorial import arrays_hash
from .inventory import BASE, HERE, OUT, ROOT
from .trajectory import D_FILE, SEED, digest, encode, publish, rss

HOME = ROOT / "outputs/consolidation/c01/cohort_controls"
PLAN = OUT / "cohort_controls_plan.json"
LOCK = OUT / "cohort_controls_lock.json"
LEDGER = OUT / "cohort_controls_predictions.jsonl"
MANIFEST = OUT / "cohort_controls_manifest.json"

ROUNDS, PATIENCE = 64, 50
REPEATED = ("circor", "mice", "musk", "parkinson")
MODES = {"weave": (False, "none"), "balanced": (True, "none"),
         "row_local": (False, "local"), "cohort": (True, "local"), "global": (True, "global")}
LIBRARIES = {m+"_"+s: (m, s == "balanced") for m in adapters.RIVALS for s in ("row", "balanced")}
ARMS = tuple(MODES) + tuple(LIBRARIES)


def jobs():
    panel = json.loads(D_FILE.read_bytes())
    ids = {(m["task"], m["fold"]) for m in panel}
    if not ids or len(ids) != len(panel) or any(m["panel"] != "D" for m in panel):
        raise ValueError("Invalid D panel")
    active = {(m["task"], m["fold"]) for m in panel if not m["temporal"] and m["units"] != m["n"]}
    if active != {(t, i) for t in REPEATED for i in range(3)}:
        raise ValueError("Unexpected subject or temporal panel")
    return panel


def plan():
    files = json.loads((ROOT / "results/264/protocol.json").read_bytes())["files"]
    inputs = [ROOT / f for f in files if f.startswith("src/")]
    inputs += [D_FILE, Path(__file__), HERE / "data.py", HERE / "trajectory.py", HERE / "factorial.py",
               HERE / "COHORT_CONTROLS.md", ROOT / "env/regularization/uv.lock",
               HERE / "decision_rule.yaml", ROOT / "tests/test_consolidation_cohort_controls.py"]
    hashes = {p.relative_to(ROOT).as_posix(): data.sha(p) for p in inputs}
    for obj in (adapters.Encoder, adapters.native_data, adapters.library, adapters.raw,
                adapters.split_valid):
        hashes[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    roster = [dict(task=m["task"], fold=m["fold"], family=m["family"], inputs=digest(m),
                   repeated=m["task"] in REPEATED) for m in jobs()]
    versions = {k: version(k) for k in ("numpy", "numba", "scipy", "pandas", "scikit-learn",
                                       *adapters.RIVALS)}
    return dict(base=BASE, roles="D", seed=SEED, rounds=ROUNDS, patience=PATIENCE, settings=WeaveBoost.settings,
                library_grid=adapters.GRID, modes=MODES, libraries=LIBRARIES, arms=ARMS, jobs=roster,
                code=hashes, threads=1, python=platform.python_version(), versions=versions)


def check_plan():
    if PLAN.read_bytes() != encode(plan()):
        raise ValueError("Cohort plan changed")
    return data.sha(PLAN)


def weights(ids, balanced):
    return unit_weights(ids) if balanced else np.ones(len(ids))


def sizes(ids):
    counts = np.unique(ids, return_counts=True)[1]
    return dict(units=len(counts), smallest=int(counts.min()), largest=int(counts.max()))


def assign_groups(v, valid, seed):
    groups = clusters(v, valid["g"])
    fold = np.random.default_rng([seed, 260, 0]).permutation(groups.max()+1)[groups] % 2
    data.safe_roles([valid["u"][fold == i] for i in (0, 1)])
    return groups, fold


def singleton(meta, train, valid):
    """Check all non-subject tasks without creating external comparison rows."""
    seed = SEED + meta["fold"]
    enc = adapters.Encoder().fit(train["x"], meta["cats"])
    x = enc.transform(train["x"])
    stop, _ = adapters.split_valid(valid, seed)
    v = enc.transform(valid["x"][stop])
    z = valid["y"][stop]
    # Time IDs are split blocks, never persons.
    u = np.arange(len(x)) if meta["temporal"] else train["u"]
    vu = np.arange(len(v))+len(x) if meta["temporal"] else valid["u"][stop]
    if len(np.unique(u)) != len(u) or len(np.unique(vu)) != len(vu):
        raise ValueError("Not a singleton task")
    kwargs = dict(n_estimators=2, kappa=.45, random_state=seed)
    a = CohortPath(**kwargs).fit(x, train["y"], eval_set=(v, z), units=u, validation_units=vu)
    b = WeavePath(**kwargs).fit(x, train["y"], eval_set=(v, z))
    for k in ("rules_", "values_", "validation_curve_", "intercept_"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    np.testing.assert_array_equal(a.levels_[..., :14], b.levels_)
    np.testing.assert_array_equal(a.decision_function(v), b.decision_function(v))
    result = dict(temporal=meta["temporal"], train=len(x), stop=len(z), identical=True,
                  digest=arrays_hash(a.rules_, a.values_, a.validation_curve_))
    if meta["task"] in ("icu", "trans"):
        # Verify the full two-direction calibration on the two non-temporal
        # singleton tasks carried over from 264 as a second check.
        fit_args = dict(cats=meta["cats"], eval_set=(enc.transform(valid["x"]), valid["y"]),
                        entities=train["g"], validation_entities=valid["g"])
        params = dict(n_estimators=ROUNDS, patience=PATIENCE, random_state=seed)
        c = CohortBoost(**params).fit(x, train["y"], units=train["u"], validation_units=valid["u"],
                                      **fit_args)
        w = WeaveBoost(**params).fit(x, train["y"], **fit_args)
        compare(c, w, v)
        result["ensemble"] = True
    return result


def compare(c, w, v):
    for a, b in zip(c.estimators_, w.estimators_, strict=True):
        np.testing.assert_array_equal(a.rules_, b.rules_)
        np.testing.assert_array_equal(a.values_, b.values_)
        np.testing.assert_array_equal(a.levels_[..., :14], b.levels_)
        np.testing.assert_array_equal(a.intercept_, b.intercept_)
    np.testing.assert_array_equal(c.validation_fold_, w.validation_fold_)
    np.testing.assert_array_equal(c.slopes_, w.slopes_)
    np.testing.assert_array_equal(c.decision_function(v), w.decision_function(v))


def internal(arm, meta, train, valid, enc, rounds):
    seed = SEED + meta["fold"]
    x, v = enc.transform(train["x"]), enc.transform(valid["x"])
    params = dict(n_estimators=rounds, patience=PATIENCE, random_state=seed)
    options = dict(cats=meta["cats"], eval_set=(v, valid["y"]), entities=train["g"],
                   validation_entities=valid["g"])
    if arm == "reference":
        return WeaveBoost(**params).fit(x, train["y"], **options)
    balance, adjustment = MODES[arm]
    return CohortBoost(balance=balance, adjustment=adjustment, **params).fit(
        x, train["y"], units=train["u"], validation_units=valid["u"], **options)


def growth(model):
    levels = np.concatenate([m.levels_.reshape(-1, 19) for m in model.estimators_])
    active = levels[levels[:, 0] > 0]
    total = float(active[:, 17].sum())
    return dict(trees=model.n_estimators_, splits=int(active[:, 0].sum()),
                reduced=int(active[:, 16].sum()), factor_sum=float(active[:, 14].sum()),
                smallest=float(active[:, 15].min()) if len(active) else None,
                curvature=total, adjusted=float(active[:, 18].sum()),
                fraction=float(active[:, 18].sum()/total) if total else None,
                slopes=model.slopes_.tolist(), merge_error=model.merge_error_,
                retention=[[r["kept"] for r in side["paths"]] for side in model.calibration_])


def native_fit(name, x, y, w, v, z, s, cats, seed, rounds, j):
    """Keep the original C01 native grid and inject only the two weight vectors."""
    if name == "catboost":
        from catboost import CatBoostClassifier as learner, Pool
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier as learner
    elif name == "xgboost":
        from xgboost import XGBClassifier as learner
    else:
        raise ValueError(name)
    original = learner.fit

    def weighted(self, a, b, **kwargs):
        if name == "catboost":
            kwargs["eval_set"] = Pool(v, z, weight=s, cat_features=list(cats), thread_count=1)
        elif name == "lightgbm":
            kwargs.pop("eval_set")
            kwargs.update(eval_X=v, eval_y=z)
            kwargs["eval_sample_weight"] = [s]
        else:
            kwargs["sample_weight_eval_set"] = [s]
        return original(self, a, b, sample_weight=w, **kwargs)

    with patch.object(learner, "fit", weighted):
        model = adapters.library(name, x, y, v, z, cats, seed, rounds, PATIENCE, j)
    if name == "catboost":
        curve = model.get_evals_result()["validation"]["Logloss"]
        keep = model.tree_count_
    elif name == "lightgbm":
        curve = model.evals_result_["valid_0"]["binary_logloss"]
        keep = model.best_iteration_
    else:
        curve = model.evals_result()["validation_0"]["logloss"]
        keep = model.best_iteration+1
    out = adapters.raw(name, model, v)
    loss = float(np.average(np.logaddexp(0., (1.-2.*z)*out), weights=s))
    error = abs(loss-min(curve))
    if (not np.isfinite(curve).all() or not 1 <= keep <= len(curve) <= rounds
            or not error <= 2e-5):
        raise ArithmeticError(("Weighted early stopping mismatch", name, loss, min(curve), keep))
    return model, dict(kept=int(keep), evaluated=len(curve), loss=loss, error=error)


def library(arm, meta, train, valid, enc, rounds):
    name, balanced = LIBRARIES[arm]
    seed = SEED + meta["fold"]
    g, assign = assign_groups(enc.transform(valid["x"]), valid, seed)
    x = adapters.native_data(enc.transform(train["x"], True), name, enc.cats)
    y, u = train["y"], train["u"]
    z, vu = valid["y"], valid["u"]
    w = weights(u, balanced)
    logs, parts = [], []
    for side in (0, 1):
        stop = assign == side
        v, a = [adapters.native_data(enc.transform(valid["x"][rows], True), name, enc.cats)
                for rows in (stop, ~stop)]
        s, c = weights(vu[stop], balanced), weights(vu[~stop], balanced)
        paths, stats = zip(*(native_fit(name, x, y, w, v, z[stop], s, enc.cats, seed+j, rounds, j)
                             for j in range(len(adapters.GRID))))
        mu = float(np.average(np.mean([adapters.raw(name, p, x) for p in paths], axis=0), weights=w))
        raw = np.mean([adapters.raw(name, p, a) for p in paths], axis=0)
        b, scale, alpha, _ = calibrate((raw-mu)[:, None], np.zeros((len(raw), 3)),
                                        z[~stop], mu, g[~stop], c)
        if np.any(alpha):
            raise ArithmeticError("Unexpected table coefficient")
        offset, slope = float(mu+b-mu*scale[0]), float(scale[0])
        parts.append((paths, offset, slope))
        logs.append(dict(paths=stats, shift=offset, slope=slope, weight_hash=arrays_hash(w, s, c)))
    return parts, dict(trees=sum(p["kept"] for r in logs for p in r["paths"]), halves=logs)


def predict(model, x):
    name, enc, estimator = model
    if name in MODES:
        return estimator.decision_function(enc.transform(x))
    rival = LIBRARIES[name][0]
    design = adapters.native_data(enc.transform(x, True), rival, enc.cats)
    return np.mean([shift+slope*np.mean([adapters.raw(rival, p, design) for p in paths], axis=0)
                    for paths, shift, slope in estimator], axis=0)


def train_models(meta, train, valid, rounds=ROUNDS):
    seed = SEED + meta["fold"]
    data.safe_roles([train["u"], valid["u"]])
    data.safe_roles([train["g"], valid["g"]])
    uniform = all(np.all(unit_weights(s["u"]) == 1) for s in (train, valid))
    enc0 = adapters.Encoder().fit(train["x"], meta["cats"])
    v0 = enc0.transform(valid["x"])
    _, assign = assign_groups(v0, valid, seed)
    order = np.random.default_rng([seed, 264, *meta["task"].encode()]).permutation(ARMS)
    logs, payload, checks = {}, {}, {}
    reference = internal("reference", meta, train, valid, enc0, rounds)
    for i, method in enumerate(order):
        arm = str(method)
        t0, w0 = time.process_time(), time.perf_counter()
        enc = adapters.Encoder().fit(train["x"], meta["cats"])
        if arm in MODES:
            estimator = internal(arm, meta, train, valid, enc, rounds)
        else:
            estimator, report = library(arm, meta, train, valid, enc, rounds)
        cpu, wall = time.process_time()-t0, time.perf_counter()-w0
        if arm in MODES:
            if arm == "weave":
                compare(estimator, reference, v0)
            np.testing.assert_array_equal(estimator.validation_fold_, assign)
            report = growth(estimator)
        model = (arm, enc, estimator)
        scores = predict(model, valid["x"])
        if not np.isfinite(scores).all():
            raise ArithmeticError("Nonfinite validation predictions")
        blob = zlib.compress(pickle.dumps(model, protocol=5), 1)
        np.testing.assert_array_equal(predict(pickle.loads(zlib.decompress(blob)), valid["x"]), scores)
        checks[arm] = arrays_hash(scores)
        payload[arm] = np.frombuffer(blob, np.uint8)
        logs[arm] = dict(method=arm, status="ok", cpu=cpu, wall=wall, position=i,
                         model_sha256=sha256(blob).hexdigest(), valid=checks[arm], **report)
    if uniform:
        require_equal(checks)
    note = dict(uniform=uniform, train=sizes(train["u"]), valid=sizes(valid["u"]),
                validation_hash=arrays_hash(assign), replica=True, models=logs, peak_rss_mib=rss())
    return note, payload


def require_equal(hashes):
    for a, b in [("balanced", "weave"), ("cohort", "row_local"),
                 *((m+"_row", m+"_balanced") for m in adapters.RIVALS)]:
        if hashes[a] != hashes[b]:
            raise ArithmeticError(("Unit weights should equal row weights", a, b))


def path_for(meta, frozen):
    return HOME / "fit" / (digest([meta, frozen]) + ".npz")


def record(meta, frozen):
    path = path_for(meta, frozen)
    with np.load(path, allow_pickle=False) as archive:
        row = json.loads(archive["info"].tobytes())
        if row["repeated"]:
            if set(row["models"]) != set(ARMS):
                raise ValueError("Incomplete cohort comparison")
            for arm in ARMS:
                if row["models"][arm]["model_sha256"] != sha256(archive[arm].tobytes()).hexdigest():
                    raise ValueError("Cohort model mismatch")
        elif not row["identity"]["identical"]:
            raise ValueError("Missing identity test")
    if (row["plan"] != frozen or row["inputs"] != digest(meta) or row["task"] != meta["task"]
            or row["fold"] != meta["fold"] or row["family"] != meta["family"]
            or row["repeated"] != (meta["task"] in REPEATED)):
        raise ValueError("Wrong cohort cache")
    return dict(row, sha256=data.sha(path))


def train_fold(meta, frozen):
    if meta["panel"] != "D":
        raise ValueError("Panel D only")
    path = path_for(meta, frozen)
    if not path.exists():
        train, valid = data.read(meta, "train"), data.read(meta, "valid")
        times = (train["time"], valid["time"]) if meta["temporal"] else None
        data.safe_roles([train["g"], valid["g"]], times)
        active = meta["task"] in REPEATED
        with threadpool_limits(limits=1):
            t0 = time.process_time()
            if active:
                result, models = train_models(meta, train, valid)
            else:
                result, models = dict(identity=singleton(meta, train, valid)), {}
            elapsed = time.process_time()-t0
        info = dict(plan=frozen, task=meta["task"], family=meta["family"], fold=meta["fold"],
                    repeated=active, inputs=digest(meta), full_cpu=elapsed, **result)
        stream = io.BytesIO()
        np.savez(stream, info=np.frombuffer(encode(info), np.uint8), **models)
        publish(path, stream.getvalue())
    record(meta, frozen)
    return meta["task"], meta["fold"]


def warm():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(144, 5))
    y = (x[:, 0] > 0.).astype(int)
    ids = np.repeat(np.arange(72), 2)
    a, b = [dict(x=x[s], y=y[s], u=ids[s], g=ids[s]) for s in (slice(96), slice(96, 144))]
    meta = dict(task="fixture", fold=0, cats=[])
    with threadpool_limits(limits=1):
        train_models(meta, a, b, rounds=2)


def lock(frozen):
    return dict(plan=frozen, records=[record(m, frozen) for m in jobs()])


def predict_fold(meta, query, frozen, ref, replay=False):
    if "y" in query:
        raise PermissionError("Test labels forbidden")
    path = path_for(meta, frozen)
    if ref["sha256"] != data.sha(path):
        raise ValueError("Unsealed cohort model")
    hashes = {}
    with np.load(path, allow_pickle=False) as archive:
        for arm in ARMS:
            source = ref["models"][arm]
            blob = archive[arm].tobytes()
            if sha256(blob).hexdigest() != source["model_sha256"]:
                raise ValueError("Cohort payload changed")
            # Trusted local artifacts only, after both hash checks.
            model = pickle.loads(zlib.decompress(blob))
            t0 = time.perf_counter()
            f = predict(model, query["x"])
            elapsed = time.perf_counter()-t0
            if (f.shape != (meta["n"][2],) or f.dtype != np.float64 or
                    not np.isfinite(f).all()):
                raise ValueError("Invalid cohort logits")
            stream = io.BytesIO()
            np.save(stream, f, allow_pickle=False)
            file = HOME / "pred" / path.stem / (arm+".npy")
            hashes[arm] = sha256(stream.getvalue()).hexdigest()
            if replay:
                if stream.getvalue() != file.read_bytes():
                    raise ValueError("Changed cohort prediction")
            else:
                publish(file, stream.getvalue())
            expected = dict(task=meta["task"], fold=meta["fold"], family=meta["family"],
                            method=arm, filename=file.relative_to(HOME).as_posix(),
                            status=source["status"], entry=ref["sha256"], cpu=source["cpu"],
                            wall=source["wall"], sha256=hashes[arm])
            note = file.with_suffix(".json")
            if not note.exists() and not replay:
                timings = []
                for i in range(32):
                    j = i % len(f)
                    start = time.perf_counter_ns()
                    one = predict(model, query["x"][j:j+1])
                    if i:
                        timings.append((time.perf_counter_ns()-start)/1e6)
                    tol = 2.e-6 if arm.startswith("xgboost") else 1.e-9
                    np.testing.assert_allclose(one, f[j:j+1], atol=tol, rtol=0.)
                row = dict(expected, batch_s=elapsed, p50=float(np.median(timings)),
                           p95=float(np.percentile(timings, 95)), rss=max(rss(), ref["peak_rss_mib"]))
                publish(note, encode(dict(row=row, digest=digest(row))))
            cached = json.loads(note.read_bytes())
            row = cached["row"]
            if cached["digest"] != digest(row) or any(row[k] != v for k, v in expected.items()):
                raise ValueError("Invalid cohort receipt")
            yield row
    if ref["uniform"]:
        require_equal(hashes)


def predict_all(frozen, replay=False):
    fixed = lock(frozen)
    if LOCK.read_bytes() != encode(fixed):
        raise ValueError("All cohort fits must be sealed before query")
    ledger = []
    with threadpool_limits(limits=1):
        for meta, ref in zip(jobs(), fixed["records"], strict=True):
            if ref["repeated"]:
                ledger.extend(predict_fold(meta, data.read(meta, "query"), frozen, ref, replay))
    return b"".join(map(encode, ledger))


def verify(replay=False):
    manifest = json.loads(MANIFEST.read_bytes())
    for path in (PLAN, LOCK, LEDGER):
        if manifest[path.name] != data.sha(path):
            raise ValueError("Cohort manifest mismatch")
    frozen = data.sha(PLAN)
    sealed = json.loads(LOCK.read_bytes())
    plan_data = json.loads(PLAN.read_bytes())
    if sealed["plan"] != frozen:
        raise ValueError("Unregistered fit")
    expected = {}
    for job, ref in zip(plan_data["jobs"], sealed["records"], strict=True):
        if any(ref[k] != v for k, v in job.items()) or ref["plan"] != frozen:
            raise ValueError("Missing cohort job")
        if ref["repeated"]:
            if not ref["replica"] or set(ref["models"]) != set(plan_data["arms"]):
                raise ValueError("Incomplete cohort fit")
            for a in plan_data["arms"]:
                expected[ref["task"], ref["fold"], a] = ref["sha256"]
        elif not ref["identity"]["identical"]:
            raise ValueError("No singleton verification")
    rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()]
    observed = {(r["task"], r["fold"], r["method"]): r["entry"] for r in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("Missing or repeated cohort prediction")
    if replay and LEDGER.read_bytes() != predict_all(check_plan(), replay=True):
        raise ValueError("Cohort replay mismatch")
    print("Verified", len(rows), "cohort predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.replay)
    elif args.action == "freeze":
        print(publish(PLAN, encode(plan())))
    else:
        frozen = check_plan()
        roster = sorted(jobs(), key=lambda m: (m["task"] not in REPEATED, -m["p"]*m["n"][0]))
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=warm) as pool:
            futures = [pool.submit(train_fold, meta, frozen) for meta in roster]
            for i, task in enumerate(as_completed(futures), 1):
                print(i, "of", len(futures), *task.result(), flush=True)
        print(publish(LOCK, encode(lock(check_plan()))))
        publish(LEDGER, predict_all(check_plan()))
        print(publish(MANIFEST, encode({p.name: data.sha(p) for p in (PLAN, LOCK, LEDGER)})))
        verify()


if __name__ == "__main__":
    main()
