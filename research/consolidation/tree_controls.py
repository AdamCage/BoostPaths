"""Blinded 243/245, 248 and 252 controls on numerical D. See TREE_CONTROLS.md."""

from __future__ import annotations

import os
if __name__ in {"__main__", "__mp_main__"}:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import platform
import time
from unittest.mock import patch

import numba
import numpy as np
import scipy
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.angle_paths.model import AnglePath
from boostpaths.canopy_paths.model import CanopyBoost, _encode
from boostpaths.cycle_paths.model import CycleBoost
from boostpaths.pooled_paths import model as pooled
from . import adapters, data, leaves
from .inventory import BASE, HERE, OUT, ROOT
from .trajectory import D_FILE, SEED, digest, encode, jobs, publish, rss

HOME = ROOT / "outputs/consolidation/c01/tree_controls"
PLAN = OUT / "tree_controls_plan.json"
LOCK = OUT / "tree_controls_lock.json"
LEDGER = OUT / "tree_controls_predictions.jsonl"
MANIFEST = OUT / "tree_controls_manifest.json"

PROFILE = dict(leaves.PARAMS, n_estimators=64)
MODES = {
    "axis243": (CanopyBoost, dict(mode="axis")),
    "jump245": (AnglePath, dict(mode="jump")),
    "shared248": (pooled.PooledBoost, dict(mode="shared", coupling=0., exception=0., logit_l2=0.)),
    "local248": (pooled.PooledBoost, dict(mode="axis", coupling=0., exception=0., logit_l2=0.)),
    "free252": (CycleBoost, dict(mode="axis", logit_l2=0.)),
    "prior252": (CycleBoost, dict(mode="axis", logit_l2=.05)),
}
PAIR = ("shared248", "local248")
ARMS = tuple(MODES) + tuple(f"{a}_{b}" for b in ("nodes", "cpu") for a in PAIR) + ("prior_fixed",)
SUFFIXES = ("raw", "cal")
REPEAT_CPU = .5
MAX_REPEATS = 128


def plan():
    root = ROOT / "src/boostpaths"
    files = [D_FILE, Path(__file__), HERE / "leaves.py", HERE / "trajectory.py", HERE / "data.py",
             HERE / "TREE_CONTROLS.md", HERE / "decision_rule.yaml", ROOT / "env/regularization/uv.lock",
             ROOT / "tests/test_consolidation_tree_controls.py", root / "direction_kernel.py",
             root / "pooled_paths/envelope.py", root / "shared_paths/kernel.py"]
    for folder in ("canopy", "angle", "pooled", "cycle"):
        files.extend(root / f"{folder}_paths/{base}.py" for base in ("kernel", "model"))
    hashes = {p.relative_to(ROOT).as_posix(): data.sha(p) for p in files}
    for obj in (adapters.Encoder, adapters.split_valid, adapters.calibrate):
        hashes[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    roster = [dict(task=m["task"], fold=m["fold"], family=m["family"], inputs=digest(m))
              for m in jobs()]
    modes = {k: [cls.__name__, params] for k, (cls, params) in MODES.items()}
    return dict(base=BASE, roles="D_numeric", seed=SEED, profile=PROFILE, modes=modes, arms=ARMS,
                outputs=SUFFIXES, code=hashes, jobs=roster, threads=1,
                environment=[platform.python_version(), np.__version__, numba.__version__,
                             scipy.__version__])


def check_plan():
    if PLAN.read_bytes() != encode(plan()):
        raise ValueError("Tree control plan changed")
    return data.sha(PLAN)


def fit(arm, x, y, steps):
    cls, cfg = MODES[arm]
    return cls(**dict(PROFILE, n_estimators=steps), **cfg).fit(x, y)


def refit_fixed(model, x, y, strength):
    """Update *all* jump coefficients on a fixed sequence of axis partitions."""
    refit = copy(model)
    refit.values_ = np.zeros_like(model.values_)
    raw = np.full(len(x), model.intercept_)
    bins = _encode(x, model.thresholds_)
    kappa = strength/np.sqrt(len(x))
    errors = []
    increments = 0.
    for i, rule in enumerate(model.rules_):
        ids = leaves.terminal(rule, bins)
        nodes, idx = np.unique(ids, return_inverse=True)
        p = expit(raw)
        g = np.bincount(idx, weights=y-p-kappa*(raw-model.intercept_))
        h = np.bincount(idx, weights=p*(1.-p)+kappa)
        t = leaves.basis(nodes, h)
        delta = (t.T @ g)/((t*t).T @ h + model.l2)
        update = model.learning_rate * (t @ delta)
        errors.append(float(np.abs(model.values_[i, nodes]-update).max()))
        refit.values_[i, nodes] = update
        change = update[idx]
        increments += float(kappa * ((raw-model.intercept_) @ change + .5*(change @ change)))
        raw += change
    np.testing.assert_allclose(raw, refit.decision_function(x), atol=1e-10, rtol=0.)
    penalty = float(.5*kappa * ((raw-model.intercept_)**2).sum())
    np.testing.assert_allclose(penalty, increments, atol=1e-9, rtol=1e-12)
    return refit, dict(max_update_difference=max(errors), logit_penalty=penalty,
                       telescoping_error=abs(penalty-increments))


def profile_cpu(arm, reference, train):
    """Estimate cumulative one-thread fit CPU independent of labels in validation.

    Windows process_time is coarse. Repeat fitting on small tasks, accumulating
    each prefix over all repeats. Only the diagnostic replays are instrumented.
    """
    grow = pooled.grow
    n = reference.n_estimators_
    ticks = np.zeros(n)
    cumulative = []
    for r in range(1, MAX_REPEATS+1):
        cumulative.clear()

        def watched(*args):
            result = grow(*args)
            cumulative.append(time.process_time()-start)
            return result

        with patch.object(pooled, "grow", watched):
            start = time.process_time()
            enc = adapters.Encoder().fit(train["x"])
            x = enc.transform(train["x"])
            model = fit(arm, x, train["y"], n)
            cumulative[-1] = time.process_time()-start
        np.testing.assert_array_equal(reference.rules_, model.rules_)
        np.testing.assert_array_equal(reference.values_, model.values_)
        ticks += np.array(cumulative)
        if ticks[-1] >= REPEAT_CPU:
            break
    return dict(repeats=r, total_cpu=float(ticks[-1]), cpu=(ticks/r).tolist(),
                nodes=np.cumsum((reference.rules_[:, :, 0] >= 0).sum(axis=1)).tolist())


def prefixes(curves, metric):
    """Symmetric cap from the smaller complete path. No validation-based choice."""
    target = min(curves[a][metric][-1] for a in PAIR)
    result = {}
    for a in PAIR:
        path = np.asarray(curves[a][metric])
        if (np.diff(path) < 0.).any():
            raise ValueError("Nonmonotone prefix cost")
        if metric == "nodes":
            # Prefer more trees if several prefixes have the same distance.
            k = len(path)-int(np.argmin(np.abs(path[::-1]-target)))
        elif metric == "cpu":
            k = max(1, int(np.searchsorted(path, target, side="right")))
        else:
            raise ValueError(metric)
        result[a] = (k, path[k-1].item())
    return target, result


def metadata(model, x):
    used = model.rules_[:, :, 0] >= 0
    active = np.flatnonzero(used.any(axis=0))
    depth = (int(active[-1])+1).bit_length() if len(active) else 0
    return dict(rounds=model.n_estimators_, splits=int(used.sum()), max_depth=depth,
                magnitude=float(np.abs(model.decision_function(x)-model.intercept_).mean()),
                rule_hash=sha256(model.rules_.tobytes()).hexdigest())


def train_all(meta, train, valid, rounds=None):
    if meta["panel"] != "D" or meta["cats"]:
        raise ValueError("Only numeric D tasks")
    times = (train["time"], valid["time"]) if meta["temporal"] else None
    data.safe_roles((train["g"], valid["g"]), times)
    seed = SEED + meta["fold"]
    _, cal = adapters.split_valid(valid, seed)
    order = np.random.default_rng([SEED, meta["fold"], *meta["task"].encode()])
    arms = [*order.permutation(list(MODES)), *order.permutation(ARMS[len(MODES):])]
    logs, models, curves = {}, {}, {}
    n = rounds or PROFILE["n_estimators"]
    for i, name in enumerate(arms):
        arm = str(name)
        extra = {}
        if arm.endswith(("_nodes", "_cpu")):
            base, metric = arm.split("_")
            target, table = prefixes(curves, metric)
            steps, measured = table[base]
            extra.update(metric=metric, target=target, actual=measured,
                         close=target > 0 and abs(target-measured) <= .05*target)
        else:
            steps = n
        t0, w0 = time.process_time(), time.perf_counter()
        enc = adapters.Encoder().fit(train["x"])
        x, y = enc.transform(train["x"]), train["y"]
        if arm == "prior_fixed":
            original = fit("free252", x, y, n)
            model, stats = refit_fixed(original, x, y, .05)
            extra.update(stats)
        else:
            model = fit(arm if arm in MODES else base, x, y, steps)
        cpu_raw, wall_raw = time.process_time()-t0, time.perf_counter()-w0
        f = model.decision_function(enc.transform(valid["x"][cal]))
        try:
            slope, offset = adapters.calibrate(valid["y"][cal], f)
            status = "ok"
        except ArithmeticError:
            status = "calibration_failure"
            slope, offset = 0., float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        cpu, wall = time.process_time()-t0, time.perf_counter()-w0
        if arm not in MODES:
            reference = models["free252" if arm == "prior_fixed" else base]
            np.testing.assert_array_equal(model.rules_, reference.rules_[:steps])
            if arm != "prior_fixed":
                np.testing.assert_array_equal(model.values_, reference.values_[:steps])
        if arm in PAIR:
            curves[arm] = profile_cpu(arm, model, train)
            extra["profile"] = curves[arm]
        if arm in ("free252", "prior252"):
            _, check = refit_fixed(model, x, y, model.logit_l2)
            if check["max_update_difference"] > 1e-10:
                raise ArithmeticError("Fixed partition refit differs from 252")
            extra["native"] = check
        if not np.isfinite(model.values_).all():
            raise ArithmeticError("Nonfinite tree")
        logs[arm] = dict(arm=arm, status=status, position=i, cpu_raw=cpu_raw, wall_raw=wall_raw,
                         cpu=cpu, wall=wall, slope=slope, offset=offset, calibration_rows=int(cal.sum()),
                         calibration_seed=seed, **metadata(model, x), **extra)
        models[arm] = model
    reference = models["axis243"]
    for m in models.values():
        np.testing.assert_array_equal(m.intercept_, reference.intercept_)
        for left, right in zip(m.thresholds_, reference.thresholds_, strict=True):
            np.testing.assert_array_equal(left, right)
    # This is a declared identity control in the same level-wise algorithm.
    for attr in ("rules_", "values_"):
        np.testing.assert_array_equal(getattr(models["shared248"], attr), getattr(models["free252"], attr))
    return enc, models, logs


def path_for(meta, frozen):
    return HOME / "fit" / (digest([meta, frozen]) + ".npz")


def pack(meta, frozen, enc, models, logs):
    ref = models["axis243"]
    stream = io.BytesIO()
    arrays = {}
    for arm, m in models.items():
        arrays[arm+"_rules"] = m.rules_
        arrays[arm+"_values"] = m.values_
    info = dict(inputs=digest(meta), plan=frozen, task=meta["task"], fold=meta["fold"],
                family=meta["family"], models=logs, peak_rss_mib=rss())
    np.savez(stream, fill=enc.fill, start=ref.intercept_, info=np.frombuffer(encode(info), np.uint8),
             cuts=np.concatenate(ref.thresholds_), ends=np.cumsum([len(x) for x in ref.thresholds_]),
             **arrays)
    return stream.getvalue()


def restore(path):
    with np.load(path, allow_pickle=False) as f:
        enc = adapters.Encoder()
        enc.fill = f["fill"]
        enc.width, enc.maps, enc.cats = len(enc.fill), {}, ()
        cuts = tuple(np.split(f["cuts"], f["ends"][:-1]))
        models = {}
        for arm in ARMS:
            m = CanopyBoost(mode="axis")
            m.intercept_, m.thresholds_, m.n_features_in_ = float(f["start"]), cuts, enc.width
            m.rules_, m.values_ = f[arm+"_rules"], f[arm+"_values"]
            models[arm] = m
        info = json.loads(f["info"].tobytes())
    return enc, models, info


def record(meta, frozen):
    path = path_for(meta, frozen)
    with np.load(path, allow_pickle=False) as f:
        row = json.loads(f["info"].tobytes())
    if (row["inputs"] != digest(meta) or row["plan"] != frozen or
            row["task"] != meta["task"] or row["fold"] != meta["fold"] or
            row["family"] != meta["family"] or set(row["models"]) != set(ARMS)):
        raise ValueError("Wrong tree control cache")
    return dict(row, sha256=data.sha(path))


def warm():
    x = np.random.default_rng(128).normal(size=(96, 3))
    y = (x[:, 0] > .25).astype(np.int64)
    for arm in MODES:
        model = fit(arm, x, y, 2)
        adapters.calibrate(y, model.decision_function(x))


def train_fold(meta, frozen):
    path = path_for(meta, frozen)
    if not path.exists():
        train, valid = data.read(meta, "train"), data.read(meta, "valid")
        with threadpool_limits(limits=1):
            enc, models, logs = train_all(meta, train, valid)
            blob = pack(meta, frozen, enc, models, logs)
            encoder, restored, _ = restore(io.BytesIO(blob))
            for a, m in models.items():
                np.testing.assert_array_equal(restored[a].decision_function(encoder.transform(valid["x"])),
                                              m.decision_function(enc.transform(valid["x"])))
            publish(path, blob)
    record(meta, frozen)
    return meta["task"], meta["fold"]


def lock(frozen):
    return dict(plan=frozen, records=[record(m, frozen) for m in jobs()])


def predict_fold(meta, query, frozen, replay=False):
    if "y" in query:
        raise PermissionError("Test labels forbidden")
    path = path_for(meta, frozen)
    enc, models, info = restore(path)
    fingerprint = data.sha(path)
    for a in ARMS:
        source, model = info["models"][a], models[a]
        for s in SUFFIXES:
            method = a + "_" + s
            file = HOME / "pred" / path.stem / (method+".npy")
            note = file.with_suffix(".json")
            calibrated = s == "cal"
            expected = dict(task=meta["task"], fold=meta["fold"], family=meta["family"],
                            method=method, filename=file.relative_to(HOME).as_posix(),
                            status=source["status"] if calibrated else "ok",
                            entry=fingerprint, cpu=source["cpu" if calibrated else "cpu_raw"],
                            wall=source["wall" if calibrated else "wall_raw"])

            def predict(x):
                f = model.decision_function(enc.transform(x))
                return source["slope"]*f+source["offset"] if calibrated else f

            if not note.exists() or replay:
                t0 = time.perf_counter()
                f = predict(query["x"])
                elapsed = time.perf_counter()-t0
                if f.shape != (meta["n"][2],) or f.dtype != np.float64 or not np.isfinite(f).all():
                    raise ValueError("Invalid tree control prediction")
                stream = io.BytesIO()
                np.save(stream, f, allow_pickle=False)
                if replay:
                    if stream.getvalue() != file.read_bytes():
                        raise ValueError("Changed tree control prediction")
                else:
                    timings = []
                    for i in range(32):
                        j = i % len(f)
                        start = time.perf_counter_ns()
                        one = predict(query["x"][j:j+1])
                        if i:
                            timings.append((time.perf_counter_ns()-start)/1e6)
                        np.testing.assert_array_equal(one, f[j:j+1])
                    row = dict(expected, batch_s=elapsed, p50=float(np.median(timings)),
                               p95=float(np.percentile(timings, 95)),
                               rss=max(rss(), info["peak_rss_mib"]), sha256=publish(file, stream.getvalue()))
                    publish(note, encode(dict(row=row, digest=digest(row))))
            cached = json.loads(note.read_bytes())
            row = cached["row"]
            if (cached["digest"] != digest(row) or any(row[k] != v for k, v in expected.items())
                    or row["sha256"] != data.sha(file)):
                raise ValueError("Invalid tree prediction receipt")
            yield row


def predict_all(frozen, replay=False):
    if LOCK.read_bytes() != encode(lock(frozen)):
        raise ValueError("All diagnostic fits must be sealed before query")
    ledger = []
    for meta in jobs():
        ledger.extend(predict_fold(meta, data.read(meta, "query"), frozen, replay))
    return b"".join(map(encode, ledger))


def verify(replay=False):
    manifest = json.loads(MANIFEST.read_bytes())
    for path in (PLAN, LOCK, LEDGER):
        if manifest[path.name] != data.sha(path):
            raise ValueError("Tree control manifest mismatch")
    frozen = data.sha(PLAN)
    sealed = json.loads(LOCK.read_bytes())
    plan_data = json.loads(PLAN.read_bytes())
    records = sealed["records"]
    if sealed["plan"] != frozen:
        raise ValueError("Unregistered fit")
    expected = {}
    for job, ref in zip(plan_data["jobs"], records, strict=True):
        if (any(ref[k] != v for k, v in job.items()) or set(ref["models"]) != set(plan_data["arms"])
                or ref["plan"] != frozen):
            raise ValueError("Missing or repeated tree control fit")
        for a in plan_data["arms"]:
            for s in plan_data["outputs"]:
                expected[ref["task"], ref["fold"], a+"_"+s] = ref["sha256"]
    rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()]
    observed = {(r["task"], r["fold"], r["method"]): r["entry"] for r in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("Missing or repeated tree control prediction")
    if replay and LEDGER.read_bytes() != predict_all(check_plan(), replay=True):
        raise ValueError("Replay ledger mismatch")
    print("Verified", len(rows), "tree control predictions")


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
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=warm) as pool:
            futures = [pool.submit(train_fold, meta, frozen) for meta in jobs()]
            for i, task in enumerate(as_completed(futures), 1):
                print(i, "of", len(futures), *task.result(), flush=True)
        print(publish(LOCK, encode(lock(check_plan()))))
        publish(LEDGER, predict_all(check_plan()))
        print(publish(MANIFEST, encode({p.name: data.sha(p) for p in (PLAN, LOCK, LEDGER)})))
        verify()


if __name__ == "__main__":
    main()
