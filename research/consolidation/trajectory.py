"""Controlled trajectory interventions on the numeric D panel. See TRAJECTORY.md."""
from __future__ import annotations

import os

if __name__ in {"__main__", "__mp_main__"}:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import platform
import tempfile
import time

import numba
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from boostpaths import trajectory as hist

from . import adapters, data
from .inventory import BASE, HERE, OUT, ROOT

HOME = ROOT / "outputs/consolidation/c01/trajectory"
D_FILE = OUT / "D.json"
PLAN = OUT / "trajectory_plan.json"
LOCK = OUT / "trajectory_lock.json"
LEDGER = OUT / "trajectory_predictions.jsonl"
MANIFEST = OUT / "trajectory_manifest.json"
SEED = 266011
ARMS = ("standard", "length", "curvature", "adaptive", "shrink", "prior",
        "noisy_standard", "noisy_length")
SUFFIXES = ("raw", "cal")
PROFILE = dict(rounds=40, depth=3, min_rows=8, n_bins=16, eta=.14, l2=3., l1=.15)
LAM = dict(standard=0., length=.02, curvature=.5, adaptive=5., shrink=5.)


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def publish(path, blob):
    """Atomically create once. A resumed writer cannot mutate an earlier decision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(blob)
        tmp = Path(handle.name)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != blob:
                raise ValueError(f"Change to frozen record {path.name}")
    finally:
        tmp.unlink()
    return sha256(blob).hexdigest()


def jobs():
    panel = json.loads(D_FILE.read_bytes())
    rows = [r for r in panel if not r["cats"]]
    if (not rows or any(r["panel"] != "D" for r in panel)
            or len({(r["task"], r["fold"]) for r in panel}) != len(panel)):
        raise ValueError("Invalid D panel")
    return rows


def plan():
    files = (D_FILE, Path(__file__), ROOT / "src/boostpaths/trajectory.py",
             ROOT / "experiments/010.json", ROOT / "experiments/013.json",
             HERE / "data.py", HERE / "TRAJECTORY.md", HERE / "decision_rule.yaml",
             ROOT / "env/regularization/uv.lock", ROOT / "tests/test_consolidation_trajectory.py")
    hashes = {p.relative_to(ROOT).as_posix(): data.sha(p) for p in files}
    for obj in (adapters.Encoder, adapters.split_valid, adapters.calibrate):
        hashes[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    keys = [dict(task=r["task"], fold=r["fold"], family=r["family"], inputs=digest(r))
            for r in jobs()]
    return dict(base=BASE, roles="D", seed=SEED, profile=PROFILE, strengths=LAM, arms=ARMS,
                outputs=SUFFIXES, noise_fraction=.2, code=hashes, jobs=keys, threads=1,
                environment=[platform.python_version(), np.__version__, numba.__version__,
                             scipy.__version__])


def check_plan():
    if PLAN.read_bytes() != encode(plan()):
        raise ValueError("Trajectory plan, inputs or code changed")
    return data.sha(PLAN)


@numba.njit(cache=True)
def _standard_from(bins, labels, start, n_bins, rounds, depth, min_rows, eta, l2, l1):
    """Only intervention relative to historical standard is the initial margin."""
    shape = (rounds, 2 ** (depth + 1) - 1)
    features = np.full(shape, -1, np.int32)
    borders = np.full(shape, -1, np.int32)
    values = np.zeros(shape)
    raw = np.full(len(labels), start, np.float64)
    stats = np.zeros((len(labels), 9))
    membership = np.zeros(len(labels), dtype=np.int32)
    for t in range(rounds):
        membership.fill(0)
        for i in range(len(labels)):
            p = 1. / (1. + np.exp(-raw[i]))
            # Historical mode 0 only reads G, H and N.
            stats[i, :3] = p - labels[i], p * (1. - p), 1.
        for node in range(shape[1]):
            hist._grow(bins, stats, membership, t, node, n_bins, 0, 0., eta, l2, l1,
                       min_rows, features, borders, values, raw)
        for i in range(len(labels)):
            raw[i] += values[t, membership[i]]
    return features, borders, values


def initial_model(x, y, start):
    grid = np.quantile(x, np.arange(1, PROFILE["n_bins"]) / PROFILE["n_bins"],
                       axis=0, method="lower")
    cuts = tuple(np.unique(c) for c in grid.T)
    return hist.Booster(cuts, *_standard_from(hist._bin(x, cuts), y.astype(float),
                                             float(start), **PROFILE))


def fit_model(arm, x, y):
    if arm not in ARMS:
        raise ValueError("Unknown trajectory arm")
    if arm == "prior":
        start = float(np.log(y.sum() / (len(y) - y.sum())))
        return start, initial_model(x, y, start)
    mode = arm.removeprefix("noisy_")
    return 0., hist.fit(x, y, mode=mode, lam=LAM[mode], **PROFILE)


def pack(fill, start, model):
    # No pickle, row-level training records or labels in the model.
    stream = io.BytesIO()
    np.savez(stream, fill=fill, start=start, features=model.features, borders=model.borders,
             values=model.values, cuts=np.concatenate(model.thresholds),
             ends=np.cumsum([len(x) for x in model.thresholds]))
    return stream.getvalue()


def restore(path):
    with np.load(path, allow_pickle=False) as f:
        encoder = adapters.Encoder()
        encoder.fill = f["fill"]
        encoder.width = len(encoder.fill)
        encoder.maps, encoder.cats = {}, ()
        cuts = tuple(np.split(f["cuts"], f["ends"][:-1]))
        model = hist.Booster(cuts, f["features"], f["borders"], f["values"])
        return encoder, float(f["start"]), model


def flip(meta, y):
    rng = np.random.default_rng([SEED, 12, meta["fold"], *meta["task"].encode()])
    index = rng.permutation(len(y))[:len(y) // 5]
    noisy = y.copy()
    noisy[index] ^= 1
    return noisy


def key(meta, arm, frozen):
    return digest([frozen, meta, arm])


def record(meta, arm, frozen):
    token = key(meta, arm, frozen)
    note = HOME / "fit" / (token + ".json")
    payload = json.loads(note.read_bytes())
    row = payload["row"]
    model = HOME / "fit" / (token + ".npz")
    if (payload["digest"] != digest(row) or row["key"] != token or row["arm"] != arm
            or row["task"] != meta["task"] or row["fold"] != meta["fold"]
            or row["family"] != meta["family"] or row["inputs"] != digest(meta)
            or data.sha(model) != row["model_sha256"]):
        raise ValueError("Trajectory fit cache mismatch")
    return row


def train_arm(meta, train, valid, arm, frozen, position):
    token = key(meta, arm, frozen)
    note = HOME / "fit" / (token + ".json")
    if note.is_file():
        return record(meta, arm, frozen)
    t0, w0 = time.process_time(), time.perf_counter()
    enc = adapters.Encoder().fit(train["x"])
    x = enc.transform(train["x"])
    noisy = arm.startswith("noisy_")
    y = flip(meta, train["y"]) if noisy else train["y"]
    fallback = float(np.log((y.sum()+.5) / (len(y)-y.sum()+.5)))
    status = "ok"
    try:
        start, model = fit_model(arm, x, y)
        if not np.isfinite(model.values).all():
            raise ArithmeticError("Nonfinite leaf")
    except (MemoryError, ArithmeticError) as exc:
        # The fallback is a constant, independent of validation and query.
        status = type(exc).__name__
        start = fallback
        model = hist.Booster(tuple(np.zeros(1) for _ in range(x.shape[1])),
                             np.full((1, 1), -1, np.int32), np.full((1, 1), -1, np.int32),
                             np.zeros((1, 1)))
    cpu_raw, wall_raw = time.process_time()-t0, time.perf_counter()-w0
    slope, intercept = 1., 0.
    _, cal = adapters.split_valid(valid, SEED + meta["fold"])
    if status == "ok":
        f = start + model.margin(enc.transform(valid["x"][cal]))
        try:
            slope, intercept = adapters.calibrate(valid["y"][cal], f)
        except ArithmeticError:
            status = "calibration_failure"
            slope, intercept = 0., fallback
    cpu, wall = time.process_time()-t0, time.perf_counter()-w0
    t1 = time.process_time()
    steps = model.trace(x)[1]
    total = steps.sum(axis=1)
    diagnostic = dict(excess=float(np.mean(abs(steps).sum(axis=1) - abs(total))),
                      curvature=float(np.mean(np.sum(np.diff(steps, axis=1)**2, axis=1))),
                      magnitude=float(np.mean(abs(start + total))),
                      splits=int((model.features >= 0).sum()))
    model_path = note.with_suffix(".npz")
    fingerprint = publish(model_path, pack(enc.fill, start, model))
    restored, prior, trees = restore(model_path)
    np.testing.assert_array_equal(prior + trees.margin(restored.transform(valid["x"])),
                                  start + model.margin(enc.transform(valid["x"])))
    row = dict(task=meta["task"], fold=meta["fold"], family=meta["family"], key=token,
               inputs=digest(meta), arm=arm, status=status, position=position, cpu_raw=cpu_raw,
               wall_raw=wall_raw, cpu=cpu, wall=wall, diagnostic=diagnostic, initial=start,
               slope=slope, intercept=intercept, model_sha256=fingerprint,
               diagnostic_cpu=time.process_time()-t1, flipped=int(np.sum(y != train["y"])),
               calibration_rows=int(cal.sum()), calibration_seed=SEED + meta["fold"],
               fit_peak_rss_mib=rss())
    publish(note, encode(dict(row=row, digest=digest(row))))
    return row


def warm():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(64, 3))
    y = (x[:, 0] > .25).astype(np.int64)
    for arm in ("prior", "length"):
        start, model = fit_model(arm, x, y)
        adapters.calibrate(y, start + model.margin(x))


def train_fold(meta, frozen):
    train, valid = data.read(meta, "train"), data.read(meta, "valid")
    times = (train["time"], valid["time"]) if meta["temporal"] else None
    data.safe_roles((train["g"], valid["g"]), times)
    order = np.random.default_rng([SEED, meta["fold"], *meta["task"].encode()]).permutation(ARMS)
    with threadpool_limits(limits=1):
        for i, arm in enumerate(order):
            train_arm(meta, train, valid, str(arm), frozen, i)
    return meta["task"], meta["fold"]


def lock(frozen):
    records = [record(meta, arm, frozen) for meta in jobs() for arm in ARMS]
    return dict(plan=frozen, records=records)


def rss():
    """Peak resident set in MiB for the whole worker lifetime."""
    if os.name == "nt":
        import ctypes
        class Counters(ctypes.Structure):
            _fields_ = ([("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] +
                        [(f"size{i}", ctypes.c_size_t) for i in range(8)])
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb)
        if not ok:
            raise OSError("GetProcessMemoryInfo")
        return counters.size0 / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if platform.system() == "Darwin" else 1024)


def predict_arm(meta, row, query, suffix, replay=False):
    if "y" in query:
        raise PermissionError("Test labels are scorer-only")
    method = row["arm"] + "_" + suffix
    name = row["key"] + "_" + suffix
    path = HOME / "pred" / (name + ".npy")
    note = path.with_suffix(".json")
    is_cal = suffix == "cal"
    status = row["status"]
    if status == "calibration_failure" and not is_cal:
        status = "ok"
    expected = dict(task=row["task"], fold=row["fold"], method=method, status=status,
                    family=row["family"], cpu=row["cpu" if is_cal else "cpu_raw"],
                    wall=row["wall" if is_cal else "wall_raw"], entry=digest(row),
                    filename=path.relative_to(HOME).as_posix())
    if note.is_file() and not replay:
        payload = json.loads(note.read_bytes())
        out = payload["row"]
        if (payload["digest"] != digest(out) or any(out[k] != v for k, v in expected.items())
                or out["sha256"] != data.sha(path)):
            raise ValueError("Trajectory prediction cache mismatch")
        return out
    enc, start, model = restore(HOME / "fit" / (row["key"] + ".npz"))

    def predict(x):
        f = model.margin(enc.transform(x)) + start
        return row["slope"] * f + row["intercept"] if is_cal else f

    t0 = time.perf_counter()
    logits = predict(query["x"])
    elapsed = time.perf_counter() - t0
    if (logits.shape != (meta["n"][2],) or logits.dtype != np.float64
            or not np.isfinite(logits).all()):
        raise ArithmeticError("Invalid query logits")
    stream = io.BytesIO()
    np.save(stream, logits, allow_pickle=False)
    if replay:
        if not note.is_file():
            raise ValueError("Missing trajectory receipt")
        if path.read_bytes() != stream.getvalue():
            raise ValueError("Fixed decision predictions changed")
        return predict_arm(meta, row, query, suffix)
    fingerprint = publish(path, stream.getvalue())
    samples = []
    for i in range(32):
        j = i % len(logits)
        start_ns = time.perf_counter_ns()
        value = predict(query["x"][j:j+1])
        if i:
            samples.append((time.perf_counter_ns()-start_ns) / 1e6)
        np.testing.assert_array_equal(value, logits[j:j+1])
    median, tail = np.percentile(samples, [50, 95])
    out = dict(expected, sha256=fingerprint, p50=float(median), p95=float(tail),
               rss=max(rss(), row["fit_peak_rss_mib"]), batch_s=elapsed)
    publish(note, encode(dict(row=out, digest=digest(out))))
    return out


def predict_all(frozen, replay=False):
    if LOCK.read_bytes() != encode(lock(frozen)):
        raise ValueError("Unsealed trajectory fits")
    ledger = []
    for meta in jobs():
        query = data.read(meta, "query")
        for arm in ARMS:
            row = record(meta, arm, frozen)
            for s in SUFFIXES:
                ledger.append(predict_arm(meta, row, query, s, replay))
    return b"".join(map(encode, ledger))


def verify(replay=False):
    manifest = json.loads(MANIFEST.read_bytes())
    for path in (PLAN, LOCK, LEDGER):
        if manifest[path.name] != data.sha(path):
            raise ValueError("Invalid trajectory manifest")
    frozen = data.sha(PLAN)
    decisions = json.loads(LOCK.read_bytes())
    plan_data = json.loads(PLAN.read_bytes())
    expected = {(r["task"], r["fold"], arm) for r in plan_data["jobs"]
                for arm in plan_data["arms"]}
    actual = {(r["task"], r["fold"], r["arm"]): r for r in decisions["records"]}
    if (len(actual) != len(decisions["records"]) or set(actual) != expected
            or decisions["plan"] != frozen):
        raise ValueError("Missing or repeated trajectory fit")
    expected = {(t, f, arm+"_"+s): digest(row)
                for (t, f, arm), row in actual.items() for s in plan_data["outputs"]}
    rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()]
    observed = {(r["task"], r["fold"], r["method"]): r["entry"] for r in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("Missing or repeated trajectory prediction")
    if replay and LEDGER.read_bytes() != predict_all(check_plan(), replay=True):
        raise ValueError("Replay ledger mismatch")
    print(f"Verified {len(rows)} trajectory predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "lock", "predict", "verify"))
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.replay)
    elif args.action == "freeze":
        print(publish(PLAN, encode(plan())))
    elif args.action == "fit":
        frozen = check_plan()
        rows = jobs()
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=warm) as pool:
            progress = [pool.submit(train_fold, r, frozen) for r in rows]
            for i, task in enumerate(progress, 1):
                print(i, "of", len(rows), *task.result(), flush=True)
    elif args.action == "lock":
        print(publish(LOCK, encode(lock(check_plan()))))
    else:
        blob = predict_all(check_plan())
        publish(LEDGER, blob)
        print(publish(MANIFEST, encode({p.name: data.sha(p) for p in (PLAN, LOCK, LEDGER)})))
        verify()


if __name__ == "__main__":
    main()

