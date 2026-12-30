"""166. Audit and time exact inference on seven frozen six-path models from 161."""
import gc
import json
import os
from pathlib import Path
import pickle
from statistics import median
import subprocess
import sys
import time
import tracemalloc

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from research.external161 import run as pilot
from research.scale080.run import peak_mib
from boostpaths.compiled_duo import CompiledDuo
import numpy as np
import pandas as pd


OUT = Path("results/166")
SEED, MODE = 161011, "grid"
BLOCKS, MIN_CPU = 5, .125
CALLS = ("predict", "explain32", "explain1024")
ENGINES = ("python", "compiled")
source = pilot.source


def historical():
    return json.loads((pilot.OUT/"protocol.json").read_bytes())


def jobs():
    return historical()["order"]


def prior():
    records = list(map(json.loads, (pilot.OUT/"runs.jsonl").read_bytes().splitlines()))
    selected = {}
    for r in records:
        if (r["model"], r["seed"]) == (MODE, SEED):
            task = r["task"]
            if task in selected:
                raise ValueError("Duplicate historical model")
            pilot.check_record(r, (task, SEED, MODE), historical()["data"][task], pilot.CAP)
            selected[task] = r
    if len(records) != 84 or sorted(selected) != sorted(jobs()) or len(selected) != 7:
        raise ValueError("Incomplete 161 archive")
    return selected


def signature():
    old = historical()
    if (old["limit"] != pilot.CAP or old["seeds"][0] != SEED or old["env"] != pilot.bench.previous.environment()
            or any(source.hash_file(p) != digest for p, digest in old["files"].items())):
        raise ValueError("Changed source or environment")
    prior()
    paths = ("research/compiled166/run.py", "research/compiled166/plan.md", "research/scale080/run.py",
             "src/boostpaths/compiled_duo.py", "src/boostpaths/stable_duo.py", "tests/test_compiled166.py",
             "research/depth112/run.py", "research/geometry110/run.py", "research/time073/budget.py",
             "results/161/protocol.json", "results/161/runs.jsonl")
    return dict(order=jobs(), model=MODE, seed=SEED, env=old["env"], blocks=BLOCKS, min_cpu=MIN_CPU,
                calls=list(CALLS), files={p: source.hash_file(p) for p in paths})


def _time(fn):
    wall, cpu = time.perf_counter(), time.process_time()
    value = fn()
    return value, dict(cpu=time.process_time()-cpu, wall=time.perf_counter()-wall)


def _block(fn):
    wall, cpu = time.perf_counter(), time.process_time()
    count = 0
    while True:
        fn()
        count += 1
        elapsed = time.process_time()-cpu
        if elapsed >= MIN_CPU:
            return dict(repeats=count, cpu=elapsed/count, wall=(time.perf_counter()-wall)/count)


def _measure(functions):
    clocks = {k: [] for k in functions}
    for i in range(BLOCKS):
        for key in list(functions)[::1 if i % 2 == 0 else -1]:
            clocks[key].append(_block(functions[key]))
    memory = {}
    for key, fn in functions.items():
        gc.collect()
        tracemalloc.start()
        try:
            value = fn()
            memory[key] = tracemalloc.get_traced_memory()[1]
            del value
        finally:
            tracemalloc.stop()
    return clocks, memory


def _bytes(m):
    arrays = [m.classes_, m.center_, m.weights_]
    for _, cuts, sizes, trees in m.estimators_:
        arrays.extend((*cuts, sizes))
        for tree in trees:
            arrays.append(tree.values)
            arrays.extend(gate[-2] for gate in tree.gates)
    return sum({id(a): a.nbytes for a in arrays}.values())


def _equal(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes() or not np.isfinite(a).all():
        raise ValueError("Models differ at byte level or produced nonfinite values")
    return a


def _warm():
    x = np.random.default_rng(166).normal(size=(300, 6))
    m, _ = pilot.train(MODE, SEED, x, np.arange(300) % 2, np.arange(60, 300), np.arange(60), 3)
    for engine in (m, CompiledDuo().capture(m)):
        engine.decision_function(x)
        engine.explain(x[:32], reference=x[0], groups=np.arange(6) % 4)


def _verify(model, task, data, old, scores):
    x, y, test, yt, _, _, groups = data
    metrics = pilot.bench.previous.metrics(scores, yt)
    attr = pilot.match.collect(task, pilot.match.SEEDS[0], "tail", model, x, y, test, groups)
    attr.update(seed=SEED, method=MODE)
    if (attr != old["attribution"] or attr["raw_hash"] != source.digest(scores)
            or any(old[k] != v for k, v in metrics.items())):
        raise ValueError(f"{task} does not reproduce the archived scores or explanations")
    return dict(**metrics, **{k: attr[k] for k in ("raw_hash", "exact_hash", "scores_hash", "mask_hash")})


def measure(task):
    if signature() != json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed registration")
    _, warm = _time(_warm)
    old = prior()[task]
    with np.load(pilot.CACHE/f"{task}.npz", allow_pickle=False) as arrays:
        data = tuple(arrays[f"arr_{i}"] for i in range(7))
    meta = pilot.metadata(task, data)
    if meta != historical()["data"][task]:
        raise ValueError("Changed input matrices")
    x, y, test, yt, tr, val, groups = data
    (m, info), train = _time(lambda: pilot.train(MODE, SEED, x, y, tr, val, pilot.CAP))
    rss = dict(after_fit=peak_mib())
    if any(v != old[k] for k, v in info.items()) or pilot.structure(m) != old["geometry"]:
        raise ValueError("Different six-path fit")
    engines = dict(python=m, compiled=CompiledDuo().capture(m))
    c = engines["compiled"]
    sizes = dict(python=_bytes(m), compiled=c.nbytes_)
    pickled = {a: len(pickle.dumps(b, protocol=5)) for a, b in engines.items()}
    raw = _equal(m.decision_function(test), c.decision_function(test))
    _equal(m.predict_proba(test), c.predict_proba(test))
    _equal(m.predict(test), c.predict(test))
    scores = _verify(m, task, data, old, raw)
    if _verify(c, task, data, old, raw) != scores:
        raise ValueError("Inconsistent quality checks")
    ref = x[pilot.match.design(task, x, test, groups).background[0]]
    errors, terms = [], []
    for size in (32, 1024):
        for grouping in (None, groups):
            a, phi = m.explain(test[:size], reference=ref, groups=grouping)
            b, fast = c.explain(test[:size], reference=ref, groups=grouping)
            terms.extend((_equal(a, b), _equal(phi, fast)))
            errors.append(float(abs(raw[:size]-a-phi.sum(axis=1)).max()))
    cpu = dict(warm=warm, train=train)
    cpu["pack"], rss["pack"] = _measure({"capture": lambda: CompiledDuo().capture(m)})
    for key in CALLS:
        if key == "predict":
            functions = {a: (lambda b=b: b.decision_function(test)) for a, b in engines.items()}
        else:
            sample = test[:int(key.removeprefix("explain"))]
            functions = {a: (lambda b=b: b.explain(sample, reference=ref, groups=groups))
                         for a, b in engines.items()}
        cpu[key], rss[key] = _measure(functions)
    rss["peak"] = peak_mib()
    if pilot.metadata(task, data) != meta:
        raise ValueError("Inputs changed during audit")
    return dict(task=task, seed=SEED, model=MODE, cpu=cpu, rss=rss, storage=sizes, pickle=pickled,
                error=max(errors), terms_hash=source.digest(*terms), **meta, **info, **scores)


def fit(task):
    p = subprocess.run([sys.executable, "-m", "research.compiled166.run", "--task", task],
                       text=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{task} failed {p.stderr[-3000:]}")
    print(task, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def _summary(r, call, method):
    blocks = r["cpu"][call][method]
    if (len(blocks) != BLOCKS or any(b["repeats"] < 1 or b["cpu"]*b["repeats"] < MIN_CPU-1e-10
                                    or b["wall"] <= 0 for b in blocks)):
        raise ValueError("Invalid timing block")
    return {k: median(b[k] for b in blocks) for k in ("cpu", "wall")}


def tables(rows):
    refs = prior()
    tasks, timing, totals = [], [], []
    for t, r in zip(jobs(), rows, strict=True):
        old = refs[t]
        if (any(r[k] != v for k, v in historical()["data"][t].items()) or
                any(r[k] != old[k] for k in ("task", "seed", "model", "curves_hash", "weights", "rounds",
                                             "evaluated", "pred_hash", *pilot.SCORES)) or
                any(r[k] != old["attribution"][k] for k in ("exact_hash", "raw_hash", "scores_hash", "mask_hash"))
                or not 0 <= r["error"] <= 1e-8 or len(bytes.fromhex(r["terms_hash"])) != 32):
            raise ValueError(f"{t} invalid model or attribution")
        pack = _summary(r, "pack", "capture")
        tasks.append(dict(task=t, steps=sum(r["rounds"]), n_test=r["n_test"], error=r["error"],
                          train_cpu=r["cpu"]["train"]["cpu"], warm_cpu=r["cpu"]["warm"]["cpu"],
                          pack_cpu=pack["cpu"], pack_wall=pack["wall"], fit_mib=r["rss"]["after_fit"],
                          peak_mib=r["rss"]["peak"], pack_temp=r["rss"]["pack"]["capture"],
                          **{k: r[k] for k in pilot.SCORES},
                          **{f"{a}_{b}": r[a][b] for a in ("storage", "pickle") for b in ENGINES}))
        for call in CALLS:
            summary = {k: _summary(r, call, k) for k in ENGINES}
            slow, fast = [summary[k]["cpu"] for k in ENGINES]
            timing.append(dict(task=t, call=call, original=slow, compiled=fast, pack=pack["cpu"],
                               speedup=slow/fast, once=slow/(fast+pack["cpu"]),
                               original_wall=summary["python"]["wall"], compiled_wall=summary["compiled"]["wall"],
                               original_temp=r["rss"][call]["python"], compiled_temp=r["rss"][call]["compiled"]))
    frame = pd.DataFrame(timing)
    for call, subset in frame.groupby("call"):
        slow, fast, pack = [subset[k].sum() for k in ("original", "compiled", "pack")]
        totals.append(dict(call=call, original=slow, compiled=fast, pack=pack, speedup=slow/fast,
                           once=slow/(fast+pack), wins=(subset.speedup > 1).sum(),
                           wins_once=(subset.once > 1).sum(), min_speedup=subset.speedup.min()))
    return dict(tasks=pd.DataFrame(tasks), timing=frame, means=pd.DataFrame(totals))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--task":
        print(source.encode(measure(sys.argv[2])).decode().strip())
    else:
        if "--workers" not in sys.argv and not any(a.startswith("--workers=") for a in sys.argv):
            sys.argv.extend(("--workers", "5"))
        source.run(OUT, signature, jobs, fit, tables)
