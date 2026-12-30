"""170. Exact grouped inference on seven frozen ForkTableBoost surface fits from 167."""
import json
from pathlib import Path
import pickle
import subprocess
import sys

from research.compiled166.run import (
    BLOCKS, MIN_CPU, CALLS, ENGINES, _equal, _time, _measure, _summary, peak_mib, source, historical, jobs,
)
from research.routes167 import run as routes
from boostpaths.compiled_fork import CompiledFork
import numpy as np
import pandas as pd

pilot = routes.old
OUT = Path("results/170")
SEED, MODE = 161011, "surface"


def prior():
    records = list(map(json.loads, (routes.OUT/"runs.jsonl").read_bytes().splitlines()))
    selected = {}
    for key, r in zip(routes.jobs(), records, strict=True):
        task, seed, method = key
        if key != (r["task"], r["seed"], r["model"]):
            raise ValueError("Wrong 167 archive key")
        if (method, seed) == (MODE, SEED):
            meta = historical()["data"][task]
            if (task in selected or any(r[k] != v for k, v in meta.items())
                    or pilot.bincheck(r["attribution"], meta, "grid")):
                raise ValueError("Unpaired design")
            selected[task] = r
    if len(records) != 84 or sorted(selected) != sorted(jobs()) or len(selected) != 7:
        raise ValueError("Incomplete 167 archive")
    return selected


def signature():
    old = json.loads((routes.OUT/"protocol.json").read_bytes())
    if (routes.signature() != old or old["order"] != jobs() or old["seeds"][0] != SEED
            or old["methods"][MODE] != {"geometry": MODE, "switch": True}):
        raise ValueError("Changed source or environment")
    prior()
    paths = ("research/compiled170/run.py", "research/compiled170/plan.md", "research/scale080/run.py",
             "src/boostpaths/compiled_fork.py", "src/boostpaths/compiled_duo.py", "tests/test_compiled170.py",
             "research/compiled166/run.py", "research/depth112/run.py", "research/geometry110/run.py",
             "research/fork165/run.py", "research/time073/budget.py", "results/167/protocol.json",
             "results/167/runs.jsonl", "results/161/protocol.json")
    return dict(order=jobs(), model=MODE, seed=SEED, env=old["env"], blocks=BLOCKS, min_cpu=MIN_CPU,
                calls=list(CALLS), files={p: source.hash_file(p) for p in paths})


def _bytes(m):
    arrays = [m.classes_, m.center_, m.weights_]
    for _, cuts, sizes, trees in m.estimators_:
        arrays.extend((*cuts, sizes))
        for tree in trees:
            arrays.extend((tree.values, tree.fields, tree.fanout, tree.nodes, tree.routes, tree.coords))
    return sum({id(a): a.nbytes for a in arrays}.values())


def _warm():
    x = np.random.default_rng(170).normal(size=(300, 6))
    m = routes.ForkTableBoost(random_state=SEED, n_estimators=3).fit(
        x, np.arange(300) % 2, validation_indices=np.arange(60))
    for engine in (m, CompiledFork().capture(m)):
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
    m, train = _time(lambda: routes.ForkTableBoost(random_state=SEED, **routes.ARMS[MODE]).fit(
        x, y, validation_indices=val))
    info = routes.info(m)
    rss = dict(after_fit=peak_mib())
    if any(v != old[k] for k, v in info.items()) or routes.structure(m) != old["geometry"]:
        raise ValueError("Different six-path fit")
    engines = dict(python=m, compiled=CompiledFork().capture(m))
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
    cpu["pack"], rss["pack"] = _measure({"capture": lambda: CompiledFork().capture(m)})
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
                descriptors=len(c._packed.tests), error=max(errors), terms_hash=source.digest(*terms), **meta, **info, **scores)


def fit(task):
    p = subprocess.run([sys.executable, "-m", "research.compiled170.run", "--task", task],
                       text=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{task} failed {p.stderr[-3000:]}")
    print(task, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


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
        tasks.append(dict(task=t, descriptors=r["descriptors"], steps=sum(r["rounds"]), n_test=r["n_test"], error=r["error"],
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
            sys.argv.extend(("--workers", "4"))
        source.run(OUT, signature, jobs, fit, tables)
