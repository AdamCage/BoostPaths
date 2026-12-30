"""156. Local versus shared bin-to-branch assignments."""
import gc
import json
from pathlib import Path
import subprocess
import sys

from research.partition155 import run as prev
from boostpaths.branch_table import BranchTableBoost, PATHS
import numpy as np
import pandas as pd


OUT = Path("results/156")
ARMS = ("local", "shared")
source, million, old = prev.source, prev.million, prev.OLD


def signature():
    cfg = prev.signature()
    if cfg != json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed benchmark")
    files = ("research/branch156/plan.md", "research/branch156/run.py", "src/boostpaths/branch_table.py",
             "results/155/protocol.json", "results/155/runs.jsonl", "results/155/tasks.csv")
    return dict(order=cfg["order"], settings=json.loads(source.encode(PATHS)),
                params=BranchTableBoost().get_params(), limit=prev.LIMIT,
                files={p: source.hash_file(p) for p in files})


def jobs():
    names = json.loads((OUT/"protocol.json").read_bytes())["order"]
    return [(t, a) for t in names for a in ARMS]


def structure(m):
    info, ratios = [], []
    for _, _, _, tables in m.estimators_:
        n, local, extra = 0, 0, 0
        for tree in tables:
            for i, (_, route, _) in enumerate(tree.gates):
                differs = bool((route != route[0]).any())
                n += 1
                local += int(differs)
                extra += int(differs and i+1 < len(tree.gates))
        ratios.append(local/max(1, n))
        info.append(dict(levels=n, different=local, continued=extra))
    return dict(structure=info, weighted=float(m.weights_ @ ratios))


def measure(task, name):
    seed = million.SEED if task == prev.SPECIAL else old.SEED
    local = name == "local"
    toy = np.random.default_rng(42).standard_normal((300, 16))
    warm = BranchTableBoost(n_estimators=3, local=local).fit(toy, np.arange(300) % 2)
    warm.explain(toy[:4])
    warm.decision_function(toy[:4])
    del warm, toy
    if task == prev.SPECIAL:
        x, y, test, yt, tr, val = million.panel.load()
    else:
        x, y, test, yt, tr, val = old.race.inputs(task, old.locked(False)[0]["data"][task])
    gc.collect()
    m = BranchTableBoost(n_estimators=prev.LIMIT, random_state=seed, local=local)
    _, cpu, _ = million.TIMED(m.fit, x, y, validation_indices=val)
    peak = old.large.peak_mib()
    raw, pred, _ = million.TIMED(m.decision_function, test)
    (base, phi), cost, _ = million.TIMED(m.explain, test[:8], reference=x[0], groups=np.arange(x.shape[1]))
    return dict(task=task, model=name, weights=m.weights_.tolist(), rounds=m.rounds_.tolist(),
                evaluated=list(map(len, m.validation_curves_)), curves_hash=old.digest(*m.validation_curves_),
                **million.bench.previous.metrics(raw, yt), raw_hash=old.digest(raw), phi_hash=old.digest(phi),
                cpu=cpu, predict=pred, rss=peak, explain=cost, error=float(abs(base+phi.sum(1)-raw[:8]).max()),
                design=old.digest(x, y, test, yt, tr, val), **structure(m))


def fit(job):
    p = subprocess.run([sys.executable, "-m", "research.branch156.run", "--task", *job],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{job} failed {p.stderr[-2000:]}")
    print(*job, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def tables(rows):
    results, details = [], []
    designs = {r["task"]: r["design"] for r in old.race.read(prev.OUT/"runs.jsonl")}
    for job, r in zip(jobs(), rows, strict=True):
        t, name = job
        if ((t, name) != (r["task"], r["model"]) or r["evaluated"] != [prev.LIMIT]*6
                or not 1 <= min(r["rounds"]) <= max(r["rounds"]) <= prev.LIMIT
                or abs(sum(r["weights"])-1) > 1e-10 or designs[t] != r["design"]
                or not 0 <= r["logloss"] < np.inf or not 0 <= r["error"] < 1e-8):
            raise ValueError("Changed design or bad model")
        results.append(dict(task=t, model=name, steps=sum(r["rounds"]), peak=r["rss"], fit=r["cpu"],
                            predict=r["predict"], **{k: r[k] for k in ("logloss", "brier", "auc")}))
        levels = r["structure"]
        if (len(levels) != 6 or not 0 <= r["weighted"] <= 1.+1e-12
                or any(not 0 <= v["continued"] <= v["different"] <= v["levels"] <= 5*n
                       or (name == "shared" and v["different"])
                       for v, n in zip(levels, r["rounds"], strict=True))):
            raise ValueError("Invalid maps")
        details.append(dict(task=t, model=name, error=r["error"], weighted=r["weighted"],
                            **{k: sum(v[k] for v in levels) for k in ("levels", "different", "continued")}))
    controls = pd.read_csv(prev.OUT/"tasks.csv", float_precision="round_trip")
    controls = controls[controls.model.isin(("mixed", *old.LIBS))].drop(columns="rank")
    tasks = pd.concat([pd.DataFrame(results), controls], ignore_index=True)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).agg(
        {**dict.fromkeys(("logloss", "auc", "brier", "rank"), "mean"), "fit": "sum", "predict": "sum", "peak": "max"})
    matrix = tasks.pivot(index="task", columns="model", values="logloss")
    effects = pd.DataFrame([dict(reference=m, **million.bench.previous.paired(matrix.local, matrix[m], .95))
                            for m in ("shared", "mixed", *old.LIBS)])
    return dict(tasks=tasks, means=means, contrasts=effects, geometry=pd.DataFrame(details))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--task":
        print(source.encode(measure(*sys.argv[2:])).decode().strip())
    else:
        source.run(OUT, signature, jobs, fit, tables)
