"""157. Paired routing policies and direct bivariate gates."""
import gc
import json
from pathlib import Path
import subprocess
import sys

from research.partition155 import run as prev
from research.branch156 import run as branch
from boostpaths.duo_table import DuoTableBoost, GridTree, PAIRS
import numpy as np
import pandas as pd


OUT = Path("results/157")
ARMS = ("duo", "grid", "screened")
source, million, old = prev.source, prev.million, prev.OLD


def signature():
    cfg = branch.signature()
    if cfg != json.loads((branch.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed benchmark")
    files = ("research/duo157/plan.md", "research/duo157/run.py", "src/boostpaths/duo_table.py",
             "results/156/protocol.json", "results/156/runs.jsonl", "results/156/tasks.csv")
    return dict(order=cfg["order"], settings=json.loads(source.encode(PAIRS)),
                params=DuoTableBoost().get_params(), limit=prev.LIMIT,
                files={p: source.hash_file(p) for p in files})


def jobs():
    names = json.loads((OUT/"protocol.json").read_bytes())["order"]
    return [(t, a) for t in names for a in ARMS]


def structure(m):
    info, ratios = [], []
    for _, _, _, tables in m.estimators_:
        n, joint, extra, rejected = 0, 0, 0, 0
        for tree in tables:
            n += len(tree.gates)
            if isinstance(tree, GridTree):
                rejected += tree.rejected
                for i, (_, k, _, _) in enumerate(tree.gates):
                    joint += int(k >= 0)
                    extra += int(k >= 0 and i+1 < len(tree.gates))
        ratios.append(joint/len(tables))
        info.append(dict(levels=n, joint=joint, continued=extra, rejected=rejected))
    return dict(structure=info, weighted=float(m.weights_ @ ratios), local=float(m.weights_[1::2].sum()))


def measure(task, name):
    seed = million.SEED if task == prev.SPECIAL else old.SEED
    toy = np.random.default_rng(42).standard_normal((300, 16))
    warm = DuoTableBoost(n_estimators=3, mode=name).fit(toy, np.arange(300) % 2)
    warm.explain(toy[:4])
    warm.decision_function(toy[:4])
    del warm, toy
    if task == prev.SPECIAL:
        x, y, test, yt, tr, val = million.panel.load()
    else:
        x, y, test, yt, tr, val = old.race.inputs(task, old.locked(False)[0]["data"][task])
    gc.collect()
    m = DuoTableBoost(n_estimators=prev.LIMIT, random_state=seed, mode=name)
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
    p = subprocess.run([sys.executable, "-m", "research.duo157.run", "--task", *job],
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
                or any(not 0 <= v["continued"] <= v["joint"] <= n or v["levels"] > 4*n
                       or (name == "duo" and v["joint"]) or (name != "screened" and v["rejected"])
                       for v, n in zip(levels, r["rounds"], strict=True))):
            raise ValueError("Invalid maps")
        details.append(dict(task=t, model=name, error=r["error"], weighted=r["weighted"], local=r["local"],
                            **{k: sum(v[k] for v in levels) for k in ("levels", "joint", "continued", "rejected")}))
    controls = pd.read_csv(branch.OUT/"tasks.csv", float_precision="round_trip")
    controls = controls[controls.model.isin(("local", "shared", *old.LIBS))].drop(columns="rank")
    tasks = pd.concat([pd.DataFrame(results), controls], ignore_index=True)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).agg(
        {**dict.fromkeys(("logloss", "auc", "brier", "rank"), "mean"), "fit": "sum", "predict": "sum", "peak": "max"})
    matrix = tasks.pivot(index="task", columns="model", values="logloss")
    effects = pd.DataFrame([dict(model=a, reference=m, **million.bench.previous.paired(matrix[a], matrix[m], .95))
                            for a in ARMS for m in (*ARMS, "local", "shared", *old.LIBS) if a != m])
    return dict(tasks=tasks, means=means, contrasts=effects, geometry=pd.DataFrame(details))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--task":
        print(source.encode(measure(*sys.argv[2:])).decode().strip())
    else:
        source.run(OUT, signature, jobs, fit, tables)
