"""145. Isolated held-out validation streaming and inference costs."""
import gc
import json
from pathlib import Path
import subprocess
import sys

from research.scale135 import run as old
from research.joint115 import run as series
from boostpaths.streamed import StreamedTableBoost, BLOCK
from boostpaths.table_snapshot import TableSnapshot
import numpy as np
import pandas as pd


OUT = Path("results/145")
TIMED, DIGEST = old.race.timed, old.digest
BUDGET = 1e-6
METHODS = ("python", "packed", "bounded")


def signature():
    cfg, stamp = old.locked(True)
    if old.checksums() != json.loads((old.ROOT/"checksums.json").read_bytes()):
        raise ValueError("Changed historical archive")
    model = StreamedTableBoost(random_state=old.SEED)
    if model.get_params() != cfg["model"]:
        raise ValueError("Changed settings")
    paths = ["research/scale145/run.py", "research/scale145/plan.md",
             "research/joint115/run.py", "results/135/checksums.json", "src/boostpaths/compiled.py",
             "src/boostpaths/streamed.py", "src/boostpaths/table_snapshot.py"]
    return dict(order=cfg["order"], archive=stamp, budget=BUDGET, block=BLOCK,
                files={p: series.hash_file(p) for p in paths})


def jobs():
    return json.loads((OUT/"protocol.json").read_bytes())["order"]


def source():
    return {r["task"]: r for r in old.race.read(old.ROOT/"runs.jsonl")}


def measure(task):
    cfg = old.locked(True)[0]
    x, y, test, yt, tr, val = old.race.inputs(task, cfg["data"][task])
    toy = np.random.default_rng(41).normal(size=(256, 16))
    warm = StreamedTableBoost(n_estimators=5, random_state=41)
    warm.fit(toy, np.arange(256) % 2, validation_indices=np.arange(50))
    TableSnapshot().capture(warm).decision_function(toy[:8])
    warm.decision_function(toy[:8])
    warm.explain(toy[:2], reference=toy[0])
    del warm, toy
    gc.collect()
    m = StreamedTableBoost(random_state=old.SEED)
    rss = {"pre": old.large.peak_mib()}
    _, cpu, elapsed = TIMED(m.fit, x, y, validation_indices=val)
    rss["fit"] = old.large.peak_mib()
    ref = source()[task]
    curves = m.validation_curves_
    if (m.rounds_.tolist() != ref["rounds"] or DIGEST(*curves) != ref["curves_hash"]
            or DIGEST(*m.conditional_) != ref["conditional_hash"]
            or old.large.identity(x, y, test, yt, tr, val) != cfg["data"][task]):
        raise ValueError("Historical training paths changed")
    old_raw = sum(w*p.decision_function(test) for w, p in zip(ref["weights"], m.estimators_, strict=True))
    if DIGEST(old_raw) != ref["raw_hash"]:
        raise ValueError("Historical prediction mismatch")
    models = {"python": m}
    costs = {"fit": cpu, "elapsed": elapsed, "python": 0.}
    for name, budget in (("packed", 0.), ("bounded", BUDGET)):
        models[name], costs[name], _ = TIMED(TableSnapshot(budget=budget).capture, m)
    rss["snapshots"] = old.large.peak_mib()
    raw, timing, explain, records = {}, {}, {}, {}
    for name in (*METHODS, *METHODS[::-1]):
        z, sec, wall = TIMED(models[name].decision_function, test)
        if name in raw and not np.array_equal(z, raw[name]):
            raise ValueError("Non-deterministic snapshot")
        raw[name] = z
        timing[name] = (np.array(timing.get(name, [0., 0.]))+.5*np.array([sec, wall])).tolist()
    for name, model in models.items():
        z = raw[name]
        (base, phi), sec, _ = TIMED(model.explain, test[:8], reference=x[0], groups=np.arange(x.shape[1]))
        explain[name] = sec
        if name == "python":
            original = phi
        records[name] = dict(paths=len(model.estimators_), steps=int(sum(model.rounds_)),
                             radius=getattr(model, "radius_", 0.), raw_hash=DIGEST(z), phi_hash=DIGEST(phi),
                             reconstruction=float(abs(base+phi.sum(1)-z[:8]).max()),
                             phi_difference=float(abs(original-phi).max()),
                             difference=float(abs(z-raw["python"]).max()), **old.race.bench.previous.metrics(z, yt))
    return dict(task=task, records=records, rss=rss, cpu=costs, predict=timing, explain=explain,
                scores_bytes=8*sum(map(len, curves))*2*m.pairs, curves_hash=DIGEST(*curves),
                archive_hash=DIGEST(old_raw), archive_error=float(abs(old_raw-raw["python"]).max()),
                weight_error=float(abs(np.array(ref["weights"])-m.weights_).max()))


def fit(task):
    p = subprocess.run([sys.executable, "-m", "research.scale145.run", "--task", task],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{task} failed {p.stderr[-2000:]}")
    print(task, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def tables(rows):
    if [r["task"] for r in rows] != jobs():
        raise ValueError("Incomplete scale panel")
    previous, costs, results = source(), [], []
    for r in rows:
        t = r["task"]
        ref = previous[t]
        if (r["curves_hash"] != ref["curves_hash"] or r["archive_hash"] != ref["raw_hash"]
                or r["weight_error"] > 1e-10 or r["archive_error"] > 1e-9):
            raise ValueError("Validation mismatch")
        rec = r["records"]
        costs.append(dict(task=t, n_train=ref["n_train"], n_valid=ref["n_train"]-ref["n_inner"],
                          old_cpu=ref["cpu"], fit_cpu=r["cpu"]["fit"], old_mib=ref["fit_peak_mib"],
                          peak_mib=r["rss"]["fit"], storage_mib=r["scores_bytes"]/old.MIB,
                          old_storage_mib=ref["trace_bytes"]/old.MIB, old_match=r["archive_hash"] == ref["raw_hash"],
                          weight_error=r["weight_error"], logit_error=r["archive_error"]))
        for name in METHODS:
            z = rec[name]
            b = z["radius"]
            if (not 0 <= b <= (BUDGET if name == "bounded" else 0)
                    or not 0 <= z["difference"] <= b+1e-9 or not 0 <= z["phi_difference"] <= 2*b+1e-9
                    or not 0 <= z["reconstruction"] <= 1e-9
                    or not abs(z["logloss"]-rec["python"]["logloss"]) <= b+1e-9):
                raise ValueError("Numerical tolerance exceeded")
            results.append(dict(task=t, model=name, **{k: v for k, v in z.items() if not k.endswith("hash")},
                                pack_cpu=r["cpu"][name], predict_cpu=r["predict"][name][0],
                                predict=r["predict"][name][1], explain_cpu=r["explain"][name]))
    scores = pd.DataFrame(results)
    means = scores.groupby("model", sort=False).agg(
        {**dict.fromkeys(("logloss", "brier", "auc"), "mean"),
         **dict.fromkeys(("paths", "steps", "pack_cpu", "predict_cpu", "predict", "explain_cpu"), "sum"),
         **dict.fromkeys(("radius", "difference", "phi_difference", "reconstruction"), "max")})
    means["speedup"] = means.loc["python", "predict_cpu"]/means.predict_cpu
    return dict(tasks=scores, means=means.reset_index(), storage=pd.DataFrame(costs))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--task":
        print(series.encode(measure(sys.argv[2])).decode().strip())
    else:
        series.run(OUT, signature, jobs, fit, tables)
