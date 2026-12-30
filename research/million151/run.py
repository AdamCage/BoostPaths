"""151. Run the same short six-path budget at one million training rows."""
import gc
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from research.scale135 import run as old
from research.joint115 import run as series
from research.holdout100 import bench
from boostpaths.streamed import StreamedTableBoost
from boostpaths.table_snapshot import TableSnapshot
import numpy as np
import pandas as pd

from . import panel


OUT = Path("results/151")
SEED = panel.SEED
LIMIT = 48
METHODS = ("streamed", *old.LIBS)
TIMED = old.race.timed


def jobs():
    return list(METHODS)


def signature():
    files = ("research/million151/run.py", "research/million151/plan.md", "research/million151/panel.py",
             "src/boostpaths/table_snapshot.py", "src/boostpaths/compiled.py", "src/boostpaths/streamed.py",
             "research/joint115/run.py", "research/holdout100/bench.py", "research/hybrid071/baselines.py",
             "research/search083/run.py", "results/142/manifest.json", "env/regularization/uv.lock")
    design = panel.details()
    settings = {k: bench.configs(k, design["inner"], SEED) for k in old.LIBS}
    settings["streamed"] = StreamedTableBoost(n_estimators=LIMIT, random_state=SEED).get_params()
    if design["inner"]+design["valid"] < 10**6 or bench.baselines.PATIENCE != 50:
        raise ValueError("Invalid scale design")
    return dict(data=design, methods=jobs(), limit=LIMIT, settings=settings,
                env=old.race.environment(), files={f: series.hash_file(f) for f in files})


def train(name, x, y, tr, val, cap):
    if name == "streamed":
        model = StreamedTableBoost(n_estimators=cap, random_state=SEED).fit(x, y, validation_indices=val)
        return model, dict(weights=model.weights_.tolist(), rounds=model.rounds_.tolist(),
                           evaluated=list(map(len, model.validation_curves_)),
                           curves_hash=bench.run.digest(*model.validation_curves_))
    with patch.object(bench.baselines, "MAX_ROUNDS", cap):
        return bench.fit(name, x, y, tr, val, SEED)


def measure(name):
    if name not in METHODS or signature() != json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs or unknown method")
    toy = np.random.default_rng(42).standard_normal((300, 16))
    warm, _ = train(name, toy, np.arange(300) % 2, np.arange(60, 300), np.arange(60), 3)
    warm.decision_function(toy[:8])
    if name == "streamed":
        TableSnapshot().capture(warm).decision_function(toy[:8])
        warm.explain(toy[:4])
    del warm, toy
    x, y, test, yt, tr, val = panel.load()
    gc.collect()
    rss = {"pre": old.large.peak_mib()}
    (m, info), sec, wall = TIMED(train, name, x, y, tr, val, LIMIT)
    rss["fit"] = old.large.peak_mib()
    raw, pred, elapsed = TIMED(m.decision_function, test)
    rss["prediction"] = old.large.peak_mib()
    row = dict(model=name, **info, **bench.previous.metrics(raw, yt), raw_hash=old.digest(raw),
               rss=rss, cpu=dict(fit=sec, wall=wall), predict=dict(cpu=pred, wall=elapsed))
    if name == "streamed":
        snap, pack, _ = TIMED(TableSnapshot(budget=1e-6).capture, m)
        small, cost, duration = TIMED(snap.decision_function, test)
        base, phi = m.explain(test[:8], reference=x[0])
        base2, phi2 = snap.explain(test[:8], reference=x[0])
        error = max(abs(base+phi.sum(1)-raw[:8]).max(), abs(base2+phi2.sum(1)-small[:8]).max())
        row.update(radius=snap.radius_, paths=len(snap.retained_), logit_error=float(abs(raw-small).max()),
                   phi_error=float(abs(phi-phi2).max()), error=float(error), snapshot=old.digest(phi, phi2, small))
        row["predict"].update(pack=pack, compressed=cost, seconds=duration)
    return row


def fit(name):
    p = subprocess.run([sys.executable, "-m", "research.million151.run", "--task", name],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{name} failed {p.stderr[-2000:]}")
    print(name, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def tables(rows):
    results = []
    for name, row in zip(METHODS, rows, strict=True):
        if (row["model"] != name or row["evaluated"] != [LIMIT]*6 or len(row["weights"]) != 6
                or len(row["rounds"]) != 6 or not 1 <= min(row["rounds"]) <= max(row["rounds"]) <= LIMIT
                or min(row["weights"]) < 0 or abs(sum(row["weights"])-1) > 1e-10
                or not 0 <= row["logloss"] < np.inf or not 0 <= row["auc"] <= 1):
            raise ValueError("Unexpected fit")
        if name == "streamed":
            r = row["radius"]
            if not (0 <= r <= 1e-6 and 0 <= row["logit_error"] <= r+1e-9
                    and 0 <= row["phi_error"] <= 2*r+1e-9 and 0 <= row["error"] <= 1e-9):
                raise ValueError("Exceeded snapshot tolerance")
        results.append(dict(model=name, logloss=row["logloss"], brier=row["brier"], auc=row["auc"],
                            steps=sum(row["rounds"]), fit_cpu=row["cpu"]["fit"], seconds=row["cpu"]["wall"],
                            peak_mib=row["rss"]["fit"], predict_cpu=row["predict"]["cpu"],
                            compressed_cpu=row["predict"].get("compressed", np.nan)))
    return dict(means=pd.DataFrame(results))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--task":
        print(series.encode(measure(sys.argv[2])).decode().strip())
    else:
        series.run(OUT, signature, jobs, fit, tables)
