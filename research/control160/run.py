"""160. Equal maximum support and three external controls for study 159."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from boostpaths import duo_table as duo
from research.holdout100 import bench
from research.order159 import run as pilot
import numpy as np
import pandas as pd
from scipy.stats import t


source = pilot.source
OUT = Path("results/160")
EXTRA = ("axis5", "catboost", "lightgbm", "xgboost")


def extend(setting):
    sizes = list(setting[0])
    i = len(sizes)-1-sizes[::-1].index(4)
    sizes[i:i+1] = [2, 2]
    return (tuple(sizes), *setting[1:])


FIVE = tuple(extend(x) if i in (2, 4, 5) else x for i, x in enumerate(duo.PATHS))


def signature():
    reg = json.loads((pilot.OUT/"protocol.json").read_bytes())
    if pilot.signature() != reg:
        raise ValueError("Changed original pilot")
    files = ("research/control160/run.py", "research/control160/plan.md", "research/holdout100/bench.py",
             "research/hybrid071/baselines.py", "research/search083/run.py",
             "results/159/protocol.json", "results/159/runs.jsonl")
    return dict(methods=list(EXTRA), axis5=json.loads(source.encode(FIVE)), limit=pilot.LIMIT,
                env=bench.previous.environment(), sources={p: source.hash_file(p) for p in files})


def jobs():
    return [(w, law, s, m) for w in pilot.WIDTHS for law in pilot.LAWS for s in pilot.SEEDS for m in EXTRA]


def fit(job):
    w, law, seed, name = job
    x, p, u = pilot.population(w, law)
    rng = np.random.default_rng([seed, w])
    i = rng.integers(len(p), size=pilot.N)
    y = (rng.random(pilot.N) < p[i]).astype(int)
    tr, va = np.arange(pilot.N//4, pilot.N), np.arange(pilot.N//4)
    start = time.process_time()
    if name == "axis5":
        with patch.object(duo, "PATHS", FIVE):
            m = duo.DuoTableBoost(n_estimators=pilot.LIMIT, random_state=seed, mode="duo")
            m.fit(x[i], y, validation_indices=va)
        info = dict(rounds=m.rounds_.tolist(), weights=m.weights_.tolist(),
                    evaluated=list(map(len, m.validation_curves_)), curves_hash=source.digest(*m.validation_curves_))
    else:
        with patch.object(bench.baselines, "MAX_ROUNDS", pilot.LIMIT):
            m, info = bench.fit(name, x[i], y, tr, va, seed)
    cpu = time.process_time()-start
    f = m.decision_function(x)
    if name == "axis5":
        a, phi = m.explain(x[:8], reference=x[-1])
        info["error"] = float(abs(a+phi.sum(1)-f[:8]).max())
    return dict(width=w, law=law, seed=seed, model=name, logloss=pilot.risk(f, p), cpu=cpu,
                coefficient=float(np.mean(f*u)), design=source.digest(i, y, x, p), raw=source.digest(f), **info)


def tables(rows):
    past = list(map(json.loads, (pilot.OUT/"runs.jsonl").read_bytes().splitlines()))
    block = {(r["width"], r["law"], r["seed"]): r for r in past if r["model"] == "grid"}
    for key, r in zip(jobs(), rows, strict=True):
        parent = block[key[:3]]
        if (key != tuple(r[k] for k in ("width", "law", "seed", "model"))
                or r["design"] != parent["design"] or r["evaluated"] != [pilot.LIMIT]*6
                or not 1 <= min(r["rounds"]) <= max(r["rounds"]) <= pilot.LIMIT
                or not 0 <= r.get("error", 0) < 1e-10
                or not parent["bayes"]-1e-12 <= r["logloss"] < np.inf):
            raise ValueError(("Invalid fit", key))
    frame = pd.DataFrame(past+rows)
    means = []
    for (w, law, model), data in frame.groupby(["width", "law", "model"]):
        gap = np.array([block[w, law, s]["logloss"]-v for s, v in zip(data.seed, data.logloss, strict=True)])
        radius = t.ppf(.975, len(gap)-1)*gap.std(ddof=1)/np.sqrt(len(gap))
        means.append(dict(width=w, law=law, model=model, logloss=data.logloss.mean(),
                          coefficient=data.coefficient.mean(), delta=gap.mean(), low=gap.mean()-radius,
                          high=gap.mean()+radius, wins=int(sum(gap < -1e-12)), losses=int(sum(gap > 1e-12))))
    return dict(means=pd.DataFrame(means))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
