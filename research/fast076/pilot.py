"""Development only. All tables have been used in 072 or 074."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

from research.sparse072 import panel, run
from research.external074 import panel as more
from research.time073.budget import metrics
from boostpaths.pulse import PulseBoost
import numpy as np
import pandas as pd


VARIANTS = {
    "box": {}, "add": {"rule": "add"}, "line": {"rule": "line"},
    "small": {"radius": 0.07}, "strict": {"penalty": 2.04},
    "softbox": {"penalty": 0.9}, "fixed": {"adaptive": False, "max_gap": 8},
    "trees": None, "sparse": None,
}
OUT = Path("results/076")


def work(task, seed):
    loader = more if seed == 74011 else panel
    x, y, test, yt = loader.load_split(task, seed)
    train, val = run.run.inner_split(x, seed)
    rows = []
    for name in np.random.default_rng(seed + len(x)).permutation(list(VARIANTS)):
        options = VARIANTS[name]
        start, wall = time.process_time(), time.perf_counter()
        if options is None:
            m, _ = run.ours(name, x, y, train, val, seed)
        else:
            settings = {"penalty": 1.6, **options}
            m = PulseBoost(random_state=seed, **settings).fit(x, y, validation_indices=val)
        cpu, elapsed = time.process_time() - start, time.perf_counter() - wall
        steps = m.estimators_[1].steps_
        rows.append(dict(task=task, seed=seed, model=name, cpu=cpu, wall=elapsed,
                         probes=sum(getattr(s, "searched", name != "trees") for s in steps),
                         count=sum(s.challenger is not None for s in steps),
                         length=len(steps), weight=m.weights_[1],
                         **metrics(m.decision_function(test), yt)))
    return rows


def warm():
    run.run.warm()
    x = np.random.default_rng(42).normal(size=(200, 8))
    PulseBoost(n_estimators=4).fit(x, x[:, 0] > 0)


if __name__ == "__main__":
    warm()
    jobs = [(t, 72041) for t in panel.tasks()[::3]] + [(t, 74011) for t in more.tasks()]
    with ProcessPoolExecutor(12, initializer=warm) as pool:
        futures = [pool.submit(work, *job) for job in jobs]
        rows = []
        for f in as_completed(futures):
            rows.extend(f.result())
            print(len(rows), rows[-1]["task"], flush=True)
    table = pd.DataFrame(rows).sort_values(["seed", "task", "model"])
    table.to_csv(OUT / "tuning.csv", index=False, lineterminator="\n")
    print(table.groupby("model").mean(numeric_only=True).sort_values("logloss").to_string())
