"""Development only. All 53 sources and first splits are from 076."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

from research.fast076 import pilot
from research.sparse072 import panel, run
from research.external074 import panel as more
from research.time073.budget import metrics
from boostpaths.compact import CompactBoost
import numpy as np
import pandas as pd


VARIANTS = {
    "base": {}, "flat": {"cost": 0.}, "short": {"cost": .6},
    "local2": {"width": 2}, "none": {"pool": "none"}, "one": {"pool": "hybrid"},
    "dense": {"dense": True}, "strict": {"penalty": 2.04},
    "small": {"radius": .14}, "tree": {"hybrid": False},
}
FOLLOW = {
    "refit": {"extra": 1.}, "honest": {"extra": 3.},
    "late": {"drift": 1.6}, "adaptive": {"extra": 1., "drift": 1.6},
    "early": {"extra": 1., "drift": 2.2, "penalty": .5},
    "ridge": {"extra": 1., "drift": 1.6, "dense": True},
    "tight": {"extra": 1., "drift": 1.6, "width": 2},
    "blend": {"extra": 1., "pool": "hybrid", "cost": 0., "drift": 1.6},
}
THRESHOLD = {
    "move": {"refine": True},
    "move_refit": {"refine": True, "extra": 1.},
    "move_strict": {"refine": True, "extra": 1., "penalty": 1.6},
    "move_decay": {"refine": True, "extra": 1., "penalty": .5, "drift": 2.2},
    "move_ridge": {"refine": True, "extra": 1., "dense": True},
    "raw_ridge": {"refine": False, "extra": 1., "dense": True},
}
ROOT = Path("results/085")


def work(task, seed, name):
    loader = more if seed == 74011 else panel
    x, y, test, yt = loader.load_split(task, seed)
    train, val = run.run.inner_split(x, seed)
    start, wall = time.process_time(), time.perf_counter()
    if name in VARIANTS:
        settings = {"pool":"both", "extra":0., "drift":0., "penalty":.9, "dense":False,
                    "width":4, "cost":.25, "radius":.35, "refine":False, **VARIANTS[name]}
    else:
        settings = {"pool":"none", "extra":0., "drift":0., "penalty":.9, "dense":False,
                    "width":4, "cost":.25, "radius":.35, "refine":False, **(FOLLOW | THRESHOLD)[name]}
    m = CompactBoost(random_state=seed, **settings).fit(x, y, validation_indices=val)
    cpu, elapsed = time.process_time() - start, time.perf_counter() - wall
    steps = m.estimators_[1].steps_
    scores = metrics(m.decision_function(test), yt)
    # Development diagnostic only. Encoded columns and the training mean as reference.
    rows = test[:24]
    base, phi = m.explain(rows)
    np.testing.assert_allclose(base+phi.sum(axis=1), m.decision_function(rows), atol=1e-10, rtol=0)
    mass = np.cumsum(np.sort(np.abs(phi), axis=1)[:, ::-1], axis=1)
    count = np.where(mass[:, -1] > 1e-12, 1+(mass < .9*mass[:, -1:]).sum(axis=1), 0)
    return dict(task=task, seed=seed, model=name, cpu=cpu, wall=elapsed, f90=count.mean()/x.shape[1],
                features=x.shape[1], n=len(x), probes=sum(s.searched for s in steps),
                accepted=sum(s.challenger is not None for s in steps),
                length=len(steps), weight=m.weights_[1], **scores)


def warm():
    pilot.warm()
    x = np.random.default_rng(42).normal(size=(200, 8))
    m = CompactBoost(n_estimators=6).fit(x, x[:, 0] > 0)
    m.explain(x[:2])
    CompactBoost(n_estimators=3, refine=True, pool="none", extra=1.).fit(x, x[:, 0] > 0)


def jobs(follow=False, threshold=False):
    previous = pd.read_csv("results/076/tuning.csv")
    order = previous.groupby(["task", "seed"]).cpu.max().sort_values(ascending=False)
    variants = THRESHOLD if threshold else FOLLOW if follow else VARIANTS
    return [(t, int(s), m) for t, s in order.index for m in variants]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--threshold", action="store_true")
    args = parser.parse_args()
    saved = ROOT / ("threshold.csv" if args.threshold else "follow.csv" if args.follow else "tuning.csv")
    if args.build or args.replay:
        warm()
        with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
            futures = [pool.submit(work, *j) for j in jobs(args.follow, args.threshold)]
            for i, f in enumerate(as_completed(futures)):
                f.result()
                if i % 30 == 0:
                    print(i+1, len(futures), flush=True)
            table = pd.DataFrame([f.result() for f in futures]).sort_values(["seed", "task", "model"])
        if args.build:
            table.to_csv(saved, index=False, lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(table.drop(columns=["cpu", "wall"]).reset_index(drop=True),
                                          pd.read_csv(saved).drop(columns=["cpu", "wall"]), atol=1e-11)
    table = pd.read_csv(saved)
    if sorted(zip(table.task, table.seed, table.model)) != sorted(jobs(args.follow, args.threshold)):
        raise ValueError("Incomplete pilot")
    prev = pd.read_csv("results/076/tuning.csv")
    ref = prev[prev.model.isin(["softbox", "trees"])].drop(columns=["count"])
    all_rows = pd.concat([table, ref.rename(columns={"count":"accepted"})], ignore_index=True)
    stats = all_rows.groupby("model").mean(numeric_only=True).sort_values("logloss")
    print(stats.round(6).to_string())


if __name__ == "__main__":
    main()
