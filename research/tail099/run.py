"""Verify the composition of 097 and 098 on the known 092 cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from pathlib import Path
import time

from research.tail098 import run as source
from boostpaths.tail import TailBoost
from boostpaths.retention import agreement, retention, select_rows, smooth
import numpy as np
import pandas as pd

OUT = Path("results/099")
TASKS = ("airservice", "vehicleloan", "motorcycle", "kickfund")
ARMS = ("constant", "decay", "off")


def shrinkage(arm, n):
    if arm not in ARMS:
        raise ValueError(arm)
    return {"constant": .05, "off": 0., "decay": .05*(16384/n)**2}[arm]


def fit(task, arm=None):
    x, y, test, yt = source.load(task)
    seed = source.old.large.SEED
    train, val = source.old.bench.previous.split(x, y, seed)
    if len(train) <= 16384:
        raise ValueError("Expected a large task")
    begin = time.process_time()
    params = dict(random_state=seed, temperature=.5, blend=.5, disagreement=0., large=True)
    if arm is not None:
        params.update(shrink=shrinkage(arm, len(y)), large_shrink="constant")
    else:
        params.update(shrink=0.)
    m = TailBoost(**params).fit(x, y, validation_indices=val)
    cpu = time.process_time()-begin
    if arm is None:
        rows = select_rows(x)
        score, signal = agreement(m.estimators_, rows)
    results = []
    for a in ((arm,) if arm is not None else ARMS):
        strength = shrinkage(a, len(y))
        candidate = copy(m)
        if arm is None and strength > 0:
            # Smoothing reassigns tree arrays. Copy the enclosing objects only.
            paths = []
            for path in m.estimators_:
                fitted = copy(path)
                fitted.steps_ = []
                for step in path.steps_:
                    s = copy(step)
                    s.tree = copy(step.tree)
                    fitted.steps_.append(s)
                paths.append(fitted)
            candidate.estimators_ = paths
            smooth(paths, rows, retention(score, signal, 0., strength))
        raw = candidate.decision_function(test)
        base, phi = candidate.explain(test[:6], reference=x[0])
        np.testing.assert_allclose(base+phi.sum(axis=1), raw[:6], atol=1e-10, rtol=0.)
        results.append(dict(task=task, arm=a, shrink=strength, shared_cpu=cpu,
                            gap=m.gap_, iterations=m.n_iter_, sixth=m.weights_[-1],
                            rounds=m.rounds_[-1], **source.old.bench.metrics(raw, yt)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    file = OUT/"tasks.csv"
    if args.build or args.replay:
        source.check()
        source.old.bench.warm()
        jobs = [(t, a) for t in TASKS for a in ARMS] if args.replay else [(t, None) for t in TASKS]
        with ProcessPoolExecutor(min(args.workers, len(jobs)), initializer=source.old.bench.warm) as pool:
            futures = [pool.submit(fit, *j) for j in jobs]
            for i, done in enumerate(as_completed(futures)):
                row = done.result()[0]
                print(i+1, len(futures), row["task"], row["arm"], flush=True)
            data = pd.DataFrame([r for f in futures for r in f.result()])
        if args.build:
            file.write_bytes(data.to_csv(index=False, lineterminator="\n").encode())
        else:
            pd.testing.assert_frame_equal(data.drop(columns="shared_cpu"),
                                          pd.read_csv(file).drop(columns="shared_cpu"),
                                          rtol=0., atol=1e-11)
    data = pd.read_csv(file)
    if list(zip(data.task, data.arm)) != [(t, a) for t in TASKS for a in ARMS]:
        raise ValueError("Incomplete fits")
    means = data.groupby("arm")[["logloss", "brier", "auc"]].mean().sort_values("logloss")
    blob = means.to_csv(lineterminator="\n", float_format="%.12g").encode()
    if args.build:
        (OUT/"means.csv").write_bytes(blob)
    elif blob != (OUT/"means.csv").read_bytes():
        raise ValueError("Summary mismatch")
    print(means.round(6).to_string())


if __name__ == "__main__":
    main()
