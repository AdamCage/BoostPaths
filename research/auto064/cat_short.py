"""One warm-up and nine paired B=64/128 short pilots. Public dev repeat zero."""

import time

import numpy as np
from cat64 import fit
from cat_pilot import StratifiedKFold, study
from threadpoolctl import threadpool_limits

TASKS = (
    "cleveland",
    "ctg",
    "wdbc",
    "sonar",
    "diabetes",
    "hcv",
    "adult",
    "haberman",
    "chess",
)


def measure(job, b):
    _, name, _, _, x, y, tr, te, folds, seed = job
    train = tr[:b]
    if b == 64:
        folds = list(
            StratifiedKFold(3, shuffle=True, random_state=seed).split(
                x[train], y[train]
            )
        )
    start = time.perf_counter()
    model = fit(x[train], y[train], folds, seed, "short")
    elapsed = (time.perf_counter() - start) * 1000
    assert model.fit_count_ == 4 and model.iterations_ == 48
    z = model.decision_function(x[te])
    score = study.metrics(y[te], z)["loss"]
    print(name, b, "ms", round(elapsed, 2), "loss", round(score, 6), flush=True)
    return elapsed, score


def main():
    dev = {
        j[1]: j
        for j in study.jobs("development")
        if j[2] == 0 and j[1] in (*TASKS, "liver")
    }
    print("warm-up")
    measure(dev["liver"], 128)
    results = {64: [], 128: []}
    for i, name in enumerate(TASKS):
        for b in (64, 128) if i % 2 == 0 else (128, 64):
            results[b].append(measure(dev[name], b))
    for b, data in results.items():
        seconds, loss = np.array(data).T
        print(
            b,
            "median/p90/max ms",
            np.percentile(seconds, [50, 90, 100]),
            "over_40ms",
            sum(seconds > 40),
            "loss",
            loss.mean(),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
