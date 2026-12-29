"""Single-process follow-up benchmark, as specified in dev_timing.md."""

import argparse
from time import process_time

from dev_controls import (
    HERE,
    np,
    pd,
    perf_counter,
    save,
    study,
    threadpool_limits,
    vector_hash,
)
from dev_models import estimator


def verify(d):
    models = study.read(HERE / "dev_models.csv")
    task_order = models.task.drop_duplicates().tolist()[::3]
    key = ["task", "repeat", "model", "seed", "raw_hash", "cal_hash"]
    assert len(d) == 140 and set(d.task) == set(task_order) and len(task_order) == 14
    assert set(d.model) == {"Gate", "Early"} and set(d.trial) == set(range(5))
    assert not d.duplicated(["task", "model", "trial"]).any()
    assert len(d.merge(models[models.fallback == 0], on=key, validate="m:1")) == len(d)
    assert (d[["seconds", "cpu_seconds"]] > 0).all().all()
    for metric in ("seconds", "cpu_seconds"):
        pivot = d.groupby(["task", "model"])[metric].median().unstack()
        print(
            metric,
            pivot.median().to_dict(),
            "median paired Gate / Early",
            (pivot.Gate / pivot.Early).median(),
        )


def timed(job, trial, name, first):
    _, task, r, _, x, y, tr, te, folds, seed = job
    x, y, xt = x[tr], y[tr], x[te]
    start_cpu = process_time()
    start = perf_counter()
    obj = estimator(name, seed).fit(x, y, folds=folds)
    z = obj.raw_margin(xt)
    a, b = obj.coef_
    cal = a * z + b
    seconds = perf_counter() - start
    cpu = process_time() - start_cpu
    return {
        "task": task,
        "repeat": r,
        "seed": seed,
        "model": name,
        "trial": trial,
        "first": first,
        "seconds": seconds,
        "cpu_seconds": cpu,
        "raw_hash": vector_hash(z),
        "cal_hash": vector_hash(cal),
    }


def benchmark():
    cases = {}
    for job in study.jobs("development"):
        if job[-2]:
            cases.setdefault(job[1], job)
    assert len(cases) == 42
    rows = []
    with threadpool_limits(limits=1):
        x = np.random.default_rng(620123).normal(size=(128, 12))
        y = np.arange(128) % 2
        models = ["Gate", "Early"]
        for name in models:
            estimator(name, 19).fit(x, y).decision_function(x)
        for i, job in enumerate(list(cases.values())[::3]):
            for trial in range(5):
                order = models[::-1] if (i + trial) % 2 else models
                rows.extend(timed(job, trial, m, int(m == order[0])) for m in order)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    check = arg.parse_args().check
    path = HERE / "dev_timing.csv"
    table = study.read(path) if check else benchmark()
    verify(table)
    if not check:
        save(table, path)
