"""064b. Independent rerun of 064's sequential calibrated ensembles with CPU checkpoints, no test-guided stops."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import budget
import catpath
import numpy as np
import pandas as pd
from inputs64 import HERE, cases, split, ss
from threadpoolctl import threadpool_limits

from boostpaths.prefixpair import PrefixPairBoost

METHODS = ("PrefixPair", "Gate", "GateFull", "CatFull", "CatPath")
MAXIMUM = 1_000_000_000
KEYS = ["panel", "task", "repeat", "B"]
CAPS = (500_000_000, 1_000_000_000)


def fit(name, x, y, folds, seed):
    if name == "PrefixPair":
        return PrefixPairBoost(seed=seed).fit(x, y, folds=folds)
    if name == "CatPath":
        return catpath.fit(x, y, folds, seed)
    return budget.fit(name, x, y, folds, seed)


def warm():
    global _threads
    _threads = threadpool_limits(limits=1)
    _, x, y, test, _, folds, seed = ss.synthetic(64, 12, 64177, "step")
    for name in METHODS:
        fit(name, x, y, folds, seed).decision_function(test[:128])


def stream_seed(seed, index):
    if index == 0:
        return int(seed)
    return int(np.random.default_rng([seed, 641901, index]).integers(1 << 30))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def series(name, x, y, folds, seed, test):
    prefix = np.zeros(len(test))
    spent = wall = cpu_pred = wall_pred = used = 0
    margins = []
    for i in range(1, 151):
        s = stream_seed(seed, i - 1)
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        model = fit(name, x, y, folds, s)
        spent += time.process_time_ns() - c0
        wall += time.perf_counter_ns() - w0
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        pred = model.decision_function(test)
        prefix += pred
        logit = prefix / i
        cpu_pred += time.process_time_ns() - c0
        wall_pred += time.perf_counter_ns() - w0
        assert np.isfinite(logit).all()
        used += int(getattr(model, "replay_", False))
        record = {
            "model": name,
            "step": i,
            "fit_ns": spent,
            "wall_ns": wall,
            "pred_ns": cpu_pred,
            "query_ns": wall_pred,
            "member_seed": s,
            "policy": getattr(model, "policy_", "-"),
            "replays": used,
            "gain": float(getattr(model, "gain_", 0.0)),
            "spread": float(getattr(model, "spread_", 0.0)),
            "rho": float(getattr(model, "rho_", 0.0)),
            "digest": digest(logit),
        }
        margins.append((record, logit))
        del model
        if spent >= MAXIMUM:
            return margins
    raise RuntimeError("Too many zero-time fits")


def job(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    z0 = np.full(len(test), float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))))
    rows = []
    for name in np.random.default_rng([seed, 640489]).permutation(METHODS):
        name = str(name)
        records = series(name, x, y, folds, seed, test) if folds else []
        # The entire trajectory has been trained before the test labels are evaluated.
        empty = {
            "model": name,
            "step": 0,
            "fit_ns": 0,
            "wall_ns": 0,
            "pred_ns": 0,
            "query_ns": 0,
            "member_seed": seed,
            "replays": 0,
            "policy": "-",
            "gain": 0.0,
            "spread": 0.0,
            "rho": 0.0,
            "digest": digest(z0),
        }
        for point, z in [(empty, z0), *records]:
            rows.append({**meta, **point, **ss.study.metrics(yt, z)})
    return rows


def signature():
    files = [
        HERE / f
        for f in (
            "plan.md",
            "prefix_plan.md",
            "budget.py",
            "prefix_budget.py",
            "catpath.py",
            "inputs64.py",
            "cat64.py",
            "gate64.py",
            "public64.py",
            "public_sources.py",
        )
    ]
    files.extend(
        [
            HERE.parents[1] / "src" / "boostpaths" / "autopair.py",
            HERE.parents[1] / "src" / "boostpaths" / "prefixpair.py",
            HERE.parents[1] / "results" / "063" / "manifest.json",
        ]
    )
    return hashlib.sha256(
        b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    ).hexdigest()


def key(meta):
    return tuple(meta[k] for k in KEYS)


def validate(meta, rows):
    assert {r["model"] for r in rows} == set(METHODS)
    assert all(all(r[k] == v for k, v in meta.items()) for r in rows)
    for name in METHODS:
        take = [r for r in rows if r["model"] == name]
        assert [r["step"] for r in take] == list(range(len(take)))
        assert all(
            take[i]["fit_ns"] >= take[i - 1]["fit_ns"] for i in range(1, len(take))
        )
        assert all(r["fit_ns"] < MAXIMUM for r in take[:-1])
        assert len(take) == 1 if meta["fallback"] else take[-1]["fit_ns"] >= MAXIMUM


def main(jobs, workers, tag="prefix"):
    metas = {key(d): d for d in map(ss.study.metadata, jobs)}
    assert len(metas) == len(jobs)
    place = HERE.parents[1] / "outputs" / "auto064" / tag
    place.mkdir(parents=True, exist_ok=True)
    version = signature()

    def filename(meta):
        return place / ("_".join(map(str, key(meta))) + ".json")

    todo = [j for j in jobs if not filename(ss.study.metadata(j)).exists()]
    print("jobs", len(todo), "/", len(jobs), version, flush=True)
    start = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(workers, initializer=warm) as pool:
            futures = {pool.submit(job, j): ss.study.metadata(j) for j in todo}
            for i, future in enumerate(as_completed(futures), 1):
                meta = futures[future]
                results = future.result()
                validate(meta, results)
                dest = filename(meta)
                temp = dest.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(
                        {"signature": version, "rows": results},
                        default=lambda x: x.item(),
                    ),
                    encoding="utf-8",
                )
                temp.replace(dest)
                if i % 24 == 0 or i == len(todo):
                    print(
                        i, len(todo), round(time.perf_counter() - start, 1), flush=True
                    )
    records = []
    for meta in metas.values():
        stored = json.loads(filename(meta).read_text(encoding="utf-8"))
        assert stored["signature"] == version
        validate(meta, stored["rows"])
        records.extend(stored["rows"])
    df = pd.DataFrame(records).sort_values([*KEYS, "model", "step"])
    df.to_csv(
        HERE / (tag + "_curve.csv.gz"),
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    print("saved", tag, len(df), flush=True)


def experiments(group):
    if group == "prefix":
        for batch in ("development", "new"):
            yield from cases(batch, stream=641101)
        import public64

        data = public64.panels()
        panel = "external"
        stream = 641102
    elif group == "further":
        import further64

        data = further64.panels()
        panel = "further"
        stream = 641103
    else:
        raise ValueError(group)
    for task, x, y in data:
        assert len(y) >= 328 and np.isfinite(x).all()
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(6):
            rng = np.random.default_rng([stream, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (panel, task, r, n, x, y, tr, te, split(x, y, tr, seed), seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--group", choices=("prefix", "further"), default="prefix")
    args = parser.parse_args()
    main(list(experiments(args.group)), args.workers, args.group)
