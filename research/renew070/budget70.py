"""Rechecked projection paths against independent controls with a common CPU cap."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import budget69 as old
import laws70
import numpy as np
import pandas as pd
from pilot69 import loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths.decisionpair import baseline
from boostpaths.pursuitpair import PursuitPairBoost

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "renew070"
METHODS = ("Pursuit", "Off", "Force", "Probe", "Gate", "CatWide")
KEYS = ["panel", "task", "repeat", "B"]
KEY = [*KEYS, "model"]


def signature():
    files = [
        HERE / name
        for name in (
            "budget70.py",
            "pilot_plan.md",
            "pilot70.py",
            "pilot_selection.csv",
            "transfer_plan.md",
            "laws_plan.md",
            "laws70.py",
            "units_plan.md",
            "units_groups.csv",
            "units_domains.csv",
        )
    ]
    files += [
        ROOT / "src" / "boostpaths" / name
        for name in ("pursuit_base.py", "pursuit_search.py", "pursuitpair.py")
    ]
    files.append(ROOT / "results/069/manifest.json")
    return hashlib.sha256(
        b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    ).hexdigest()


def cases(tag):
    if tag == "transfer":
        for j in old.jobs("transfer", 700201, 4):
            meta, *data = old.ss.real(j)
            meta["data_hash"] = old.matrix_hash(j)
            yield meta, tuple(data)
    elif tag == "laws":
        for task, law, r, b, x, y, test, yt, folds, seed in laws70.cases():
            meta = {
                "panel": law,
                "task": task,
                "repeat": r,
                "B": b,
                "p": x.shape[1],
                "seed": seed,
                "positives": int(y.sum()),
                "test_count": len(yt),
                "fallback": int(not folds),
                "data_hash": old.digest(np.r_[x.ravel(), y, test.ravel(), yt]),
            }
            yield meta, (x, y, test, yt, folds, seed)
    else:
        raise ValueError(tag)


def split(x, y, seed, first, i):
    if i == 0:
        return first
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))


def fit(name, x, y, folds, seed):
    if name in ("Pursuit", "Force"):
        rule = "strict" if name == "Pursuit" else "force"
        return PursuitPairBoost(seed=seed, base="classic", rule=rule).fit(
            x, y, folds=folds
        )
    return old.fit(name, x, y, folds, seed)


def warm():
    global _threads
    _threads = threadpool_limits(limits=1)
    _, x, y, test, _, folds, seed = old.ss.synthetic(64, 12, 64177, "step")
    for name in METHODS:
        fit(name, x, y, folds, seed).decision_function(test[:128])


def series(name, x, y, first, seed, test):
    prefix = np.zeros(len(test))
    spent = wall = cpu_pred = wall_pred = used = 0
    z0 = np.full(len(test), baseline(y))
    yield (
        {
            "model": name,
            "step": 0,
            "member_seed": seed,
            "fit_ns": 0,
            "pred_ns": 0,
            "wall_ns": 0,
            "query_ns": 0,
            "digest": old.digest(z0),
            "replays": 0,
            "active": 0,
            "pairs": 0,
            "score": 0.0,
            "radius": 0.0,
            "weight": 0.0,
            "block_hash": "none",
        },
        z0,
    )
    if not first:
        return
    for i in range(250):
        s = old.stream_seed(seed, i)
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        folds = split(x, y, s, first, i)
        model = fit(name, x, y, folds, s)
        spent += time.process_time_ns() - c0
        wall += time.perf_counter_ns() - w0
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        prefix += model.decision_function(test)
        z = prefix / (i + 1)
        cpu_pred += time.process_time_ns() - c0
        wall_pred += time.perf_counter_ns() - w0
        vote = getattr(model, "vote_", None)
        active = int(getattr(model, "target_", None) is not None)
        used += active
        yield (
            {
                "model": name,
                "step": i + 1,
                "member_seed": s,
                "fit_ns": spent,
                "pred_ns": cpu_pred,
                "wall_ns": wall,
                "query_ns": wall_pred,
                "replays": used,
                "active": active,
                "pairs": len(getattr(model, "pairs_", ())),
                "score": vote.score if vote else 0.0,
                "radius": vote.radius if vote else 0.0,
                "weight": getattr(model, "target_weight_", 0.0),
                "digest": old.digest(z),
                "block_hash": old.digest(
                    np.concatenate([v + len(y) * k for k, (_, v) in enumerate(folds)])
                ),
            },
            z,
        )
        del model
        if spent >= old.ceiling(x.shape[1]):
            return
    raise RuntimeError("Too many zero-time fits")


def job(tag, case):
    meta, (x, y, test, yt, folds, seed) = case
    rows = []
    for name in np.random.default_rng([seed, 700202]).permutation(METHODS):
        predictions = list(series(str(name), x, y, folds, seed, test))
        for point, z in predictions:
            metrics = (
                old.ss.study.metrics(yt, z)
                if tag == "transfer"
                else {"loss": loss(yt, z)}
            )
            rows.append({**meta, **point, **metrics})
    return rows


def key(meta):
    return tuple(meta[k] for k in KEYS)


def validate(meta, rows):
    limit = old.ceiling(meta["p"])
    assert {r["model"] for r in rows} == set(METHODS)
    assert all(all(r[k] == v for k, v in meta.items()) for r in rows)
    for name in METHODS:
        take = [r for r in rows if r["model"] == name]
        assert [r["step"] for r in take] == list(range(len(take)))
        assert all(
            take[i]["fit_ns"] >= take[i - 1]["fit_ns"] for i in range(1, len(take))
        )
        assert all(r["fit_ns"] < limit for r in take[:-1])
        assert len(take) == 1 if meta["fallback"] else take[-1]["fit_ns"] >= limit


def main(tag, workers):
    jobs = list(cases(tag))
    metas = {key(j[0]): j[0] for j in jobs}
    assert len(metas) == len(jobs) == {"transfer": 784, "laws": 240}[tag]
    place = OUT / tag
    place.mkdir(parents=True, exist_ok=True)
    version = signature()

    def filename(meta):
        return place / ("_".join(map(str, key(meta))) + ".json")

    todo = [j for j in jobs if not filename(j[0]).exists()]
    print("jobs", len(todo), "/", len(jobs), version, flush=True)
    start = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(workers, initializer=warm) as pool:
            futures = {pool.submit(job, tag, j): j[0] for j in todo}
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
                if i % 48 == 0 or i == len(todo):
                    print(
                        i, len(todo), round(time.perf_counter() - start, 1), flush=True
                    )
    records = []
    assert version == signature()
    for meta in metas.values():
        stored = json.loads(filename(meta).read_text(encoding="utf-8"))
        assert stored["signature"] == version
        validate(meta, stored["rows"])
        records.extend(stored["rows"])
    df = pd.DataFrame(records).sort_values([*KEY, "step"])
    df.to_csv(
        HERE / (tag + "_curve.csv.gz"),
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    run = {
        "tag": tag,
        "signature": version,
        "workers": workers,
        "methods": METHODS,
        "jobs": len(jobs),
        "points": len(df),
    }
    (HERE / (tag + "_run.json")).write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf8"
    )
    print(run, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=["transfer", "laws"])
    cli.add_argument("--workers", type=int, default=20)
    args = cli.parse_args()
    main(args.tag, args.workers)
