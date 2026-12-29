"""Time independent estimators on exactly matched splits, with a CPU checkpoint rule."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "signal066"))
import numpy as np
import pandas as pd
from data66 import ROOT, old
from threadpoolctl import threadpool_limits

import catwide65  # isort: skip

from boostpaths.blendpair import BlendPairBoost
from boostpaths.probepair import ProbePairBoost

OUT = ROOT / "outputs" / "policy069"
KEYS = ["panel", "task", "repeat", "B"]
ss = old.ss
POLICIES = {"Blend": "auto", "Fresh": "fresh", "Always": "coverage", "Off": "off"}
PROBES = {"Probe": "soft", "Force": "force", "Smooth": "smooth"}
METHODS = (*PROBES, *POLICIES, "Gate", "CatWide")


def profile(tag):
    return {"transfer": (METHODS, "transfer", 690201, 3)}[tag]


def jobs(which, stream, reps):
    from data69 import tables

    panel_data = pd.read_csv(HERE / "panel_stats.csv").set_index("task")
    seen = set()

    assert which == "transfer"
    for panel, task, x, y in tables():
        assert task not in seen and panel_data.loc[task, "panel"] == panel
        seen.add(task)
        assert matrix_hash((panel, task, 0, 0, x, y)) == panel_data.loc[task, "sha256"]
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(reps):
            rng = np.random.default_rng([stream, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (panel, task, r, n, x, y, tr, te, old.split(x, y, tr, seed), seed)

    assert len(seen) == 98


def ceiling(p):
    return 3_000_000_000 if p > 64 else 1_000_000_000


def fit(name, x, y, folds, seed):
    if name in POLICIES:
        return BlendPairBoost(seed=seed, policy=POLICIES[name]).fit(x, y, folds=folds)
    if name in PROBES:
        return ProbePairBoost(seed=seed, rule=PROBES[name]).fit(x, y, folds=folds)
    if name == "CatWide":
        return catwide65.fit(x, y, folds, seed)
    return old.prefix_budget.fit(name, x, y, folds, seed)


def warm(tag):
    assert profile(tag)[0] == METHODS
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
    for i in range(1, 251):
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
            "active": int(getattr(model, "active_", False)),
            "nominees": len(getattr(model, "gains_", {})),
            "approved": len(getattr(model, "approved_", ())),
            "main": float(model.coef_[2]) if name in POLICIES else 0.0,
            "interaction": float(model.coef_[3]) if name in POLICIES else 0.0,
            "rho": float(getattr(model, "rho_", 0.0)),
            "permits": int(getattr(model, "permits_", 0)),
            "repeat_count": int(getattr(model, "repeat_count_", 0)),
            "targeted": int(getattr(model, "target_", None) is not None),
            "simple": float(getattr(model, "simple_weight_", 0.0)),
            "weight": float(getattr(model, "target_weight_", 0.0)),
            "support": model.decision_.support if name in PROBES else 0,
            "candidate": int(model.decision_.pair is not None) if name in PROBES else 0,
            "S": sum(model.decision_.scores) if name in PROBES else 0.0,
            "V": sum(model.decision_.radii) if name in PROBES else 0.0,
            "digest": digest(logit),
        }
        margins.append((record, logit))
        del model
        if spent >= ceiling(x.shape[1]):
            return margins
    raise RuntimeError("Too many zero-time fits")


def job(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    meta["data_hash"] = matrix_hash(j)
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
            "active": 0,
            "nominees": 0,
            "approved": 0,
            "main": 0.0,
            "interaction": 0.0,
            "rho": 0.0,
            "permits": 0,
            "repeat_count": 0,
            "targeted": 0,
            "simple": 0.0,
            "weight": 0.0,
            "support": 0,
            "candidate": 0,
            "S": 0.0,
            "V": 0.0,
            "digest": digest(z0),
        }
        for point, z in [(empty, z0), *records]:
            rows.append({**meta, **point, **ss.study.metrics(yt, z)})
    return rows


def signature(tag):
    profile(tag)
    files = [
        HERE / name
        for name in (
            "budget69.py",
            "data69.py",
            "transfer_plan.md",
            "panel_stats.csv",
            "pilot_plan.md",
            "pilot69.py",
            "pilot_selection.csv",
            "inject_plan.md",
            "inject69.py",
            "inject_tasks.csv",
        )
    ]
    files.extend(
        ROOT / "src" / "boostpaths" / name
        for name in ("pair_screen.py", "probepair.py")
    )
    files.append(ROOT / "results/068/manifest.json")
    return hashlib.sha256(
        b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    ).hexdigest()


def key(meta):
    return tuple(meta[k] for k in KEYS)


def matrix_hash(j):
    x, y = j[4:6]
    return hashlib.sha256(
        x.astype("<f8").tobytes() + y.astype("i1").tobytes()
    ).hexdigest()


def validate(meta, rows):
    limit = ceiling(meta["p"])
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


def main(jobs, workers, tag):
    assert METHODS == profile(tag)[0]
    metas = {j[:4]: dict(ss.study.metadata(j), data_hash=matrix_hash(j)) for j in jobs}
    assert len(metas) == len(jobs)
    place = OUT / tag
    place.mkdir(parents=True, exist_ok=True)
    version = signature(tag)

    def filename(meta):
        return place / ("_".join(map(str, key(meta))) + ".json")

    todo = [j for j in jobs if not filename(ss.study.metadata(j)).exists()]
    print("jobs", len(todo), "/", len(jobs), version, flush=True)
    start = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(workers, initializer=warm, initargs=(tag,)) as pool:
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
    (HERE / (tag + "_run.json")).write_text(
        json.dumps(
            {
                "tag": tag,
                "signature": version,
                "workers": workers,
                "methods": METHODS,
                "jobs": len(jobs),
                "points": len(df),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    main(list(jobs(*profile(args.tag)[1:])), args.workers, args.tag)
