"""Reproduce the 062 CatBoost controls on the 42 published development tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "maxbias"))
import study  # noqa: E402  # sets thread limits and the local package path
import competitors as ref  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

CAT = ("Cat", "CatAuto", "CatCV", "CatCVx3")
KEY = ["task", "repeat", "model"]


def vector_hash(z):
    return sha256(np.asarray(z, dtype="<f8").tobytes()).hexdigest()


def score(meta, model, yt, raw, cal, slope, intercept, seconds, **fields):
    return dict(
        **meta, model=model, slope=slope, intercept=intercept, seconds=seconds,
        raw_hash=vector_hash(raw), cal_hash=vector_hash(cal), **study.metrics(yt, cal),
        **{"raw_" + k: v for k, v in study.metrics(yt, raw).items()}, **fields,
    )


def fallback(meta, models, y, yt):
    start = perf_counter()
    z = ref._constant(y, len(yt))
    seconds = perf_counter() - start
    return [score(meta, m, yt, z, z, 1., 0., seconds, choice=-1) for m in models]


def margins(x, y, xt, folds, seed, config, full):
    start = perf_counter()
    if full:
        z = ref._fit(ref._cat, x, y, xt, seed + 24576, config)
    else:
        z = np.full(len(y), np.nan)
        for k, (a, v) in enumerate(folds):
            z[v] = ref._fit(ref._cat, x[a], y[a], x[v], seed + 8192 * k, config)
        assert np.isfinite(z).all()
    return z, perf_counter() - start


def warm_cat():
    rng = np.random.default_rng(620123)
    with threadpool_limits(limits=1):
        x = rng.normal(size=(64, 5))
        y = np.arange(64) % 2
        z = ref._cat(x, y, x, 12, dict(iterations=10, depth=3))
        ref.calibration_params(z, y)


def cat_job(job):
    meta = study.metadata(job)
    _, _, _, _, x, y, tr, te, folds, seed = job
    x, y, xt, yt = x[tr], y[tr], x[te], y[te]
    if not folds:
        return fallback(meta, CAT, y, yt)
    with threadpool_limits(limits=1):
        cv = [margins(x, y, None, folds, seed, p, False) for p in ref.CAT_GRID]
        start = perf_counter()
        logits = np.array([z for z, _ in cv])
        losses = np.mean(np.logaddexp(0., logits) - y * logits, axis=1)
        chosen = int(np.argmin(losses))
        selection = perf_counter() - start + sum(t for _, t in cv)
        full = {i: margins(x, y, xt, folds, seed, ref.CAT_GRID[i], True)
                for i in sorted({0, 1, chosen})}
        rows = []
        for model, i in zip(CAT, (0, 1, chosen, chosen), strict=True):
            u, cv_seconds = cv[i]
            z, final_seconds = full[i]
            search = cv_seconds if model in ("Cat", "CatAuto") else selection
            start = perf_counter()
            if model == "CatCVx3":
                extra = [margins(x, y, None, folds, seed + m, ref.CAT_GRID[i], False)
                         for m in (1, 2)]
                u = np.mean([u] + [v for v, _ in extra], axis=0)
                search += perf_counter() - start
                start = perf_counter()
                extra = [margins(x, y, xt, folds, seed + m, ref.CAT_GRID[i], True)
                         for m in (1, 2)]
                z = np.mean([z] + [v for v, _ in extra], axis=0)
                final_seconds += perf_counter() - start
                start = perf_counter()
            a, b = ref.calibration_params(u, y)
            cal = a * z + b
            calibration = perf_counter() - start
            info = {f"oof{k}": v for k, v in enumerate(losses)} if model.startswith("CatCV") else {}
            rows.append(score(meta, model, yt, z, cal, a, b, search + calibration + final_seconds,
                              choice=i, oof_hash=vector_hash(u), inner_seconds=search,
                              final_seconds=final_seconds, cal_seconds=calibration, **info))
    return rows


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)


def run(stem, models, init, fn, sources):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--replay", action="store_true", help="refit and check without writing")
    args = parser.parse_args()
    dest = HERE / (stem + ".csv")
    spec = study.inputs("development")
    for path in [HERE / "dev_plan.md", Path(__file__), *sources]:
        spec["sha256_lf"][path.relative_to(study.ROOT).as_posix()] = study.digest(path)
    signature = sha256(study.json.dumps(spec, sort_keys=True).encode()).hexdigest()
    jobs = list(study.jobs("development"))
    assert len(jobs) == 168
    known = {}
    if dest.exists() and not args.replay:
        data = pd.read_csv(dest, float_precision="round_trip")
        assert set(data.signature) == {signature}
        for key, g in data.groupby(["task", "repeat"]):
            assert len(g) == len(models) and set(g.model) == set(models)
            known[key] = g.to_dict("records")
        assert set(known).issubset({j[1:3] for j in jobs})

    def frame():
        return pd.DataFrame([row for j in jobs if j[1:3] in known for row in known[j[1:3]]])

    start = perf_counter()
    todo = [job for job in jobs if job[1:3] not in known]
    print(stem, len(todo), "pending", signature, flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        pending = {pool.submit(fn, j): j[1:3] for j in todo}
        for future in as_completed(pending):
            rows = future.result()
            assert len(rows) == len(models) and {r["model"] for r in rows} == set(models)
            known[pending[future]] = [dict(**r, signature=signature) for r in rows]
            if len(known) % 6 == 0 or len(known) == 1:
                if not args.replay:
                    save(frame(), dest)
                print(stem, len(known), "/168", round(perf_counter() - start, 1), "s", flush=True)
    assert len(known) == 168
    if args.replay:
        expected = study.read(dest).set_index(KEY).sort_index()
        replay = frame().set_index(KEY).sort_index()
        cols = [c for c in expected if not c.endswith("seconds")]
        pd.testing.assert_frame_equal(replay[cols], expected[cols], check_dtype=False,
                                      check_exact=False, rtol=1e-10, atol=1e-11)
    else:
        save(frame(), dest)


if __name__ == "__main__":
    run("dev_cat", CAT, warm_cat, cat_job, [])
