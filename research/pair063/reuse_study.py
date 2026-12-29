"""063. Fixed, cold-start CPU training, one timing worker and three trial orders."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from reuse import MODES, fit
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "maxbias"))
import study

TASKS = ("wdbc", "ionosphere", "spam", "tictactoe", "magic", "taiwan", "chess", "grid")
BIGGER = ("spam", "magic", "taiwan", "chess", "grid")
INDEX = ["panel", "task", "n", "rep", "mode"]
BASELINES = {
    "fixed": "exact",
    "fresh": "exact",
    "fixed_delta": "fixed",
    "fresh_delta": "fresh",
    "bound4": "exact",
    "bound12": "exact",
    "exact": "exact",
}
TIMES = ["t1", "t2", "t3", "seconds", "target_seconds"]


def jobs():
    registry = pd.read_csv(HERE.parent / "gate062" / "dev_models.csv")
    registry = registry[registry.model == "Gate"].set_index(["task", "repeat"])
    for j in study.jobs("development"):
        _, name, r, _, x, y, tr, te, _, seed = j
        if name not in TASKS:
            continue
        meta = study.metadata(j)
        ref = registry.loc[(name, r)]
        assert all(meta[k] == ref[k] for k in ("train_hash", "test_hash", "seed"))
        for n in (128, 2048) if name in BIGGER else (128,):
            order = np.concatenate((tr, te))
            a, b = order[:n], order[n:]
            assert len(a) == n and len(b) > 0
            yield ("real", name, n, r, seed), x[a], y[a], x[b], y[b]
    for r in range(4):

        def rng(stream, r=r):
            return np.random.default_rng([630701, r, stream])

        x = rng(0).standard_normal((8192, 16))
        u = rng(1).random(len(x))
        test = rng(2).standard_normal((4096, 16))
        for law, beta in (("noise", 0.0), ("xor", 1.5)):
            y = (u < expit(beta * np.sign(x[:, 0] * x[:, 1]))).astype(float)
            p = expit(beta * np.sign(test[:, 0] * test[:, 1]))
            for n in (128, 2048, 8192):
                yield ("synthetic", law, n, r, 630703 + r), x[:n], y[:n], test, p


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 8))
    y = np.arange(64) % 2
    for m in MODES:
        fit(x, y, m, trees=2)


def identical(f, g):
    assert f.init == g.init and f.pairs == g.pairs
    for k in ("columns", "cuts", "leaves", "scores", "logits"):
        np.testing.assert_array_equal(getattr(f, k), getattr(g, k))


def one(job, index, replay):
    (panel, task, n, rep, seed), x, y, test, p = job
    rng = np.random.default_rng([630704, index])
    result = {}
    times = {m: [] for m in MODES}
    for _ in range(1 if replay else 3):
        for m in rng.permutation(MODES):
            obj = fit(x, y, m, seed=seed)
            times[m].append(obj.elapsed)
            if m in result:
                identical(result[m], obj)
            else:
                result[m] = obj
    for m, ref in (
        ("bound4", "exact"),
        ("bound12", "exact"),
        ("fixed_delta", "fixed"),
        ("fresh_delta", "fresh"),
    ):
        identical(result[m], result[ref])
        if m.endswith("_delta"):
            np.testing.assert_array_equal(result[m].changed, result[ref].changed)
    exact = result["exact"]
    loss0 = float(np.logaddexp(0.0, exact.init) - p.mean() * exact.init)
    rows = []
    for mode in MODES:
        obj = result[mode]
        logits = obj.predict_path(test)
        losses = (np.logaddexp(0.0, logits) - p[:, None] * logits).mean(axis=0)
        if mode == "exact":
            target = (
                loss0 + 0.99 * (losses[-1] - loss0) if loss0 > losses[-1] else np.nan
            )
        hit = np.flatnonzero(losses <= target)
        tree = int(hit[0] + 1) if hit.size else 0
        stamps = np.stack(times[mode])
        dif = ((obj.columns != exact.columns) | (obj.cuts != exact.cuts)).any(axis=1)
        logs = sha256()
        for v in (obj.columns, obj.cuts, obj.leaves):
            logs.update(v.tobytes())
        row = {
            "panel": panel,
            "task": task,
            "n": n,
            "rep": rep,
            "seed": seed,
            "mode": mode,
            "p": x.shape[1],
            "test": len(p),
            "prevalence": y.mean(),
            "pairs": obj.pairs,
            "cache_bytes": obj.cached_bytes,
            "loss0": loss0,
            "loss": losses[-1],
            "target": target,
            "hit": tree,
            "changed": obj.changed[1:].sum() / (n * 127) if mode != "exact" else np.nan,
            "late": obj.changed[-60:].sum() / (n * 60) if mode != "exact" else np.nan,
            "rescanned": obj.exact_pairs.sum(),
            "n_different": dif.sum(),
            "first_difference": 1 + int(np.flatnonzero(dif)[0]) if dif.any() else 0,
            "model_sha256": logs.hexdigest(),
        }
        if not replay:
            row.update(
                t1=stamps[0, -1],
                t2=stamps[1, -1],
                t3=stamps[2, -1],
                seconds=np.median(stamps[:, -1]),
                target_seconds=np.median(stamps[:, tree - 1]) if tree else np.nan,
            )
        rows.append(row)
    return rows


def verify_runs(records):
    assert len(records) == 76 * len(MODES) and not records.duplicated(INDEX).any()
    assert set(records["mode"]) == set(MODES)
    assert (records.groupby(INDEX[:-1]).size() == len(MODES)).all()
    assert (records.groupby(["panel", "task", "n", "mode"]).size() == 4).all()
    assert np.isfinite(records[["loss0", "loss", "seconds"]]).all().all()
    assert (records.seconds > 0).all()
    np.testing.assert_allclose(
        records.seconds, records[["t1", "t2", "t3"]].median(axis=1)
    )
    assert (records.hit.between(0, 128)).all()
    assert ((records.hit == 0) == records.target_seconds.isna()).all()
    assert (
        records.target_seconds.dropna() <= records.seconds[records.hit > 0] + 1.0e-12
    ).all()
    ref = records.set_index(INDEX).sort_index()
    for mode, base in BASELINES.items():
        a, b = ref.xs(mode, level="mode"), ref.xs(base, level="mode")
        pd.testing.assert_index_equal(a.index, b.index)
        for k in ("seed", "n", "pairs", "loss0", "target", "test", "p"):
            if k in a:
                pd.testing.assert_series_equal(a[k], b[k])
        if mode.startswith("bound") or mode.endswith("_delta"):
            for k in ("loss", "model_sha256", "hit", "n_different"):
                pd.testing.assert_series_equal(a[k], b[k])
        if mode.endswith("_delta"):
            for k in ("changed", "late"):
                pd.testing.assert_series_equal(a[k], b[k])
        if mode.startswith("bound"):
            assert (a.n_different == 0).all() and (a.rescanned >= 128).all()
            assert (a.rescanned <= 128 * a.pairs).all()


def summaries(records):
    idx = INDEX[:-1]
    ref = records.set_index(INDEX).sort_index()
    exact = ref.xs("exact", level="mode")
    items = []
    for m in MODES:
        c = ref.xs(m, level="mode").copy()
        baseline = ref.xs(BASELINES[m], level="mode")
        c["ratio_base"] = baseline.seconds / c.seconds
        c["ratio_exact"] = exact.seconds / c.seconds
        c["ratio_target"] = exact.target_seconds / c.target_seconds
        c["difference"] = c.loss - exact.loss
        c["within"] = c.loss <= 1.001 * exact.loss
        c["fraction"] = c.rescanned / c.pairs / 128
        c["has_target"] = exact.hit > 0
        c["has_hit"] = c.hit > 0
        c["mode"] = m
        items.append(c.reset_index())
    all_rows = pd.concat(items)

    def med(x):
        return x.dropna().median() if x.notna().any() else np.nan

    task = all_rows.groupby(idx[:3] + ["mode"], as_index=False).agg(
        loss=("loss", "mean"),
        delta=("difference", "mean"),
        seconds=("seconds", "median"),
        speed_ref=("ratio_base", "median"),
        speed_exact=("ratio_exact", "median"),
        speed_target=("ratio_target", med),
        defined=("has_target", "sum"),
        reached=("has_hit", "sum"),
        fraction=("fraction", "mean"),
        changed=("changed", "mean"),
        late=("late", "mean"),
        differences=("n_different", "mean"),
        within=("within", "sum"),
    )
    # Synthetic laws describe different estimands and are kept separate.
    frame = task.copy()
    frame.loc[frame.panel == "real", "task"] = "real"
    pooled = frame.groupby(["task", "n", "mode"], as_index=False).agg(
        sources=("loss", "count"),
        loss=("loss", "mean"),
        delta=("delta", "mean"),
        seconds=("seconds", "median"),
        speed_ref=("speed_ref", "median"),
        speed_exact=("speed_exact", "median"),
        speed_target=("speed_target", med),
        defined=("defined", "sum"),
        reached=("reached", "sum"),
        fraction=("fraction", "mean"),
        changed=("changed", "mean"),
        late=("late", "mean"),
        differences=("differences", "mean"),
        within=("within", "sum"),
    )
    return task, pooled


def run(action):
    path = HERE / "reuse_runs.csv"
    if action != "check":
        warm()
        rows = []
        for i, j in enumerate(jobs()):
            rows.extend(one(j, i, action == "replay"))
            if (i + 1) % 4 == 0:
                print(i + 1, j[0][:3], flush=True)
        measured = pd.DataFrame(rows)
        if action == "run":
            verify_runs(measured)
            measured.to_csv(path, index=False, float_format="%.17g")
    records = pd.read_csv(path)
    verify_runs(records)
    for name, obj in zip(
        ("reuse_tasks.csv", "reuse_summary.csv"), summaries(records), strict=True
    ):
        if action == "run":
            obj.to_csv(HERE / name, index=False, float_format="%.17g")
        pd.testing.assert_frame_equal(
            obj,
            pd.read_csv(HERE / name),
            check_dtype=False,
            check_exact=False,
            atol=1.0e-12,
            rtol=1.0e-10,
        )
    if action == "replay":
        pd.testing.assert_frame_equal(
            records.drop(columns=TIMES),
            measured,
            check_dtype=False,
            check_exact=False,
            atol=1.0e-12,
            rtol=1.0e-10,
        )
    print("Verified", len(records), "measurements from", len(records) // 7, "jobs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("run", "check", "replay"), default="check", nargs="?"
    )
    with threadpool_limits(limits=1):
        run(parser.parse_args().action)
