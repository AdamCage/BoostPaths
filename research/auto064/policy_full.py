"""064b. Forced policies on precisely the members of each 1 CPU-s ensemble."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for env in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "NUMBA"):
    os.environ[env + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from analysis64 import COSTS, FIELDS, SPLIT, compare, save
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
MODELS = ("PrefixPair", "Fresh", "Always")
INDEX = [*SPLIT, "step"]


def archive(group):
    source = pd.read_csv(HERE / (group + "_curve.csv.gz"))
    d = source.loc[source.model == "PrefixPair"].sort_values(INDEX)
    assert len(d) > 0 and not d.duplicated(INDEX).any()
    assert len(d.groupby(SPLIT)) == len(source.groupby(SPLIT))
    splits = d.groupby(SPLIT)
    assert splits[FIELDS].nunique().eq(1).all().all()
    assert d.step.eq(splits.cumcount()).all()
    assert splits.fit_ns.diff().fillna(0).ge(0).all()
    assert d[d.fallback == 1].step.eq(0).all()
    last = splits.tail(1)
    assert ((last.fallback == 1) | (last.fit_ns >= COSTS["cpu1000"])).all()
    assert last.groupby(["panel", "task", "B"]).size().eq(6).all()
    assert last.groupby(["panel", "task"]).B.nunique().eq(2).all()
    return d[d.fit_ns <= COSTS["cpu1000"]].reset_index(drop=True)


def warm():
    global _threads
    _threads = threadpool_limits(limits=1)


def losses(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


def predict_both(x, y, test, folds, seed):
    """Reuse the OOF pilot, Gate checkpoints and kernel, refit both pair models."""
    import prefix_parts as pp

    xx = pp.pilots(x, y, folds, seed)
    gain, spread, use = pp.replay_decision(y, xx[:, 2] + xx[:, 3], xx[:, 4] + xx[:, 5])
    sub = seed + 24576
    g = pp.checkpoints(pp.gate_paths(x, y, sub), test)
    kernel = pp.RankSmoother.fit(x, y).margin(test)
    logits, rho = {}, {}
    for selected, name in enumerate(("Fresh", "Always")):
        policy = "coverage" if selected else "fresh"
        _, weight, coef = pp.parameters(xx, y, bool(selected))
        pair = pp.pair_parts(pp.paths(x, y, sub, policy, members=2), test)
        values = np.column_stack([g @ np.array([1.0 - weight, weight]), pair, kernel])
        logits[name] = values @ coef[:-1] + coef[-1]
        rho[name] = weight
    name = "Always" if use else "Fresh"
    logits["PrefixPair"] = logits[name]
    rho["PrefixPair"] = rho[name]
    return logits, rho, gain, spread, use


def evaluate(item):
    from inputs64 import ss
    from prefix_budget import digest, stream_seed

    j, points = item
    meta, x, y, test, truth, folds, seed = ss.real(j)
    assert all(points[0][k] == v for k, v in meta.items())
    z0 = np.full(len(test), float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))))
    running = {name: np.zeros(len(test)) for name in MODELS}
    rows = []
    count = 0
    for point in points:
        step = point["step"]
        actual = stream_seed(seed, max(0, step - 1))
        assert actual == point["member_seed"]
        if not step:
            avg = {name: z0 for name in MODELS}
            rho = dict.fromkeys(MODELS, 0.0)
            gain = spread = 0.0
            use = False
            policy = "-"
        else:
            assert folds
            predictions, rho, gain, spread, use = predict_both(
                x, y, test, folds, actual
            )
            count += int(use)
            policy = "coverage" if use else "fresh"
            avg = {}
            for name in MODELS:
                running[name] += predictions[name]
                avg[name] = running[name] / step
        assert policy == point["policy"] and count == point["replays"]
        row = {
            **meta,
            "step": step,
            "member_seed": actual,
            "fit_ns": point["fit_ns"],
            "policy": policy,
            "replays": count,
            "gain": gain,
            "spread": spread,
        }
        for name in MODELS:
            row[name] = losses(truth, avg[name])
            row[name + "_digest"] = digest(avg[name])
            row[name + "_rho"] = rho[name]
        assert row["PrefixPair_digest"] == point["digest"], (
            meta["panel"],
            meta["task"],
            meta["repeat"],
            meta["B"],
            step,
            actual,
        )
        rows.append(row)
    return rows


def jobs(group, curve):
    from inputs64 import ss
    from replicate64 import experiments

    point_sets = {key: g.to_dict("records") for key, g in curve.groupby(SPLIT)}
    for j in experiments(group):
        meta = ss.study.metadata(j)
        key = tuple(meta[k] for k in SPLIT)
        points = point_sets.pop(key)
        assert all(points[0][k] == v for k, v in meta.items())
        yield j, points
    assert not point_sets


def run(group, curve, workers):
    # The first job exercises the same imports and one-thread reductions as workers.
    pending = jobs(group, curve)
    warm()
    rows = evaluate(next(pending))
    total = curve.step.eq(0).sum()
    print("first split verified", group, len(rows), "points", flush=True)
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for i, batch in enumerate(pool.map(evaluate, pending), 2):
            rows.extend(batch)
            if i % 48 == 0 or i == total:
                print(group, i, total, "verified points", len(rows), flush=True)
    return pd.DataFrame(rows).sort_values(INDEX).reset_index(drop=True)


def verify(rows, curve, group):
    assert len(rows) == len(curve)
    columns = [*INDEX, *FIELDS, "member_seed", "fit_ns", "policy", "replays"]
    pd.testing.assert_frame_equal(rows[columns], curve[columns], check_dtype=False)
    assert rows.PrefixPair_digest.eq(curve.digest).all()
    for name in MODELS:
        assert rows[name + "_digest"].str.fullmatch("[0-9a-f]{64}").all()
        assert rows[name + "_rho"].between(0.0, 1.0).all()
        assert np.isfinite(rows[name]).all()
    for field, ref in (
        ("PrefixPair", "loss"),
        ("PrefixPair_rho", "rho"),
        ("gain", "gain"),
        ("spread", "spread"),
    ):
        np.testing.assert_allclose(rows[field], curve[ref], atol=2e-12, rtol=0.0)
    yes = rows.policy.eq("coverage")
    assert rows.replays.eq(yes.groupby([rows[k] for k in SPLIT]).cumsum()).all()
    assert yes.eq(rows.gain > 0.5 * rows.spread + 1e-10 / rows.B).all()
    np.testing.assert_array_equal(
        rows.PrefixPair_rho, np.where(yes, rows.Always_rho, rows.Fresh_rho)
    )
    for other, key in (
        ("Fresh", rows.replays == 0),
        ("Always", rows.replays == rows.step),
    ):
        assert rows.PrefixPair_digest[key].eq(rows[other + "_digest"][key]).all()
        np.testing.assert_array_equal(rows.PrefixPair[key], rows[other][key])
    # Optional independent cross-check of the first member for every policy.
    old = HERE / (group + "_parts.csv.gz")
    if old.exists():
        part = pd.read_csv(old)
        start = rows[(rows.step == 1) | (rows.fallback == 1)]
        for name in MODELS:
            matched = start.merge(
                part[part.model == name][[*SPLIT, "hash", "loss", "rho"]],
                on=SPLIT,
                validate="one_to_one",
            )
            assert len(matched) == len(start)
            assert matched[name + "_digest"].eq(matched["hash"]).all()
            np.testing.assert_allclose(
                matched[name], matched.loss, atol=2e-12, rtol=0.0
            )
            np.testing.assert_allclose(
                matched[name + "_rho"], matched.rho, atol=2e-12, rtol=0.0
            )
    print(
        "verified digests", len(rows), "members", int((rows.step > 0).sum()), flush=True
    )


def summarize(rows):
    final = rows.groupby(SPLIT).tail(1)
    records = []
    for panel, d in final.groupby("panel"):
        for n in (64, 128, 0):
            x = d[d.B == n] if n else d
            assert x.groupby(["task", "B"]).size().eq(6).all()
            scores = (
                x.groupby(["task", "B"])[list(MODELS)]
                .mean()
                .groupby(level="task")
                .mean()
            )
            fitted = x[x.step > 0]
            count = int(fitted.step.sum())
            mixed = int(((fitted.replays > 0) & (fitted.replays < fitted.step)).sum())
            for other in ("Fresh", "Always"):
                left, right = scores.PrefixPair, scores[other]
                records.append(
                    {
                        "panel": panel,
                        "B": n,
                        "other": other,
                        "splits": len(x),
                        "fallback": int(x.fallback.sum()),
                        "timeout": int(((x.fallback == 0) & (x.step == 0)).sum()),
                        "members": count,
                        "replays": int(x.replays.sum()),
                        "fraction": float(x.replays.sum() / count) if count else np.nan,
                        "all_fresh": int((fitted.replays == 0).sum()),
                        "all_always": int((fitted.replays == fitted.step).sum()),
                        "mixed": mixed,
                        **compare(left, right),
                    }
                )
    return pd.DataFrame(records)


def main(args):
    curve = archive(args.group)
    tag = "policy_full_" + args.group
    path = HERE / (tag + ".csv.gz")
    if args.fit:
        data = run(args.group, curve, args.workers)
        verify(data, curve, args.group)
        data.to_csv(
            path,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    rows = pd.read_csv(path)
    verify(rows, curve, args.group)
    effects = summarize(rows)
    save(tag + "_effects", effects, args.check)
    cols = [
        "panel",
        "B",
        "other",
        "n",
        "members",
        "replays",
        "mixed",
        "estimate",
        "lo",
        "hi",
    ]
    print(effects[cols].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group", choices=("prefix", "further", "third"), required=True
    )
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--fit",
        action="store_true",
        help="replay all accepted members and save summaries",
    )
    action.add_argument(
        "--check",
        action="store_true",
        help="validate saved points and summaries without training",
    )
    main(parser.parse_args())
