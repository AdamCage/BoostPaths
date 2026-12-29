"""Refit exact recorded ensemble prefixes. Never claim clock repeatability."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import budget68 as budget
import numpy as np
import pandas as pd
from budget68 import HERE, KEYS, digest, fit, jobs, profile, ss, stream_seed, warm
from slots68 import Diagnostic


def one(item):
    j, table = item
    meta, x, y, test, yt, folds, seed = ss.real(j)
    assert table.data_hash.eq(budget.matrix_hash(j)).all()
    checked = 0
    exact = 0
    worst = 0.0
    diag = Diagnostic(meta, test)
    for name in budget.METHODS:
        points = table.loc[table.model == name].sort_values("step")
        prefix = np.zeros(len(test))
        for _, r in points.iterrows():
            assert all(meta[k] == r[k] for k in meta)
            i = int(r.step)
            if i == 0:
                z = np.full(
                    len(test), float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
                )
            else:
                s = stream_seed(seed, i - 1)
                assert r.member_seed == s
                model = fit(name, x, y, folds, s)
                assert r.policy == getattr(model, "policy_", "-")
                assert r.repeat_count == getattr(model, "repeat_count_", 0)
                assert r.permits == getattr(model, "permits_", 0)
                assert r.approved == len(getattr(model, "approved_", ()))
                assert r.active == int(getattr(model, "active_", False))
                assert r.targeted == int(getattr(model, "target_", None) is not None)
                assert abs(r.simple - getattr(model, "simple_weight_", 0.0)) < 1e-12
                pred = model.decision_function(test)
                prefix += pred
                z = prefix / i
                if name == "Blend" and r.fit_ns <= budget.ceiling(x.shape[1]):
                    diag.add(model, x, y, test, s, pred, z)
            if name == "Blend" and i == 0:
                diag.base = z
            ref = ss.study.metrics(yt, z)
            for k, v in ref.items():
                if np.isnan(v):
                    assert np.isnan(r[k])
                else:
                    worst = max(worst, abs(v - r[k]))
            assert worst < 1.0e-9, (name, meta["task"], worst)
            checked += 1
            exact += int(digest(z) == r.digest)
    return checked, exact, worst, diag.finish(yt)


def run(tag, workers, all_steps, subset):
    z = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
    items = list(jobs(*profile(tag)[1:]))
    if not all_steps:
        z = z[z.step <= 1]
    if subset:
        items = [j for j in items if j[2] == 0]
    groups = {key: rows for key, rows in z.groupby(KEYS)}
    total = exact = 0
    rows = []
    worst = 0.0
    with ProcessPoolExecutor(workers, initializer=warm, initargs=(tag,)) as pool:
        for i, (cnt, hit, err, row) in enumerate(
            pool.map(one, [(j, groups[j[:4]]) for j in items]), 1
        ):
            total += cnt
            rows.append(row)
            exact += hit
            worst = max(worst, err)
            if i % 108 == 0:
                print(tag, i, total, exact, worst, flush=True)
    assert total == exact
    if all_steps and not subset:
        dest = HERE / "external_slots.csv"
        result = pd.DataFrame(rows)
        if dest.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(dest), result, check_exact=False, atol=1e-12, rtol=1e-12
            )
        else:
            result.to_csv(dest, index=False, float_format="%.16g")
    print(
        tag,
        "splits",
        len(items),
        "points",
        total,
        "hash matches",
        exact,
        "max discrepancy",
        worst,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--all", action="store_true")
    p.add_argument("--subset", action="store_true")
    p.add_argument(
        "--tag",
        default="external",
        choices=("external",),
    )
    a = p.parse_args()
    run(a.tag, a.workers, a.all, a.subset)
