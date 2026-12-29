"""Evaluate absolute held-out gains, activation before refit, and anchor variants."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from data66 import HERE, cases
from gain66 import LIMITS, path
from scale66 import KEY, dp, read, risk
from scipy.special import expit

CONFIGS = list(product((1.125, 1.25, 1.375), range(4)))
METHODS = ["fresh", "always", "local", "v15"] + [f"g{k}" for k in LIMITS]


def fit(y, cv, hi, mode):
    prior = dp.baseline(y)
    s, _ = dp.agreement(y, cv[:, 4:6] @ [0.7, 0.3])
    rho = float(np.clip((s - 1.0) / 4.0, 0, 1))
    v = float(np.clip(s / 6.0, 0.0, 1.0))
    alpha = 0.5 + (hi - 0.5) * v
    g = cv[:, [2, 4]] @ [1 - rho, rho]
    k = 0.3
    if mode == 1:
        margin = 0.7 * g + 0.3 * cv[:, 5]
        centered = margin - margin.mean()
        slope = (centered @ y) / max(1e-12, (centered @ centered) * np.var(y))
        alpha *= 0.5 + 0.5 * float(np.clip(slope / alpha, 0, 1))
    if mode == 2:
        k -= 0.15 * v
    if mode == 3:
        k += 0.15 * v
    c = np.column_stack([g, cv[:, 5] - g, np.ones(len(y))])
    center = np.array([alpha, k * alpha, 0.0])
    beta = center.copy()
    for _ in range(10):
        p = expit(prior + c @ beta)
        grad = c.T @ (p - y) + 16 * (beta - center)
        if np.max(np.abs(grad)) < 1e-9:
            break
        beta -= np.linalg.solve(
            c.T @ ((p * (1 - p))[:, None] * c) + 16 * np.eye(3), grad
        )
    assert np.max(np.abs(grad)) < 1e-8
    a, d, offset = beta
    return np.array([max(a - d, 0.0), max(d, 0.0), prior + offset]), rho


def one(j):
    y, yt, cv, full, counts, fb = read(j)
    if fb:
        loss = risk(yt, dp.baseline(y))
        return [
            [*j[:4], hi, mode, name, loss, loss, 0, 0, 0, 0, 0, 0, 0, 1]
            for hi, mode in CONFIGS
            for name in METHODS
        ]
    with np.load(path(j), allow_pickle=False) as data:
        if len(j) > 4:
            assert int(data["seed"]) == j[-1]
        pair = np.column_stack([full[:, 6:12], full[:, 18:20], data["pred"]])
        trace = np.vstack([counts[[0, 1, 2, 6]], data["counts"]])
    rows = []
    for hi, mode in CONFIGS:
        w, rho = fit(y, cv, hi, mode)
        g = cv[:, [2, 4]] @ [1.0 - rho, rho]
        h = full[:, [2, 4]] @ [1.0 - rho, rho]
        z = g * w[0] + cv[:, 5] * w[1] + w[2]
        raw = h * w[0] + full[:, 5] * w[1] + w[2]
        d = cv[:, 10:12].copy()
        d[:, 0] -= g
        score = d.T @ (y - expit(z))
        v = 0.25 * (d * d).sum(axis=0)
        step = np.minimum([w[0], 1.0], np.maximum(0.0, score - np.sqrt(v)) / (v + 4))
        active = bool(step.max() > 0.0)
        base = risk(yt, raw)
        for k, name in enumerate(METHODS):
            delta = pair[:, 2 * k : 2 * k + 2] @ step - h * step[0]
            accepted, replayed, target = trace[k]
            rows.append(
                [
                    *j[:4],
                    hi,
                    mode,
                    name,
                    base,
                    risk(yt, raw + delta),
                    int(active),
                    accepted,
                    int(active and replayed > 0),
                    replayed * active,
                    target * active,
                    *step,
                    int(fb),
                ]
            )
    return rows


def summary(data, stage):
    keys = ["hi", "mode", "policy"]
    out = []
    groups = [("all", data), *data.groupby("panel")]
    if stage == "synthetic":
        groups = [
            *data.groupby("task"),
            ("three", data[data.task.isin(["xor", "switch", "shift"])]),
        ]
    for group, f in groups:
        for b, g in [(0, f), *f.groupby("B")]:
            diff = g.assign(diff=g.loss - g.base)
            unit = "repeat" if stage == "synthetic" else "task"
            a = diff.groupby([unit, *keys])[
                [
                    "base",
                    "loss",
                    "diff",
                    "active",
                    "approve",
                    "used",
                    "count",
                    "target",
                    "main",
                    "interaction",
                ]
            ].mean()
            v = a.groupby(keys).mean()
            z = a["diff"].unstack(keys)
            v["loo_high"] = ((z.sum() - z) / (len(z) - 1)).max()
            out.append(v.reset_index().assign(group=group, B=b))
    return pd.concat(out, ignore_index=True)


def run(stage, workers, check):
    p = HERE / ("refine_" + stage + ".csv.gz")
    f = HERE / ("refine_" + stage + "_summary.csv")
    if check:
        data = pd.read_csv(p)
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [row for block in pool.map(one, cases(stage)) for row in block]
        data = pd.DataFrame(
            rows,
            columns=[
                *KEY,
                "hi",
                "mode",
                "policy",
                "base",
                "loss",
                "active",
                "approve",
                "used",
                "count",
                "target",
                "main",
                "interaction",
                "fallback",
            ],
        )
        data.to_csv(
            p,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    assert data.groupby(KEY).size().eq(len(CONFIGS) * len(METHODS)).all()
    if stage == "pilot":
        fallback = data.loc[data.fallback == 1]
        assert len(fallback) == 7 * len(CONFIGS) * len(METHODS)
        const = pd.read_csv(HERE / "scale.csv.gz").set_index(KEY)["Off65"]
        for field in ("loss", "base"):
            np.testing.assert_allclose(
                fallback[field],
                const.reindex(fallback.set_index(KEY).index),
                atol=1e-14,
                rtol=0,
            )
        assert (
            not fallback[["main", "interaction", "active", "used", "count", "approve"]]
            .to_numpy()
            .any()
        )
    result = summary(data, stage)
    if stage == "pilot":
        old = pd.read_csv(HERE / "refine_original_summary.csv")
        for field in ("loss", "base"):
            change = old[field] - result[field]
            assert change.groupby([result.group, result.B]).std().max() < 1e-13
        np.testing.assert_allclose(old["diff"], result["diff"], atol=1e-13, rtol=0)
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(f), result, check_dtype=False, rtol=1e-10, atol=1e-10
        )
    else:
        result.to_csv(f, index=False, float_format="%.16g")
    print(stage, len(data), len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    for stage in ("pilot", "synthetic"):
        run(stage, args.workers, args.check)
