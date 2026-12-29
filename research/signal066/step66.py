"""Evaluate predictive shrinkage and pair confirmation as two separate decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from data66 import HERE, cases
from scale66 import KEY, archived, read, risk, slopes
from scipy.special import expit
from scout66 import POLICIES, dp

REF = ("Off65", "Decision65", "Base")
LABELS = POLICIES + ["final_fresh", "final_always"]


def details(y, cv):
    w, b = slopes(y, cv, 0.3, 2, 8, 2, 1)
    g = w[:5].sum()
    s, rho = dp.agreement(y, cv[:, 4:6] @ [0.7, 0.3])
    rho = np.clip((s - 1.0) / 4.0, 0.0, 1.0)
    alpha = 0.5 + 0.75 * np.clip(s / 6.0, 0.0, 1.0)
    return w, b, g, rho, alpha


def grid():
    for prior in (0, 1):
        for tau, penalty in product((0.0, 1.0, 1.5, 2.0), (1.0, 4.0)):
            yield f"p{prior}_t{tau:g}_r{penalty:g}", prior, tau, penalty
        yield f"p{prior}_fixed", prior, None, None


def candidate(y, cv, full):
    w, b, g, rho, alpha = details(y, cv)
    z = cv[:, :6] @ w + b
    h = full[:, :6] @ w + b
    d = cv[:, 6:].reshape(len(cv), 3, 2).copy()
    d[:, :, 0] -= (cv[:, [2, 4]] @ [1.0 - rho, rho])[:, None]
    t = full[:, 6:].reshape(len(full), 7, 2).copy()
    t[:, :, 0] -= (full[:, [2, 4]] @ [1.0 - rho, rho])[:, None]
    for i, policy in enumerate(LABELS):
        a = d[:, min(i, 2)]
        v = t[:, i if i < 7 else i - 7]
        var = 0.25 * (a * a).sum(axis=0)
        for label, prior, tau, penalty in grid():
            start = prior * np.array([min(g, 0.2 * alpha), 0.1 * alpha])
            if tau is None:
                beta = start
            else:
                score = a.T @ (y - expit(z + a @ start))
                beta = np.minimum(
                    [g, 1.0],
                    start
                    + np.maximum(0.0, score - tau * np.sqrt(var)) / (var + penalty),
                )
            yield policy, label, h + v @ beta, beta


def one(j):
    y, yt, cv, full, counts, fb = read(j)
    w, b, *_ = details(y, cv)
    const = dp.baseline(y)
    vals = [
        risk(yt, archived(cv, full, y, name) if not fb else const)
        for name in ("off", "local")
    ]
    vals.append(risk(yt, full[:, :6] @ w + b if not fb else const))
    rows = []
    for policy, label, z, beta in candidate(y, cv, full):
        k = LABELS.index(policy)
        k = k if k < 7 else k - 7
        rows.append(
            [
                *j[:4],
                policy,
                label,
                *vals,
                risk(yt, z if not fb else const),
                *beta,
                *counts[k],
                int(fb),
            ]
        )
    return rows


def summary(data, stage):
    keys = ["policy", "label"]
    fields = [*REF, "loss", "main", "interaction", "permits", "show", "target"]

    def aggregate(f, idx):
        a = f.groupby(idx + keys)[fields].mean()
        r = a.groupby(keys).mean()
        r["diff"] = r.loss - r.Base
        diff = (a.loss - a.Base).unstack(keys)
        r["loo_high"] = ((diff.sum() - diff) / (len(diff) - 1)).max()
        r["wins"] = (diff < -1e-12).sum()
        return r.reset_index()

    out = []
    if stage == "synthetic":
        for task, f in [
            *data.groupby("task"),
            ("three", data[data.task.isin(["xor", "shift", "switch"])]),
        ]:
            for n, g in f.groupby("B"):
                out.append(aggregate(g, ["repeat"]).assign(group=task, B=n))
    else:
        for panel, f in [("all", data), *data.groupby("panel")]:
            for n, g in [(0, f), *f.groupby("B")]:
                out.append(aggregate(g, ["task"]).assign(group=panel, B=n))
    return pd.concat(out, ignore_index=True)


def run(stage, workers, check):
    path = HERE / ("step_" + stage + ".csv.gz")
    if check:
        data = pd.read_csv(path)
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [row for block in pool.map(one, cases(stage)) for row in block]
        data = pd.DataFrame(
            rows,
            columns=[
                *KEY,
                "policy",
                "label",
                *REF,
                "loss",
                "main",
                "interaction",
                "permits",
                "show",
                "target",
                "fallback",
            ],
        )
        data.to_csv(
            path,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    assert not data.duplicated([*KEY, "policy", "label"]).any()
    assert data.groupby(KEY).size().eq(len(LABELS) * len(list(grid()))).all()
    result = summary(data, stage)
    dest = HERE / ("step_" + stage + "_summary.csv")
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(dest), result, check_dtype=False, atol=2e-10, rtol=2e-10
        )
    else:
        result.to_csv(dest, index=False, float_format="%.16g")
    print(stage, len(data), len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    for stage in ("pilot", "synthetic"):
        run(stage, args.workers, args.check)
