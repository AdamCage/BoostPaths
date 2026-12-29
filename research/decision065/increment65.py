"""One correction toward the pair components, with a quadratic loss upper bound."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from budget65 import HERE, jobs, profile, ss
from mech_run import coefficients, dp, generate, loss
from scipy.special import expit
from threadpoolctl import threadpool_limits

POLICIES = ["Auto", "Fresh", "Always"]
METHODS = [
    "DirectOff",
    "Decision",
    "DirectFresh",
    "DirectAlways",
    *POLICIES,
    "Main",
    "Interaction",
]


def step(design, y, z, cap, which="Both"):
    hess = 0.25 * design.T @ design + 4.0 * np.eye(2)
    score = design.T @ (y - expit(z))
    if which == "Interaction":
        cap = 0.0
    side = max(0.0, score[1] / hess[1, 1])
    choices = [[np.clip(score[0] / hess[0, 0], 0.0, cap), 0.0]]
    if which != "Main":
        choices.extend(
            [[0.0, side], [cap, max(0.0, (score[1] - cap * hess[1, 0]) / hess[1, 1])]]
        )
        point = np.linalg.solve(hess, score)
        if 0 <= point[0] <= cap and point[1] >= 0:
            choices.append(point)
    eta = np.array(min(choices, key=lambda a: 0.5 * (a @ hess @ a) - score @ a))
    d = design @ eta
    bound = 0.5 * (eta @ hess @ eta) - score @ eta
    actual = np.sum(np.logaddexp(0.0, z + d) - np.logaddexp(0.0, z) - y * d)
    assert actual + 2.0 * (eta @ eta) <= bound + 1e-10 <= 2e-10
    return eta, bound, actual


def columns(x, y, seed, query):
    model = dp.fit_base(x, y, seed, "off")
    b = dp.baseline(y)
    shared = dp.base_columns(model, query, b)
    full = np.ones((2, 128), dtype=bool)
    full[:, 0] = False
    pairs = [
        dp.paths_local(x, y, seed),
        dp.paths(x, y, seed, "fresh", members=2),
        dp.paths_local(x, y, seed, fixed=full),
    ]
    blocks = {"DirectOff": shared}
    for key, pair in zip(POLICIES, pairs, strict=True):
        arr = shared.copy()
        arr[:, 2:4] = dp.pair_parts(pair, query)
        arr[:, 2] -= b
        blocks[key] = arr
    return blocks


def directions(data, rho):
    z = dp.mix(data, rho)
    return np.column_stack([z[:, 1] - z[:, 0], z[:, 2]])


def forecast(x, y, seed, folds, query):
    if not folds:
        for key in METHODS:
            yield key, np.full(len(query), dp.baseline(y)), [0.0, 0.0], 0.0, 0.0
        return
    cv = {k: np.full((len(y), 5), np.nan) for k in ["DirectOff", *POLICIES]}
    for i, (a, v) in enumerate(folds):
        for k, data in columns(x[a], y[a], seed + i * 8192, x[v]).items():
            cv[k][v] = data
    final = columns(x, y, seed + 24576, query)
    _, rho, _, w = coefficients(cv["DirectOff"], y, "Off")
    offset = dp.mix(cv["DirectOff"], rho) @ w[:4] + w[-1]
    base = dp.mix(final["DirectOff"], rho) @ w[:4] + w[-1]
    yield "DirectOff", base, w[1:3], 0.0, 0.0
    for name in POLICIES:
        _, r, _, beta = coefficients(cv[name], y, name)
        native = "Decision" if name == "Auto" else "Direct" + name
        yield native, dp.mix(final[name], r) @ beta[:4] + beta[-1], beta[1:3], 0.0, 0.0
        train = directions(cv[name], rho)
        test = directions(final[name], rho)
        for mode in ["Both", "Main", "Interaction"] if name == "Auto" else ["Both"]:
            eta, upper, actual = step(train, y, offset, w[0], mode)
            yield (
                name if mode == "Both" else mode,
                base + test @ eta,
                eta,
                upper,
                actual,
            )


def one(item):
    series, j = item
    if series == "synthetic":
        x, y, test, yt, seed, folds = generate(j, stream=630301)
        r, n, _, name = j
        panel = "synthetic"
    else:
        _, x, y, test, yt, folds, seed = ss.real(j)
        panel, name, r, n = j[:4]
    data = []
    for key, z, w, upper, actual in forecast(x, y, seed, folds, test):
        data.append(
            {
                "series": series,
                "panel": panel,
                "task": name,
                "repeat": r,
                "B": n,
                "model": key,
                "loss": loss(yt, z),
                "main": w[0],
                "interaction": w[1],
                "bound": upper,
                "change": actual,
            }
        )
    return data


def tasks():
    for tag in ("known", "openwide"):
        for j in jobs(*profile(tag)[1:]):
            yield tag, j
    for j in product(
        range(8100, 8164), (64, 128), (128,), ("noise", "xor", "switch", "shift")
    ):
        yield "synthetic", j


def init():
    global _threads
    _threads = threadpool_limits(limits=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    rows = []
    with ProcessPoolExecutor(p.parse_args().workers, initializer=init) as pool:
        for i, data in enumerate(pool.map(one, tasks()), 1):
            rows.extend(data)
            if i % 200 == 0:
                print(i, flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == (744 + 180 + 512) * len(METHODS)
    table.to_csv(HERE / "increment_rows.csv", index=False, float_format="%.17g")
    print("saved", len(table))
