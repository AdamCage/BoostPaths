"""067. Raw refits reproducing selected cached contrasts and their computation cost."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns, process_time_ns

import numpy as np
import pandas as pd
from replay67 import HERE, KEY, PRIMARY, risk, route, rule

from data66 import cases, unpack  # isort: skip
from threadpoolctl import threadpool_limits

from boostpaths import signalpair as sp

SPECS = [
    "Signal",
    PRIMARY,
    "add_" + PRIMARY,
    "always_ai_0.5_16",
    "add_local_ai_0.5_4",
    "Route",
]


def fresh(x, y, s):
    return sp.paths(x, y, s, "fresh", members=2)


def always(x, y, s):
    mask = np.ones((2, 128), dtype=bool)
    mask[:, 0] = False
    return sp.paths_local(x, y, s, fixed=mask)


def fit(x, y, folds, seed, spec):
    if spec == "Signal" or not folds:
        return sp.SignalPairBoost(seed=seed).fit(x, y, folds=folds)
    x, y = sp._data(x, y, False)
    test_pair = spec.startswith("add_") or spec == "Route"
    cv, gains = sp.inner_fit(x, y, seed, folds, "auto" if test_pair else "local")
    w, step, agreement, rho, _ = sp.calibration(y, cv)
    enabled = max(step) > 0
    approved = frozenset(k for k, g in gains.items() if g > np.log(2.0))
    coeff = np.array([w[0] - step[0], w[1], *step])
    if spec == "Route":
        spec = route(approved, agreement)
        if spec == "Fresh":
            block = sp.fit_block(x, y, seed + 24576, "fresh" if enabled else "off")
            return block, sp.baseline(y), rho, coeff, w[-1], 0.0, None, None, None
    add = spec.startswith("add_")
    name, part, tau, reg = spec.removeprefix("add_").split("_")
    cf = np.zeros((len(y), 2))
    r = cv[:, 3:5].copy()
    for i, (a, v) in enumerate(folds):
        s = seed + 8192 * i
        b = sp.baseline(y[a])
        cf[v] = sp.pair_parts(fresh(x[a], y[a], s), x[v]) - [b, 0]
        if name == "always":
            r[v] = sp.pair_parts(always(x[a], y[a], s), x[v]) - [b, 0]
    cols = np.array([float(part == "ai"), 1.0])
    z = np.column_stack([cv[:, :2] @ [1 - rho, rho], cv[:, 2], cf]) @ coeff + w[-1]
    weight = rule(y, z, (r - cf) @ cols, float(tau), float(reg))
    s = seed + 24576
    signal = enabled and add and bool(approved)
    mode = "auto" if signal else "fresh" if enabled or weight else "off"
    block = sp.fit_block(x, y, s, mode, approved)
    first, second = None, None
    if weight:
        first = fresh(x, y, s) if signal else block[2]
        second = (always if name == "always" else sp.paths_local)(x, y, s)
    return block, sp.baseline(y), rho, coeff, w[-1], weight, first, second, cols


def predict(fitted, x):
    if isinstance(fitted, sp.SignalPairBoost):
        return fitted.decision_function(x), fitted.repeat_count_, 0.0
    block, b, rho, coeff, bias, weight, first, second, cols = fitted
    q = sp.columns(block, x, b)
    result = np.column_stack([q[:, :2] @ [1 - rho, rho], q[:, 2:]]) @ coeff + bias
    if weight:
        result += weight * ((sp.pair_parts(second, x) - sp.pair_parts(first, x)) @ cols)
    count = sum(
        int(m.trace[:, 9].sum())
        for m in [*block[2], *(second or [])]
        if m.trace.shape[1] >= 10
    )
    return result, count, weight


def one(j):
    x, y, test, yt, folds, seed = unpack(j)
    out = []
    for spec in np.random.default_rng([67101, seed]).permutation(SPECS):
        start, clock = perf_counter_ns(), process_time_ns()
        model = fit(x, y, folds, seed, spec)
        elapsed, cpu = perf_counter_ns() - start, process_time_ns() - clock
        pred, count, w = predict(model, test)
        out.append([*j[:4], spec, risk(yt, pred), count, w, elapsed, cpu])
    return out


def checks(data):
    expected = pd.read_csv(HERE / "replay_rows.csv.gz").set_index([*KEY, "model"])
    actual = data.set_index([*KEY, "model"])
    e = expected.loc[actual.index]
    assert len(data) == (67 * 2 + 8 * 12) * len(SPECS) and actual.index.is_unique
    np.testing.assert_allclose(actual.loss, e.loss, atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual.weight, e.weight, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual["count"], e["count"])
    for kind, g in data.groupby(data.panel.eq("sim")):
        m = g.groupby("model")[["wall_ns", "cpu_ns"]].mean() / 1e6
        m["relative"] = m.cpu_ns / m.loc["Signal", "cpu_ns"]
        print("sim" if kind else "pilot", len(g))
        print(m.rename(columns={"cpu_ns": "cpu_ms", "wall_ns": "wall_ms"}).round(3))
    print(
        "verified",
        len(actual),
        "max loss error",
        float(np.max(abs(actual.loss - e.loss))),
    )


def warm(job):
    global threads
    threads = threadpool_limits(limits=1)
    one(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = parser.parse_args()
    file = HERE / "replay_time.csv"
    if args.check:
        checks(pd.read_csv(file))
    else:
        jobs = [j for j in cases("pilot") if j[2] == 0] + [
            j for j in cases("synthetic") if j[2] < 9008
        ]
        with ProcessPoolExecutor(
            args.workers, initializer=warm, initargs=(jobs[-12],)
        ) as pool:
            rows = [row for block in pool.map(one, jobs) for row in block]
        df = pd.DataFrame(
            rows,
            columns=[*KEY, "model", "loss", "count", "weight", "wall_ns", "cpu_ns"],
        )
        df.to_csv(file, index=False, float_format="%.17g")
        checks(df)
