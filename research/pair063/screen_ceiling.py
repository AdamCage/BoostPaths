"""063: offline diagnostic, with the current optimum and past scores revealed."""

import argparse

import numpy as np
import pandas as pd
from numba import njit
from screen_chain import digest, prepared, real, reconstruct, synthetic, train
from screen_kernel import advance, constants, scan_pair, scan_short
from screen_run import read, save

from boostpaths.pair_kernel import _loss, components


@njit(cache=True)
def count(x, bins, y, edges, extra, init, rules, values, trace):
    n = len(y)
    z = np.full(n, init)
    gs = np.empty((bins.max(), bins.max()))
    hs = np.empty_like(gs)
    grad = np.empty((128, n))
    hess = np.empty_like(grad)
    age_at = np.full((len(x), len(x)), -1, np.int32)
    peak = np.zeros((len(x), len(x)))
    # Prefix products and sums for each unlimited-memory observation.
    transforms = np.empty((128, 4))
    a1, a2, b1, b2 = 1.0, 1.0, 0.0, 0.0
    by_round = np.zeros((128, 9))
    check = 0.0
    gap = 0.0
    for t in range(128):
        p = 1.0 / (1.0 + np.exp(-z))
        g, h = p - y, p * (1.0 - p)
        grad[t], hess[t] = g, h
        if t:
            a, b, s, c, _, err = constants(grad[t - 1], hess[t - 1], g, h, True)
            a1, b1 = a1 * a, a * b1 + b
            scale = a * c / s
            a2, b2 = a2 * scale, scale * b2 + err
        transforms[t, 0], transforms[t, 1], transforms[t, 2], transforms[t, 3] = (
            a1,
            b1,
            a2,
            b2,
        )
        total, curvature = g.sum(), h.sum()
        # Real maximum rather than the incumbent under epsilon tie breaking.
        best = scan_short(x, bins, g, h, gs, hs, total, curvature)[0]
        if t:
            last_a, last_b = rules[t - 1, 0], rules[t - 1, 1]
        else:
            last_a, last_b = -1, -1
        replay = last_b >= 0
        limits = np.full((len(edges[t]) + 1, 4), np.inf)
        for k in range(len(edges[t]) + 1):
            if k < len(edges[t]):
                i, j = edges[t, k]
                if i == last_a and j == last_b:
                    replay = False
            elif replay:
                i, j = last_a, last_b
            elif extra[t, 0] >= 0:
                i, j = extra[t]
            else:
                break
            by_round[t, 0] += 1
            now = scan_pair(i, j, x, bins[i], bins[j], g, h, gs, hs, total, curvature)[
                0
            ]
            best = max(best, now)
            anchor = age_at[i, j]
            if anchor >= 0:
                age = t - anchor
                by_round[t, 1] += 1
                by_round[t, 2] += age
                by_round[t, 3] += age == 1
                ua, ub, va, vb = transforms[anchor]
                prev = peak[i, j]
                tri = (prev - ub) * a1 / ua + b1
                double = min(tri, (prev - vb) * a2 / va + b2)
                coef = constants(grad[anchor], hess[anchor], g, h, True)
                direct = advance(prev, coef, True)
                limits[k, 0] = tri
                limits[k, 1] = double
                limits[k, 2] = direct
                limits[k, 3] = min(double, direct)
                check = max(check, np.sqrt(now) - limits[k, 3])
            peak[i, j] = np.sqrt(now)
            age_at[i, j] = t
        assert by_round[t, 0] == trace[t, 2]
        gap = max(gap, abs(best - trace[t, 0]))
        threshold = np.sqrt(best)
        for k in range(len(limits)):
            for mode in range(4):
                if limits[k, mode] + 1.0e-10 * (1.0 + np.sqrt(n)) < threshold:
                    by_round[t, 4 + mode] += 1
        by_round[t, 8] = best
        a, b, u, v = rules[t]
        G = np.zeros(4)
        H = np.zeros(4)
        ids = np.empty(n, np.int64)
        for r in range(n):
            key = int(a >= 0 and x[a, r] > u) + 2 * int(b >= 0 and x[b, r] > v)
            G[key] += g[r]
            H[key] += h[r]
            ids[r] = key
        if b >= 0:
            main, interaction = components(G, H)
        else:
            main, interaction = -G / (H + 1.0), np.zeros(4)
        eta = trace[t, 3]
        assert np.all(eta * main == values[t, 0]) and np.all(
            eta * interaction == values[t, 1]
        )
        z = z + eta * (main + interaction)[ids]
        assert _loss(z, y) == trace[t, 4]
    return by_round, check, gap


def run():
    data = []
    for job in [*real(), *synthetic()]:
        params, test, meta = prepared(job)
        for m, args in enumerate(params):
            x, bins, y, edges, extra, init = args
            ref = train(x, bins, y, edges, extra, True, False, init, 0.04)
            h = digest(
                *ref, reconstruct(x, init, *ref[:2]), reconstruct(test, init, *ref[:2])
            )
            values, err, gap = count(*args, *ref)
            assert gap < 1.0e-9 and err < 1.0e-9
            row = dict(**meta, member=m, output_hash=h, violation=err, gap=gap)
            for tag, window in (
                ("", values),
                ("_first", values[:32]),
                ("_last", values[-32:]),
            ):
                counts = window[:, :8].sum(axis=0)
                for label, k in zip(
                    (
                        "used",
                        "known",
                        "age_sum",
                        "adjacent",
                        "affine",
                        "double",
                        "direct",
                        "either",
                    ),
                    counts,
                    strict=True,
                ):
                    row[label + tag] = int(k)
            data.append(row)
    result = pd.DataFrame(data)
    local = read("screen_chain_rows")
    for mode in ("affine", "double"):
        comp = local[local.model == mode].merge(
            result,
            on=["panel", "task", "rep", "member", "output_hash"],
            validate="one_to_one",
        )
        assert len(comp) == 288
        for tag in ("", "_first", "_last"):
            assert (comp["used" + tag + "_x"] == comp["used" + tag + "_y"]).all()
            assert (
                comp["used" + tag + "_x"] - comp["built" + tag] <= comp[mode + tag]
            ).all()
    return result


def summarize(rows):
    assert len(rows) == 288
    by_part = rows.groupby(["panel", "task", "rep"]).sum(numeric_only=True)
    stats = []
    for tag in ("", "_first", "_last"):

        def get(k, suffix=tag):
            return by_part[k + suffix]

        out = pd.DataFrame(
            {
                k: get(k) / get("used")
                for k in ("known", "adjacent", "affine", "double", "direct", "either")
            }
        )
        out["age"] = get("age_sum") / get("known")
        out = out.groupby(["panel", "task"]).median().reset_index()
        out["window"] = tag[1:] if tag else "all"
        stats.append(out)
    return pd.concat(stats, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frame = run()
    tasks = summarize(frame)
    for name, x in (("screen_ceiling", frame), ("screen_ceiling_tasks", tasks)):
        if args.check:
            pd.testing.assert_frame_equal(
                x,
                read(name),
                check_dtype=False,
                check_exact=False,
                atol=1.0e-11,
                rtol=1.0e-11,
            )
        else:
            save(name, x)
    print(
        tasks.groupby(["panel", "window"])
        .median(numeric_only=True)
        .round(4)
        .to_string()
    )
