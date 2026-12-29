"""Independent enumeration, full replay of both pilots and a public-estimator check."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import marginal_extra as extra
import marginal_run as m
import numpy as np
import pandas as pd
from marginal import fit
from scipy.special import betaln, expit, softmax


def naive(x, y, query):
    def stats(bits):
        pos = sum(bits)
        neg = len(bits) - pos
        return betaln(pos + 0.5, neg + 0.5) - betaln(0.5, 0.5), (pos + 0.5) / (
            len(bits) + 1
        )

    groups = {}
    for j, col in enumerate(x.T):
        values = np.unique(col)
        for t in (values[:-1] + values[1:]) / 2:
            left = col <= t
            if min(sum(left), sum(~left)) < 3:
                continue
            a, p = stats(y[left])
            b, q = stats(y[~left])
            groups.setdefault(j, []).append((a + b, np.where(query[:, j] <= t, p, q)))
    l0, p0 = stats(y)
    logits = [l0]
    preds = [np.full(len(query), p0)]
    cols = []
    for j, group in groups.items():
        for ll, p in group:
            cols.append(j)
            logits.append(ll - np.log(len(groups)) - np.log(len(group)))
            preds.append(p)
    prob = softmax(logits)
    return prob @ np.array(preds), np.bincount(
        cols, weights=prob[1:], minlength=x.shape[1]
    )


def unit():
    rng = np.random.default_rng(676711)
    for k in range(80):
        n = 5 + k % 23
        x = rng.integers(0, k % 8 + 1, size=(n, k % 6 + 1)).astype(float)
        y = rng.integers(0, 2, size=n)
        query = np.vstack((x, x + 0.5, x - 0.8))
        r = fit(x, y)
        p, w = naive(x, y, query)
        np.testing.assert_allclose(expit(r.margin(query)), p, rtol=0.0, atol=2.0e-14)
        np.testing.assert_allclose(r.mass, w, rtol=0.0, atol=2.0e-14)
        f = fit(x[::-1], 1 - y[::-1])
        np.testing.assert_allclose(
            expit(f.margin(query)), 1.0 - p, rtol=0.0, atol=2.0e-14
        )
    print("80 enumerations verified")


def separate(j):
    from boostpaths.signalpair import SignalPairBoost

    x, y, test, yt, folds, seed = m.unpack(j)
    r = SignalPairBoost(seed=seed).fit(x, y, folds=folds)
    z = r.decision_function(test)
    expected = m.run(j)["Signal"]
    np.testing.assert_allclose(m.risk(yt, z), expected, rtol=0.0, atol=1.0e-12)


def replay(args):
    jobs = [*m.cases("pilot"), *m.cases("synthetic")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for runner, source in [
            (m.run, m.HERE / "marginal_rows.csv.gz"),
            (extra.run, extra.RAW),
        ]:
            data = pd.DataFrame(pool.map(runner, jobs, chunksize=4))
            previous = pd.read_csv(source)
            cols = [k for k in previous if not k.endswith("_ms")]
            pd.testing.assert_frame_equal(
                data[cols], previous[cols], check_dtype=False, rtol=0.0, atol=1.0e-12
            )
            print(source.name, len(data), "cases verified")
        sample = [j for j in jobs if j[0] != "sim" and not j[-2]] + jobs[::41]
        for j in sample:
            separate(j)
        print(len(sample), "public estimator checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    unit()
    if args.replay:
        replay(args)
