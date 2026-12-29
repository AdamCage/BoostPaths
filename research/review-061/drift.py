"""Decompose the root drift of Max on the three published 061 laws."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "maxbias"), str(HERE.parents[1] / "src")]
import simulation as sim

# isort: split
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t

from boostpaths.symmetric import Profile, prepare, proposals


def scores(g, mask):
    """T for each (tree, candidate) directly from a finite-population variance."""
    n = g.shape[1]
    mu = g.mean(axis=1, keepdims=True)
    var = g.var(axis=1, keepdims=True)
    a = mask.sum(axis=2)
    s = np.einsum("tkn,tn->tk", mask, g)
    assert a.min() > 0 and a.max() < n

    def cell(w, count):
        central = count * (n - count) * var / (n - 1)
        return ((w - count * mu) * (w + count * mu) - central) / (count + 2)

    return cell(s, a) + cell(n * mu - s, n - a)


def replay(key):
    law, r = key
    x, y, _, _, seed = sim.draw(law, r)
    model = sim.fit(x, y, "max", seed)
    prep = prepare(x)
    xt, sizes, gaps = prep
    paths = []
    for m, path in enumerate(model.paths_):
        # Reconstruct pre-tree margins. The first column is the constant model.
        pre = np.vstack([np.full(len(y), path.init), path.margins(x, range(1, 512)).T])
        g = expit(pre) - y
        d = proposals(
            prep, Profile(3, 16, 1.0, 512), seed if m == 0 else [seed, 48307, m]
        )
        col, rank = d[:, 0, :3, :].transpose(2, 0, 1)
        cut = gaps[col, rank * sizes[col] // (1 << 30)]
        mask = xt[col] > cut[:, :, None]
        T = scores(g, mask)
        M, b = model.trace_[m, :, 0, :2].T
        np.testing.assert_allclose(T.max(axis=1), M, atol=2e-12, rtol=0.0)
        # Same masks, independent permutation per tree, never fed back to the fit.
        rng = np.random.default_rng([610993, sim.LAWS.index(law), r, m])
        shadow = scores(rng.permuted(g, axis=1), mask)
        A = T.mean(axis=1)
        paths.append(
            np.column_stack(
                [
                    M,
                    b,
                    M - b,
                    A,
                    M - A,
                    M - A - b,
                    shadow.mean(axis=1),
                    shadow.max(axis=1) - b,
                ]
            )
        )
    cols = [
        "M",
        "b",
        "residual",
        "candidate",
        "spread",
        "spread_gap",
        "shadow_candidate",
        "shadow_gap",
    ]
    array = np.stack(paths)
    return [
        dict(
            law=law,
            repeat=r,
            window=name,
            **dict(zip(cols, array[:, w].mean(axis=(0, 1)))),
        )
        for name, w in sim.WINDOWS.items()
    ]


def summarize(df):
    ref = pd.read_csv(sim.HERE / "simulation_trace.csv", keep_default_na=False).query(
        "part=='root'"
    )
    merged = df.merge(
        ref, on=["law", "repeat", "window"], suffixes=("", "_ref"), validate="1:1"
    )
    assert len(merged) == len(df) == len(ref) == 960
    for a, b in [("M", "M_ref"), ("b", "b_ref"), ("residual", "corrected")]:
        np.testing.assert_allclose(merged[a], merged[b], atol=2e-12, rtol=0.0)
    np.testing.assert_allclose(
        df.residual, df.candidate + df.spread_gap, atol=2e-12, rtol=0.0
    )
    out = []
    for (law, window), group in df.groupby(["law", "window"], sort=False):
        for metric in df.columns[3:]:
            v = group[metric]
            assert len(v) == 64
            e = t.ppf(0.975, 63) * v.std() / 8
            out.append(
                {
                    "law": law,
                    "window": window,
                    "metric": metric,
                    "mean": v.mean(),
                    "lo": v.mean() - e,
                    "hi": v.mean() + e,
                }
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(replay, [(law, j) for law in sim.LAWS for j in range(64)])
        data = pd.DataFrame([row for block in blocks for row in block])
    summary = summarize(data)
    for name, df in {"drift_runs": data, "drift_summary": summary}.items():
        path = HERE / (name + ".csv")
        if args.check:
            pd.testing.assert_frame_equal(
                df,
                pd.read_csv(path, keep_default_na=False),
                check_exact=False,
                atol=2e-12,
                rtol=0.0,
            )
        else:
            df.to_csv(path, index=False, lineterminator="\n")
    print(
        summary.query("law=='null' and window in ['first','late']").to_string(
            index=False
        )
    )
