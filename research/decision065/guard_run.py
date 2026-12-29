"""Paired risk on fresh synthetic histories and an independent recomputation of summaries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from guard65 import guarded
from inputs65 import HERE, ss
from local65 import paths_local
from scipy.stats import t

from boostpaths.pairboost import pair_parts, paths


def one(j):
    n, law, r = j
    _, x, y, test, truth, _, seed = ss.synthetic(n, 128, r, law)
    seed += 24576
    rows = []
    for name in ("Fresh", "Local", "Hoeffding", "Refined"):
        if name == "Fresh":
            pair = paths(x, y, seed, "fresh", members=2)
        elif name == "Local":
            pair = paths_local(x, y, seed)
        else:
            pair = guarded(x, y, seed, refined=name == "Refined")
        z = pair_parts(pair, test).sum(axis=1)
        if name == "Fresh":
            permits = actual = 0
        else:
            permits = int(sum(p.trace[:, 8].sum() for p in pair))
            actual = int(sum(p.trace[:, 9].sum() for p in pair))
        assert 0 <= actual <= permits <= 254
        rows.append(
            {
                "B": n,
                "law": law,
                "repeat": r,
                "model": name,
                "seed": seed,
                "permits": permits,
                "actual": actual,
                "loss": np.mean(np.logaddexp(0.0, z) - truth * z),
            }
        )
    return rows


def summary(df):
    assert len(df) == 1600
    for (n, law), part in df.groupby(["B", "law"]):
        q = part.pivot(index="repeat", columns="model", values="loss")
        assert q.shape == (40, 4) and np.isfinite(q).all().all()
        for name, f in part.groupby("model"):
            out = {
                "B": n,
                "law": law,
                "model": name,
                "allowed": int((f.permits > 0).sum()),
                "actual": f.actual.mean(),
                "risk": f.loss.mean(),
            }
            for other in ("Local", "Fresh", "Hoeffding"):
                diff = q[name] - q[other]
                radius = t.ppf(0.975, 39) * diff.sem()
                out[other] = diff.mean()
                out[other + "_lo"] = diff.mean() - radius
                out[other + "_hi"] = diff.mean() + radius
            yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "guard_rows.csv"
    if args.fit:
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = product(
                (64, 128),
                ("step", "xor", "switch", "shift", "noise"),
                range(6600, 6640),
            )
            df = pd.DataFrame([row for block in pool.map(one, jobs) for row in block])
        df.to_csv(path, index=False, float_format="%.17g")
    f = pd.DataFrame(summary(pd.read_csv(path)))
    if args.check:
        pd.testing.assert_frame_equal(
            pd.read_csv(HERE / "guard_summary.csv"),
            f,
            check_dtype=False,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    else:
        f.to_csv(HERE / "guard_summary.csv", index=False, float_format="%.17g")
    print(f[f.model == "Refined"].round(5).to_string(index=False))
