"""063, post hoc practical margins, joint resampling and planning sensitivity."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nct, t

D = Path(__file__).resolve().parent


def required(sd, effect):
    # Two-sided alpha .025 per outcome. Under a normal scale model.
    def power(n):
        q = t.ppf(0.9875, n - 1)
        nc = effect * np.sqrt(n) / sd
        return nct.sf(q, n - 1, nc) + nct.cdf(-q, n - 1, nc)

    lo, hi = 1, 2
    while power(hi) < 0.8:
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if power(mid) < 0.8:
            lo = mid
        else:
            hi = mid
    return hi


def report():
    f = pd.read_csv(D / "task_means.csv")
    for series in ("real", "small", "extra", "extra_cat"):
        for panel, z in f[f.series == series].groupby("panel"):
            w = z.pivot(index="task", columns="model", values="loss")
            n = len(w)
            # Same weights for all predictions and comparisons within a series.
            rng = np.random.default_rng([630917, n])
            idx = rng.integers(n, size=(30000, n))
            for other in (
                "Gate",
                "CatCV",
                "CatCVx3",
                "FreshGate",
                "GreedyGate",
                "ShortGate",
            ):
                if other not in w:
                    continue
                a, b = w.PairGate.to_numpy(), w[other].to_numpy()
                delta = a - b
                q = t.ppf(
                    0.9875
                    if series == "real"
                    and panel == "dev"
                    and other in ("Gate", "CatCVx3")
                    else 0.975,
                    n - 1,
                )
                contrast = a - 0.98 * b
                half = q * contrast.std(ddof=1) / np.sqrt(n)
                boots = 100 * (1 - a[idx].mean(axis=1) / b[idx].mean(axis=1))
                l, h = np.quantile(boots, [0.025, 0.975])
                sd = delta.std(ddof=1)
                keep = ~w.index.isin(
                    ["chess", "votes", "tictactoe", "mushroom"]
                    if panel == "dev"
                    else ["balance", "concrete", "student", "optdigits"]
                )
                yield {
                    "series": series,
                    "panel": panel,
                    "other": other,
                    "n": n,
                    "reduction_pct": 100 * (1 - a.mean() / b.mean()),
                    "boot_low": l,
                    "boot_high": h,
                    "two_pct_gap": contrast.mean(),
                    "gap_low": contrast.mean() - half,
                    "gap_high": contrast.mean() + half,
                    "paired_sd": sd,
                    "reduced_n": keep.sum(),
                    "reduced_delta": delta[keep].mean(),
                    "tasks_for_001": required(sd, 0.001),
                    "tasks_for_003": required(sd, 0.003),
                    "tasks_for_007": required(sd, 0.007),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    file = D / "practical.csv"
    out = pd.DataFrame(report())
    if p.parse_args().check:
        pd.testing.assert_frame_equal(
            pd.read_csv(file), out, check_exact=False, atol=1e-10
        )
    else:
        out.to_csv(file, index=False, float_format="%.14g")
    print("practical", len(out))
