"""Planning sensitivity only. Simulate joint decisions, not empirical significance."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
REPS = 30000
SIZES = [60, 100, 140, 180, 240, 400]


def simulate(x, law, seed, effects):
    rng = np.random.default_rng(seed)
    centered = x - x.mean(axis=0)
    # Use sample covariance in both scenarios.
    centered *= np.sqrt(len(x) / (len(x) - 1))
    L = np.linalg.cholesky(np.cov(x.T))
    counts = np.zeros((len(SIZES), 6))
    for _ in range(REPS // 500):
        if law == "normal":
            z = rng.normal(size=(500, max(SIZES), 2)) @ L.T
        else:
            z = centered[rng.integers(len(x), size=(500, max(SIZES)))]
        z -= np.array(effects)
        for i, n in enumerate(SIZES):
            d = z[:, :n, :]
            avg = d.mean(axis=1)
            upper = avg + t.ppf(0.9875, n - 1) * d.std(axis=1, ddof=1) / np.sqrt(n)
            sig = upper < 0
            both = sig.all(axis=1)
            practical = both & (avg[:, 0] <= -0.003) & (avg[:, 1] <= -0.0005)
            tails = ((d > 0.01).sum(axis=1) <= n // 10).all(axis=1)
            counts[i] += np.array(
                [sig[:, 0], sig[:, 1], both, practical, tails, practical & tails]
            ).sum(axis=1)
    return counts / REPS


def main():
    rows = []
    fields = [
        "sig_external",
        "sig_ablation",
        "both",
        "with_magnitude",
        "tails_only",
        "all_gates",
    ]
    for i, source in enumerate(["dev_means", "new_means"]):
        df = pd.read_csv(HERE / (source + ".csv"))
        if source == "new_means":
            df = df[df.B == 128]
        x = df[["CatCV", "FB"]].rsub(df.Gate, axis=0).to_numpy()
        for k, law in enumerate(["normal", "empirical"]):
            for d, e in [(0.006, 0.001), (0.003, 0.0006)]:
                # Common random numbers across the two effect scenarios.
                result = simulate(x, law, [610108, i, k], (d, e))
                for n, p in zip(SIZES, result, strict=True):
                    rows.append(
                        {
                            "source": source,
                            "law": law,
                            "gain_external": d,
                            "gain_ablation": e,
                            "n": n,
                            "reps": REPS,
                            **dict(zip(fields, p, strict=True)),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(
        HERE / "joint_power.csv", index=False, float_format="%.7g", lineterminator="\n"
    )
    print(df.query("n in [180,400]").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
