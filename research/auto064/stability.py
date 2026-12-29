"""Report influential tasks, repetitions and matched costs from measured CPU traces."""

import argparse

import numpy as np
import pandas as pd
from analysis64 import RIVALS, SPLIT, D, compare, save, stop

OMIT = {
    "external": ["smokeban", "caravan", "datacar"],
    "dev": ["chess", "votes", "mushroom", "tictactoe"],
    "new": ["balance", "concrete", "student", "optdigits"],
}


def evaluate(tag):
    z = pd.read_csv(D / (tag + "_curve.csv.gz"))
    f = stop(z, "cpu1000")
    wide = f.pivot(index=SPLIT, columns="model", values="loss")
    rows = []
    for panel, pairs in wide.groupby(level="panel"):
        for name in RIVALS:
            for split, q in [
                ("all", pairs),
                ("first_three", pairs[pairs.index.get_level_values("repeat") < 3]),
                ("last_three", pairs[pairs.index.get_level_values("repeat") >= 3]),
                (
                    "filtered",
                    pairs[~pairs.index.get_level_values("task").isin(OMIT[panel])],
                ),
            ]:
                for b in (0, 64, 128):
                    data = q if b == 0 else q[q.index.get_level_values("B") == b]
                    avg = data.groupby(level="task").mean()
                    rng = np.random.default_rng([640875, len(avg)])
                    idx = rng.integers(len(avg), size=(20000, len(avg)))
                    boot = (avg.AutoPair - avg[name]).to_numpy()[idx].mean(axis=1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        {
                            "panel": panel,
                            "other": name,
                            "slice": split,
                            "B": b,
                            **compare(avg.AutoPair, avg[name]),
                            "boot_low": lo,
                            "boot_high": hi,
                        }
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    save("stability", pd.concat([evaluate("cpu"), evaluate("external")]), args.check)
