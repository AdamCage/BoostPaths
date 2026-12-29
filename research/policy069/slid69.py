"""Descriptive return to the previously identified SLID failure (068)."""

import argparse
import sys

import numpy as np
import pandas as pd
from analysis69 import HERE, output
from budget69 import fit, stream_seed
from control69 import alternatives
from pilot69 import loss

sys.path.insert(0, str(HERE.parent / "confirm068"))
from case68 import sample


def compare():
    x, y, test, yt, folds, seed = sample()
    old = pd.read_csv(HERE.parent / "confirm068/external_target.csv")
    totals = np.zeros((4, len(test)))
    for i, r in enumerate(old.itertuples(), 1):
        s = stream_seed(seed, i - 1)
        assert i == r.step and s == r.seed
        model = fit("Probe", x, y, folds, s)
        a, b = model.decision_.pair or (-1, -1)
        off, force, smooth = alternatives(model, x, y, test)
        totals += np.vstack([off, force, smooth, model.decision_function(test)])
        yield {
            "step": i,
            "seed": s,
            "a": a,
            "b": b,
            "support": model.decision_.support,
            "S": sum(model.decision_.scores),
            "V": sum(model.decision_.radii),
            "weight": model.target_weight_,
            "Blend": r.auto,
            "Blend_no_target": r.no_target,
            **{
                name: loss(yt, v / i)
                for name, v in zip(
                    ["Off", "Force", "Smooth", "Probe"], totals, strict=True
                )
            },
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output(pd.DataFrame(compare()), "slid_results", args.check)
