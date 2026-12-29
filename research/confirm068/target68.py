"""Post hoc attribution of all nonzero dedicated interaction adjustments."""

import argparse

import numpy as np
import pandas as pd
from analysis68 import SPLIT, load, output
from budget68 import digest, fit, jobs, profile, ss


def observed():
    z, _, cap = load("external")
    points = z[(z.model == "Blend") & (z.step > 0) & (z.fit_ns <= cap)]
    chosen = points[points.targeted == 1]
    ids = set(chosen[SPLIT].itertuples(index=False, name=None))
    assert len(ids) == 1
    for j in jobs(*profile("external")[1:]):
        if j[:4] not in ids:
            continue
        meta, x, y, test, yt, folds, _ = ss.real(j)
        totals = np.zeros((4, len(test)))
        records = chosen.sort_values("step")
        assert len(records) == len(
            points[
                (points.task == meta["task"])
                & (points.B == meta["B"])
                & (points.repeat == meta["repeat"])
            ]
        )
        for i, row in enumerate(records.itertuples(), 1):
            seed = int(row.member_seed)
            model = fit("Blend", x, y, folds, seed)
            fresh = type(model)(seed=seed, policy="final_fresh").fit(x, y, folds=folds)
            key = model.target_.pair
            full = model.decision_function(test)
            base = fresh.decision_function(test)
            adjustment = (1 - model.simple_weight_) * model.predict_components(test)[
                :, 3
            ]
            totals += np.vstack([full, full - adjustment, base + adjustment, base])
            assert i == row.step and digest(totals[0] / i) == row.digest
            scores = [ss.study.metrics(yt, v / i)["loss"] for v in totals]
            assert abs(scores[0] - row.loss) < 1e-12
            yield {
                **{k: meta[k] for k in SPLIT},
                "step": i,
                "seed": seed,
                "a": key[0],
                "b": key[1],
                "gain": model.gains_[key],
                "weight": model.target_weight_,
                "simple": model.simple_weight_,
                "auto": scores[0],
                "no_target": scores[1],
                "only_target": scores[2],
                "neither": scores[3],
                "target_delta": scores[0] - scores[1],
                "replay_delta": scores[0] - scores[2],
            }
        return


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    output(pd.DataFrame(observed()), "external_target", cli.parse_args().check)
